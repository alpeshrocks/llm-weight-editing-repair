"""Episodes, planned and run in resumable chunks that append one raw row per episode.

A row records the held-out accuracy before and after the editor ran, what it tried
and committed, and whether it touched the damaged matrix. Rows already on disk are
never run again, so a job stopped by the queue's time limit loses at most one episode.
"""

import copy
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from weightedit.corrupt import Corruption, apply_corruption, read_suite
from weightedit.editors.backends import ChatBackend, OllamaBackend
from weightedit.editors.gradient import finetune
from weightedit.editors.llm import run_agent
from weightedit.editors.scripted import SCRIPTED
from weightedit.env import Budget, WeightEditEnv
from weightedit.gpt import GPT, load_model
from weightedit.tasks import EncodedSet, encode_set, read_set, score
from weightedit.tokenizer import BPETokenizer

log = logging.getLogger(__name__)

IMPROVE_CASE = Corruption("improve-lora", "none", "", None, 0.0, 0)
SIBLING = Path("..") / "pytorch-gpt-tool-calling" / "runs"


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def target(self) -> Path:
        return Path(os.environ.get("SWR_TARGET", self.root / SIBLING / "toolcall" / "full.pt"))

    @property
    def improve_target(self) -> Path:
        default = self.root / SIBLING / "toolcall" / "lora_merged.pt"
        return Path(os.environ.get("SWR_IMPROVE_TARGET", default))

    @property
    def tokenizer(self) -> Path:
        return Path(os.environ.get("SWR_TOKENIZER", self.root / SIBLING / "tokenizer.json"))

    @property
    def scratch(self) -> Path:
        default = Path(os.environ.get("TMPDIR", "/tmp")) / "weightedit-sandbox"  # noqa: S108
        return Path(os.environ.get("SWR_SCRATCH", default))


@dataclass
class Context:
    tokenizer: BPETokenizer
    practice: EncodedSet
    heldout: EncodedSet
    clean: GPT
    improve: GPT | None
    suite: list[Corruption]
    scratch: Path
    hardware: str = "local-m3-cpu"


def load_context(paths: Paths, need_improve: bool = True) -> Context:
    torch.set_num_threads(4)
    tokenizer = BPETokenizer.load(paths.tokenizer)
    improve = (
        load_model(paths.improve_target) if need_improve and paths.improve_target.exists() else None
    )
    return Context(
        tokenizer=tokenizer,
        practice=encode_set(tokenizer, read_set(paths.data / "practice.jsonl")),
        heldout=encode_set(tokenizer, read_set(paths.data / "heldout.jsonl")),
        clean=load_model(paths.target),
        improve=improve,
        suite=read_suite(paths.data / "corruption_suite.json"),
        scratch=paths.scratch,
    )


@dataclass(frozen=True)
class Planned:
    task: str
    case: Corruption
    editor: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.task}|{self.case.case_id}|{self.editor}|{self.seed}"


def plan(ctx: Context, tasks: list[str], editors: list[str], seeds: list[int]) -> list[Planned]:
    out: list[Planned] = []
    for task in tasks:
        cases = ctx.suite if task == "repair" else [IMPROVE_CASE]
        for editor in editors:
            for case in cases:
                for seed in seeds:
                    out.append(Planned(task, case, editor, seed))
    return out


def done_keys(rows_path: Path) -> set[str]:
    if not rows_path.exists():
        return set()
    keys = set()
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            keys.add(json.loads(line)["key"])
    return keys


def _start_model(ctx: Context, item: Planned) -> tuple[GPT, GPT]:
    """(reference model, starting model) for an episode."""
    if item.task == "improve":
        if ctx.improve is None:
            raise FileNotFoundError("the improve task needs the LoRA-merged checkpoint")
        return ctx.improve, copy.deepcopy(ctx.improve)
    return ctx.clean, apply_corruption(ctx.clean, item.case)


def _touched(names: list[str], damaged: list[str]) -> bool:
    return bool(damaged) and any(name in damaged for name in names)


def run_episode(
    ctx: Context,
    item: Planned,
    backend: ChatBackend | None = None,
    budget: Budget | None = None,
    max_turns: int = 12,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one episode; return its row and (for a language-model editor) the transcript."""
    reference, model = _start_model(ctx, item)
    started, load_before = time.time(), os.getloadavg()[0]
    reference_held = score(reference, ctx.heldout)
    held_before = score(model, ctx.heldout)
    env = WeightEditEnv(model, ctx.tokenizer, ctx.practice, ctx.scratch, budget or Budget())
    practice_before = env.current_score()
    transcript: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    if item.editor == "gradient":
        losses = finetune(model, ctx.practice, seed=item.seed)
        extra = {"final_train_loss": round(losses[-1], 5), "steps": len(losses)}
        env._score = None
    elif item.editor in SCRIPTED:
        SCRIPTED[item.editor](env, random.Random(f"{item.key}"))
    elif item.editor.startswith("llm:"):
        if backend is None:
            raise ValueError("a language-model editor needs a backend")
        episode = run_agent(
            env, backend, item.task, seed=item.seed * 1000 + 17, max_turns=max_turns
        )
        transcript = episode.transcript
        extra = {
            "turns": episode.turns,
            "invalid_actions": episode.invalid,
            "prompt_tokens": episode.prompt_tokens,
            "output_tokens": episode.output_tokens,
            "finish_reason": episode.finish_reason,
        }
    else:
        raise ValueError(f"unknown editor {item.editor!r}")
    held_after = score(model, ctx.heldout)
    practice_after = env.current_score()
    damaged = item.case.damaged() if item.task == "repair" else []
    committed = [e.matrix for e in env.committed] + [e.other for e in env.committed if e.other]
    tried = [e.matrix for e in env.tried] + [e.other for e in env.tried if e.other]
    row: dict[str, Any] = {
        "key": item.key,
        "task": item.task,
        "case_id": item.case.case_id,
        "kind": item.case.kind,
        "damaged": damaged,
        "editor": item.editor,
        "seed": item.seed,
        "hardware": ctx.hardware,
        "heldout_reference": reference_held.accuracy,
        "heldout_before": held_before.accuracy,
        "heldout_after": held_after.accuracy,
        "heldout_after_correct": "".join("1" if ok else "0" for ok in held_after.correct),
        "heldout_before_correct": "".join("1" if ok else "0" for ok in held_before.correct),
        "practice_before": practice_before.accuracy,
        "practice_after": practice_after.accuracy,
        "logprob_before": round(held_before.mean_logprob, 5),
        "logprob_after": round(held_after.mean_logprob, 5),
        "committed": [e.short() for e in env.committed],
        "tried": [e.short() for e in env.tried],
        "found_committed": _touched(committed, damaged),
        "found_tried": _touched(committed + tried, damaged),
        "used_global": any(e.matrix == "*" for e in env.committed),
        "used_code": any(e.op == "code" for e in env.committed + env.tried),
        "tool_calls": len(env.steps),
        "seconds": round(time.time() - started, 2),
        "load_average_1m": round(load_before, 2),
        **extra,
    }
    return row, transcript


def run_chunk(
    ctx: Context,
    items: list[Planned],
    rows_path: Path,
    traces_dir: Path,
    max_seconds: float,
    backends: dict[str, ChatBackend] | None = None,
) -> int:
    """Run planned episodes not yet on disk until `max_seconds` pass. Returns episodes run."""
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys(rows_path)
    began, count = time.time(), 0
    for item in items:
        if item.key in finished:
            continue
        if time.time() - began > max_seconds:
            log.info("time budget reached after %d episodes", count)
            break
        backend = None
        if item.editor.startswith("llm:"):
            name = item.editor.removeprefix("llm:")
            backend = (backends or {}).get(name) or OllamaBackend(name)
        row, transcript = run_episode(ctx, item, backend)
        if transcript:
            traces_dir.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", item.key)
            (traces_dir / f"{safe}.json").write_text(
                json.dumps({"key": item.key, "transcript": transcript}, indent=1) + "\n"
            )
        with rows_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        count += 1
        log.info("%s held-out %.3f -> %.3f", item.key, row["heldout_before"], row["heldout_after"])
    return count
