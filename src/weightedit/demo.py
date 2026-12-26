"""Offline demo: damage a model, let the heuristic editor repair it, show the sandbox.

It uses the sibling repository's fine-tuned 3.4M GPT when that checkpoint is present.
On a fresh machine without it, it first trains a small byte-level GPT on the same
synthetic task for a minute or two, so the demo needs no download and no language model.
"""

import copy
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from weightedit.corrupt import Corruption, apply_corruption, read_suite
from weightedit.editors.scripted import heuristic
from weightedit.env import WeightEditEnv
from weightedit.experiment import Paths
from weightedit.gpt import GPT, ModelConfig, load_model
from weightedit.synth import generate_examples
from weightedit.tasks import EncodedSet, encode_set, read_set, score
from weightedit.tokenizer import BPETokenizer


def train_small_target(
    tokenizer: BPETokenizer, exclude: frozenset[str], steps: int = 1500, seed: int = 0
) -> GPT:
    """A 2-layer byte-level GPT trained on the synthetic task alone (demo fallback)."""
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=2, n_head=4, d_model=64)
    model = GPT(config)
    data = encode_set(
        tokenizer, generate_examples(3000, seed=99, exclude_requests=exclude, answer_rate=0.0)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        rows = torch.randint(0, len(data), (32,), generator=generator)
        logits = model(data.ids[rows])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), data.targets[rows].reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    model.eval()
    return model


def _load(
    paths: Paths, out: list[str]
) -> tuple[GPT, BPETokenizer, EncodedSet, EncodedSet, Corruption]:
    examples = read_set(paths.data / "practice.jsonl"), read_set(paths.data / "heldout.jsonl")
    if paths.target.exists() and paths.tokenizer.exists():
        tokenizer = BPETokenizer.load(paths.tokenizer)
        model = load_model(paths.target)
        out.append("Target: the fine-tuned 3.4M GPT from ../pytorch-gpt-tool-calling")
        case = read_suite(paths.data / "corruption_suite.json")[0]
    else:
        tokenizer = BPETokenizer([])
        exclude = frozenset(e.request for group in examples for e in group)
        out.append(
            "Sibling checkpoint not found: training a small byte-level GPT (a minute or two)"
        )
        model = train_small_target(tokenizer, exclude)
        case = Corruption("demo", "scale", "blocks.1.mlp.fc", None, 10.0, 0)
    practice, heldout = encode_set(tokenizer, examples[0]), encode_set(tokenizer, examples[1])
    return model, tokenizer, practice, heldout, case


def run_demo(root: Path) -> list[str]:
    torch.set_num_threads(4)
    paths = Paths(root)
    out: list[str] = []
    model, tokenizer, practice, heldout, case = _load(paths, out)
    clean = score(model, heldout)
    out.append(f"Parameters: {model.num_parameters():,}")
    out.append(f"Held-out accuracy, undamaged: {clean.n_correct} of {len(heldout)}")
    damaged = apply_corruption(model, case)
    before = score(damaged, heldout)
    out.append(f"\n== Damage: {case.kind} on {case.matrix} (x{case.severity:g}) ==")
    out.append(f"Held-out accuracy, damaged: {before.n_correct} of {len(heldout)}")
    env = WeightEditEnv(damaged, tokenizer, practice, paths.scratch)
    heuristic(env, random.Random(0))
    out.append("\n== Heuristic editor: tool calls ==")
    for step in env.steps:
        result = {k: v for k, v in step.result.items() if k != "budget"}
        out.append(f"{step.tool:12s} {step.args.get('edit', '')}  ->  {result}")
    after = score(damaged, heldout)
    out.append(f"Held-out accuracy, after editing: {after.n_correct} of {len(heldout)}")

    out.append("\n== Model-written code runs in a sandbox ==")
    sandboxed = WeightEditEnv(copy.deepcopy(damaged), tokenizer, practice, paths.scratch)
    for code in (
        "W_new = np.clip(W, -3 * W.std(), 3 * W.std())",
        "import socket\nW_new = W",
        "np.save('/tmp/outside.npy', W)\nW_new = W",
    ):
        result = sandboxed.call(
            "try_edit", {"edit": {"op": "code", "matrix": case.matrix, "code": code}}
        )
        shown = result.get(
            "error", f"ok, practice accuracy {result.get('practice_accuracy_after')}"
        )
        out.append(f"{code.splitlines()[0]!r:55s} -> {str(shown)[-110:]}")
    text = "\n".join(out) + "\n"
    print(text, end="")  # noqa: T201 - the demo is a command-line transcript
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "demo.txt").write_text(text, encoding="utf-8")
    return out
