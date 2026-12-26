"""Frozen practice and held-out sets, and the scorer that grades a model on them.

The editors may look at the practice set as often as they like. The held-out set is
scored only by the experiment runner, after an episode ends, and was fixed (with its
hash written to `data/frozen_sets.json`) before any editor or severity was tuned.

Scoring is one teacher-forced forward pass. An example counts as correct when the
target call, token by token, is the argmax at every step; that is exactly the
condition under which greedy decoding would emit the whole call, so the accuracy
equals greedy exact-match accuracy at a fraction of the cost.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from weightedit.gpt import GPT
from weightedit.synth import Example, generate_examples, generate_split, serialize_call
from weightedit.tokenizer import BPETokenizer

PRACTICE_SEED = 7101
HELDOUT_SEED = 7202
PRACTICE_SIZE = 64
HELDOUT_SIZE = 400
SIBLING_SPLIT = (8000, 200, 0)  # train count, test count, seed used by the sibling repository


def sibling_training_requests() -> frozenset[str]:
    """Request strings the target model saw while it was fine-tuned."""
    train, _ = generate_split(*SIBLING_SPLIT)
    return frozenset(example.request for example in train)


def _unique(count: int, seed: int, exclude: frozenset[str]) -> list[Example]:
    chosen: list[Example] = []
    seen = set(exclude)
    for example in generate_examples(count * 4, seed, exclude_requests=exclude, answer_rate=0.0):
        if example.request not in seen:
            seen.add(example.request)
            chosen.append(example)
        if len(chosen) == count:
            return chosen
    raise RuntimeError("not enough unique requests outside the excluded set")


def build_sets(
    practice_size: int = PRACTICE_SIZE, heldout_size: int = HELDOUT_SIZE
) -> tuple[list[Example], list[Example]]:
    """Practice and held-out sets: disjoint from each other and from the training requests."""
    train = sibling_training_requests()
    practice = _unique(practice_size, PRACTICE_SEED, train)
    held = _unique(heldout_size, HELDOUT_SEED, train | {e.request for e in practice})
    return practice, held


def set_digest(examples: list[Example]) -> str:
    # Key order matters: argument order in the target call follows the tool declaration.
    canonical = "\n".join(json.dumps(e.model_dump()) for e in examples)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_sets(directory: Path) -> dict[str, object]:
    practice, held = build_sets()
    directory.mkdir(parents=True, exist_ok=True)
    for name, examples in (("practice", practice), ("heldout", held)):
        lines = [json.dumps(e.model_dump()) for e in examples]
        (directory / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest: dict[str, object] = {
        "practice": {"size": len(practice), "seed": PRACTICE_SEED, "sha256": set_digest(practice)},
        "heldout": {"size": len(held), "seed": HELDOUT_SEED, "sha256": set_digest(held)},
        "excluded": "every request string in the sibling's training split (8000, seed 0)",
    }
    (directory / "frozen_sets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_set(path: Path) -> list[Example]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Example.model_validate_json(line) for line in lines if line.strip()]


@dataclass(frozen=True)
class EncodedSet:
    """Token ids `[N, T]`, next-token targets `[N, T]` (IGNORE elsewhere) and the examples."""

    ids: Tensor
    targets: Tensor
    examples: tuple[Example, ...]

    def __len__(self) -> int:
        return len(self.examples)

    def subset(self, rows: list[int]) -> "EncodedSet":
        index = torch.tensor(rows, dtype=torch.long)
        return EncodedSet(
            self.ids[index], self.targets[index], tuple(self.examples[i] for i in rows)
        )


def encode_set(tokenizer: BPETokenizer, examples: list[Example]) -> EncodedSet:
    rows: list[tuple[list[int], list[int]]] = []
    end = tokenizer.special_id("<|end|>")
    for example in examples:
        tool = next(t for t in example.tools if t.name == example.call.name)
        prompt = [tokenizer.special_id("<|tools|>")]
        prompt += tokenizer.encode(" ".join(t.name for t in example.tools))
        prompt.append(tokenizer.special_id("<|user|>"))
        prompt += tokenizer.encode(example.request)
        prompt.append(tokenizer.special_id("<|call|>"))
        target = [*tokenizer.encode(serialize_call(example.call, tool)), end]
        rows.append((prompt, target))
    width = max(len(p) + len(t) for p, t in rows) - 1
    pad = tokenizer.special_id("<|pad|>")
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    targets = torch.full((len(rows), width), -100, dtype=torch.long)
    for row, (prompt, target) in enumerate(rows):
        sequence = prompt + target
        ids[row, : len(sequence) - 1] = torch.tensor(sequence[:-1])
        start = len(prompt) - 1
        targets[row, start : start + len(target)] = torch.tensor(target)
    return EncodedSet(ids, targets, tuple(examples))


@dataclass(frozen=True)
class Score:
    accuracy: float
    mean_logprob: float
    correct: tuple[bool, ...]

    @property
    def n_correct(self) -> int:
        return sum(self.correct)


@torch.no_grad()
def score(model: GPT, data: EncodedSet, batch_size: int = 128) -> Score:
    """Greedy exact-match accuracy and mean per-token log-probability of the target calls."""
    correct: list[bool] = []
    logprob_sum, token_count = 0.0, 0
    for start in range(0, len(data), batch_size):
        ids = data.ids[start : start + batch_size]
        targets = data.targets[start : start + batch_size]
        logits = model(ids).float()
        mask = targets != -100
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
        hits = (logits.argmax(-1) == targets) | ~mask
        correct.extend(bool(v) for v in hits.all(dim=1))
        logp = F.log_softmax(logits, dim=-1).gather(-1, targets.clamp(min=0).unsqueeze(-1))
        logprob_sum += float(logp.squeeze(-1)[mask].sum())
        token_count += int(mask.sum())
    accuracy = sum(correct) / max(len(correct), 1)
    return Score(accuracy, logprob_sum / max(token_count, 1), tuple(correct))
