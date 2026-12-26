"""Deliberate damage at known locations, and the frozen suite of damaged models.

Five kinds, each with one fixed severity chosen before any editor existed:

- scale: multiply the matrix by 10;
- noise: add Gaussian noise with the matrix's own standard deviation (signal-to-noise 1);
- zero: set the whole matrix to zero (the information is gone; no edit can restore it);
- swap: exchange the matrix with the same-role matrix of another layer ("permuted");
- sign_flip: negate the matrix (its statistics do not change at all).

The suite keeps only locations where the damage costs at least 30 points of practice
accuracy, judged on the practice set alone, so that every case has something to repair.
"""

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from weightedit.gpt import GPT
from weightedit.tasks import EncodedSet, score
from weightedit.weights import editable_names, get_matrix, peers

KINDS = ("scale", "noise", "zero", "swap", "sign_flip")
SEVERITY = {"scale": 10.0, "noise": 1.0, "zero": 1.0, "swap": 1.0, "sign_flip": 1.0}
MIN_PRACTICE_DROP = 0.30
SUITE_SEED = 2611
PER_KIND = 2


@dataclass(frozen=True)
class Corruption:
    case_id: str
    kind: str
    matrix: str
    other: str | None
    severity: float
    seed: int

    def damaged(self) -> list[str]:
        return [self.matrix] if self.other is None else [self.matrix, self.other]


@torch.no_grad()
def apply_corruption(model: GPT, corruption: Corruption) -> GPT:
    """A damaged deep copy; the input model is not touched."""
    damaged = copy.deepcopy(model)
    weight = get_matrix(damaged, corruption.matrix)
    if corruption.kind == "scale":
        weight.mul_(corruption.severity)
    elif corruption.kind == "noise":
        generator = torch.Generator().manual_seed(corruption.seed)
        noise = torch.randn(weight.shape, generator=generator) * float(weight.std())
        weight.add_(noise * corruption.severity)
    elif corruption.kind == "zero":
        weight.zero_()
    elif corruption.kind == "swap":
        if corruption.other is None:
            raise ValueError("a swap needs a second matrix")
        other = get_matrix(damaged, corruption.other)
        held = weight.clone()
        weight.copy_(other)
        other.copy_(held)
    elif corruption.kind == "sign_flip":
        weight.neg_()
    else:
        raise ValueError(f"unknown corruption kind {corruption.kind!r}")
    return damaged


def candidates(model: GPT, kind: str, seed: int) -> list[Corruption]:
    rng = random.Random(f"{seed}-{kind}")
    out: list[Corruption] = []
    for name in editable_names(model):
        other = rng.choice(peers(model, name)) if kind == "swap" else None
        out.append(Corruption("", kind, name, other, SEVERITY[kind], rng.randrange(2**31)))
    return out


def build_suite(
    model: GPT, practice: EncodedSet, seed: int = SUITE_SEED, per_kind: int = PER_KIND
) -> tuple[list[Corruption], list[dict[str, object]]]:
    """Pick `per_kind` harmful locations per kind; return the suite and the calibration rows."""
    clean = score(model, practice).accuracy
    rng = random.Random(seed)
    suite: list[Corruption] = []
    calibration: list[dict[str, object]] = []
    for kind in KINDS:
        harmful: list[Corruption] = []
        for candidate in candidates(model, kind, seed):
            accuracy = score(apply_corruption(model, candidate), practice).accuracy
            calibration.append({**asdict(candidate), "practice_accuracy": accuracy})
            if clean - accuracy >= MIN_PRACTICE_DROP:
                harmful.append(candidate)
        for index, chosen in enumerate(
            sorted(rng.sample(harmful, min(per_kind, len(harmful))), key=lambda c: c.matrix)
        ):
            suite.append(
                Corruption(
                    f"{kind}-{index}",
                    kind,
                    chosen.matrix,
                    chosen.other,
                    chosen.severity,
                    chosen.seed,
                )
            )
    return suite, calibration


def write_suite(path: Path, suite: list[Corruption]) -> None:
    path.write_text(json.dumps([asdict(c) for c in suite], indent=2) + "\n", encoding="utf-8")


def read_suite(path: Path) -> list[Corruption]:
    return [Corruption(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
