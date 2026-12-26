"""The edit language every editor uses, and the code that applies an edit to a model.

An edit names one matrix (or `*` for every editable matrix, where that makes sense)
and one operation. The `code` operation hands the matrix to model-written NumPy
code, which runs only inside `weightedit.sandbox`.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from weightedit.gpt import GPT
from weightedit.sandbox import run_code_edit
from weightedit.weights import editable_names, get_matrix, peers

Op = Literal["scale", "negate", "clip", "match_norm", "swap", "lowrank", "peer_mean", "code"]
GLOBAL_OPS = {"scale", "clip", "match_norm", "lowrank"}


class Edit(BaseModel):
    model_config = ConfigDict(extra="ignore")

    op: Op
    matrix: str
    other: str | None = None
    factor: float | None = Field(default=None, ge=-100.0, le=100.0)
    sigma: float | None = Field(default=None, gt=0.0, le=50.0)
    rank: int | None = Field(default=None, ge=1, le=768)
    code: str | None = None

    def short(self) -> str:
        extras = {
            "other": self.other,
            "factor": self.factor,
            "sigma": self.sigma,
            "rank": self.rank,
            "code": None if self.code is None else f"{len(self.code)} chars",
        }
        args = ", ".join(f"{k}={v}" for k, v in extras.items() if v is not None)
        return f"{self.op}({self.matrix}{', ' + args if args else ''})"


def parse_edit(payload: object) -> Edit | str:
    """An `Edit`, or a short message saying what is wrong with the payload."""
    try:
        return Edit.model_validate(payload)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "edit"
        return f"invalid edit: {where}: {first['msg']}"


def _targets(model: GPT, edit: Edit) -> list[str] | str:
    names = editable_names(model)
    if edit.matrix == "*":
        if edit.op not in GLOBAL_OPS:
            return f"op {edit.op} cannot be applied to every matrix at once"
        return names
    if edit.matrix not in names:
        return f"unknown matrix {edit.matrix!r}; editable matrices look like blocks.0.attn.qkv"
    return [edit.matrix]


def _required(edit: Edit) -> str | None:
    needs = {"scale": "factor", "clip": "sigma", "lowrank": "rank", "code": "code", "swap": "other"}
    field = needs.get(edit.op)
    if field is not None and getattr(edit, field) is None:
        return f"op {edit.op} needs the field {field!r}"
    return None


@torch.no_grad()
def apply_edit(model: GPT, edit: Edit, scratch_root: Path) -> str | None:
    """Apply `edit` to `model` in place. Returns an error message, or None on success.

    A failed edit leaves the model unchanged.
    """
    problem = _required(edit)
    if problem is not None:
        return problem
    targets = _targets(model, edit)
    if isinstance(targets, str):
        return targets
    if edit.op == "swap":
        other = edit.other or ""
        if other not in editable_names(model) or other == edit.matrix:
            return f"swap needs a different editable matrix in 'other', got {other!r}"
        first, second = get_matrix(model, edit.matrix), get_matrix(model, other)
        if first.shape != second.shape:
            return f"cannot swap matrices of shapes {tuple(first.shape)} and {tuple(second.shape)}"
        held = first.clone()
        first.copy_(second)
        second.copy_(held)
        return None
    replacements: dict[str, torch.Tensor] = {}
    for name in targets:
        weight = get_matrix(model, name)
        new = _transform(model, name, weight, edit, scratch_root)
        if isinstance(new, str):
            return new
        replacements[name] = new
    for name, new in replacements.items():
        get_matrix(model, name).copy_(new)
    return None


def _transform(
    model: GPT, name: str, weight: torch.Tensor, edit: Edit, scratch_root: Path
) -> torch.Tensor | str:
    w = weight.detach().clone()
    if edit.op == "scale":
        return w * float(edit.factor or 0.0)
    if edit.op == "negate":
        return -w
    if edit.op == "clip":
        limit = float(edit.sigma or 0.0) * float(w.std())
        return w.clamp(-limit, limit)
    if edit.op == "match_norm":
        peer_norms = sorted(float(get_matrix(model, p).norm()) for p in peers(model, name))
        target = peer_norms[len(peer_norms) // 2]
        current = float(w.norm())
        return w * (target / current) if current > 0 else w
    if edit.op == "lowrank":
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        k = min(int(edit.rank or 1), s.numel())
        low: torch.Tensor = (u[:, :k] * s[:k]) @ vh[:k]
        return low
    if edit.op == "peer_mean":
        return torch.stack([get_matrix(model, p) for p in peers(model, name)]).mean(0)
    result = run_code_edit(w.numpy(), edit.code or "", scratch_root)
    if not result.ok or result.weight is None:
        return f"code failed: {result.error}"
    return torch.from_numpy(np.asarray(result.weight, dtype=np.float32))
