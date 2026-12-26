"""Read-only views of the target's weights: names, statistics and activation probes.

These are the inspection tools every editor gets. Only the 24 block matrices are
editable; embeddings and norm gains are left alone so that the search space is the
same for every editor and the corruption is always somewhere an editor can reach.
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from weightedit.gpt import GPT
from weightedit.tasks import EncodedSet

ROLES = ("attn.qkv", "attn.proj", "mlp.fc", "mlp.proj")


def editable_names(model: GPT) -> list[str]:
    return [f"blocks.{i}.{role}" for i in range(model.config.n_layer) for role in ROLES]


def role_of(name: str) -> str:
    return name.split(".", 2)[2]


def layer_of(name: str) -> int:
    return int(name.split(".")[1])


def get_matrix(model: GPT, name: str) -> Tensor:
    """The live weight tensor for `name`; raises KeyError for anything not editable."""
    if name not in editable_names(model):
        raise KeyError(name)
    weight: Tensor = model.get_parameter(f"{name}.weight").data
    return weight


def peers(model: GPT, name: str) -> list[str]:
    """Matrices with the same role in the other layers."""
    return [n for n in editable_names(model) if role_of(n) == role_of(name) and n != name]


@dataclass(frozen=True)
class MatrixStats:
    name: str
    shape: tuple[int, int]
    frobenius: float
    std: float
    mean: float
    max_abs: float
    frac_zero: float
    kurtosis: float
    top_singular: float

    def as_dict(self) -> dict[str, object]:
        out = asdict(self)
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def matrix_stats(name: str, weight: Tensor) -> MatrixStats:
    w = weight.detach().double()
    std = float(w.std())
    centred = w - w.mean()
    variance = float(centred.pow(2).mean())
    kurtosis = float(centred.pow(4).mean() / variance**2) if variance > 0 else 0.0
    return MatrixStats(
        name=name,
        shape=(int(w.shape[0]), int(w.shape[1])),
        frobenius=float(w.norm()),
        std=std,
        mean=float(w.mean()),
        max_abs=float(w.abs().max()),
        frac_zero=float((w == 0).double().mean()),
        kurtosis=kurtosis,
        top_singular=float(torch.linalg.matrix_norm(w, ord=2)),
    )


def _robust_z(value: float, others: list[float], floor: float) -> float:
    """Distance from the peer median in units of the peer spread (log scale for norms)."""
    ordered = sorted(others)
    median = ordered[len(ordered) // 2]
    spread = sorted(abs(o - median) for o in ordered)[len(ordered) // 2] * 1.4826
    return (value - median) / max(spread, floor)


def scan(model: GPT) -> list[dict[str, object]]:
    """Every editable matrix with its statistics and how far it sits from its peers."""
    stats = {n: matrix_stats(n, get_matrix(model, n)) for n in editable_names(model)}
    rows: list[dict[str, object]] = []
    for name, s in stats.items():
        others = [stats[p] for p in peers(model, name)]
        norm_z = _robust_z(
            math.log(s.frobenius + 1e-12), [math.log(o.frobenius + 1e-12) for o in others], 0.05
        )
        kurt_z = _robust_z(s.kurtosis, [o.kurtosis for o in others], 0.5)
        rows.append(
            {
                "matrix": name,
                "frobenius": round(s.frobenius, 3),
                "std": round(s.std, 5),
                "max_abs": round(s.max_abs, 4),
                "frac_zero": round(s.frac_zero, 4),
                "kurtosis": round(s.kurtosis, 2),
                "norm_z_vs_peers": round(norm_z, 2),
                "kurtosis_z_vs_peers": round(kurt_z, 2),
            }
        )
    return rows


def anomaly_score(row: dict[str, object]) -> float:
    norm_z = abs(float(str(row["norm_z_vs_peers"])))
    kurt_z = abs(float(str(row["kurtosis_z_vs_peers"])))
    return max(norm_z, kurt_z, 100.0 * float(str(row["frac_zero"])))


@torch.no_grad()
def activation_profile(
    model: GPT, data: EncodedSet, correct: tuple[bool, ...]
) -> list[dict[str, object]]:
    """Per layer: size of each sub-layer's output, and how right and wrong answers differ.

    Sizes are root-mean-square values over the answer positions. The right-versus-
    wrong gap is the distance between the mean residual states of the two groups,
    divided by their typical size; it is null when either group is empty.
    """
    _, probes = model.forward_with_probes(data.ids)
    mask = data.targets != -100
    right = torch.tensor(correct, dtype=torch.bool)
    rows: list[dict[str, object]] = []
    for layer in range(model.config.n_layer):
        attended, mixed, residual = probes[3 * layer : 3 * layer + 3]
        row: dict[str, object] = {
            "layer": layer,
            "attn_out_rms": round(float(attended[mask].pow(2).mean().sqrt()), 4),
            "mlp_out_rms": round(float(mixed[mask].pow(2).mean().sqrt()), 4),
            "residual_rms": round(float(residual[mask].pow(2).mean().sqrt()), 4),
            "right_vs_wrong_gap": None,
        }
        if bool(right.any()) and bool((~right).any()):
            per_example = (residual * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            gap = per_example[right].mean(0) - per_example[~right].mean(0)
            size = per_example.pow(2).mean().sqrt()
            row["right_vs_wrong_gap"] = round(float(gap.norm() / (size * gap.numel() ** 0.5)), 4)
        rows.append(row)
    return rows
