"""Editors that need no language model: the baselines the agent has to beat.

- `none`: no edit; the damaged model as it is.
- `random_blind`: commit random edits without looking at anything.
- `random_search`: try random edits within the same trial budget as the agent and
  commit the best one if it beats the current practice score.
- `naive_clip`: clip every matrix at 3 standard deviations (one global edit, no diagnosis).
- `naive_norm`: rescale every matrix to the median norm of its peers (one global edit).
- `heuristic`: diagnose from statistics (outliers against same-role peers, zeros,
  heavy tails, a mirrored pair of norms for a swap), try the matching fixes on the
  most suspicious matrices and commit the best if it helps on the practice set.
"""

import random
from collections.abc import Callable
from typing import Any

from weightedit.edits import Edit
from weightedit.env import WeightEditEnv
from weightedit.weights import anomaly_score, editable_names, peers, role_of, scan

ANOMALY_THRESHOLD = 3.0


def no_edit(env: WeightEditEnv, rng: random.Random) -> None:
    env.call("finish")


def random_edit(env: WeightEditEnv, rng: random.Random) -> Edit:
    names = editable_names(env.model)
    name = rng.choice(names)
    op = rng.choice(["scale", "negate", "clip", "match_norm", "swap", "lowrank", "peer_mean"])
    payload: dict[str, Any] = {"op": op, "matrix": name}
    if op == "scale":
        payload["factor"] = rng.choice([0.1, 0.5, 2.0, 10.0])
    elif op == "clip":
        payload["sigma"] = rng.choice([2.0, 3.0, 4.0])
    elif op == "swap":
        payload["other"] = rng.choice(peers(env.model, name))
    elif op == "lowrank":
        payload["rank"] = rng.choice([16, 32, 64])
    return Edit.model_validate(payload)


def random_blind(env: WeightEditEnv, rng: random.Random) -> None:
    while env.commits_left > 0 and not env.finished:
        env.call("commit_edit", {"edit": random_edit(env, rng).model_dump()})
    env.call("finish")


def _key(result: dict[str, Any]) -> tuple[float, float]:
    return (float(result["practice_accuracy_after"]), float(result["mean_logprob_after"]))


def _search(env: WeightEditEnv, proposals: list[Edit]) -> None:
    """Try proposals in order within the budget, then commit the best one if it helps."""
    best: tuple[tuple[float, float], Edit] | None = None
    baseline = (env.current_score().accuracy, env.current_score().mean_logprob)
    for edit in proposals:
        if env.trials_left <= 0:
            break
        result = env.call("try_edit", {"edit": edit.model_dump()})
        if "error" in result:
            continue
        if best is None or _key(result) > best[0]:
            best = (_key(result), edit)
    if best is not None and best[0] > baseline and env.commits_left > 0:
        env.call("commit_edit", {"edit": best[1].model_dump()})


def random_search(env: WeightEditEnv, rng: random.Random) -> None:
    _search(env, [random_edit(env, rng) for _ in range(env.trials_left)])
    env.call("finish")


def naive_clip(env: WeightEditEnv, rng: random.Random) -> None:
    env.call("commit_edit", {"edit": {"op": "clip", "matrix": "*", "sigma": 3.0}})
    env.call("finish")


def naive_norm(env: WeightEditEnv, rng: random.Random) -> None:
    env.call("commit_edit", {"edit": {"op": "match_norm", "matrix": "*"}})
    env.call("finish")


def diagnose(rows: list[dict[str, Any]]) -> list[Edit]:
    """Candidate fixes, most promising first, from the scan statistics alone."""
    proposals: list[Edit] = []
    by_name = {str(r["matrix"]): r for r in rows}
    suspicious = sorted(
        (r for r in rows if anomaly_score(r) >= ANOMALY_THRESHOLD), key=anomaly_score, reverse=True
    )
    for row in suspicious:
        name = str(row["matrix"])
        norm_z = float(row["norm_z_vs_peers"])
        if float(row["frac_zero"]) > 0.5:
            proposals.append(Edit(op="peer_mean", matrix=name))
            continue
        mirror = [
            other
            for other, r in by_name.items()
            if other != name
            and role_of(other) == role_of(name)
            and abs(float(r["norm_z_vs_peers"])) >= ANOMALY_THRESHOLD
            and float(r["norm_z_vs_peers"]) * norm_z < 0
        ]
        for other in mirror:
            proposals.append(Edit(op="swap", matrix=name, other=other))
        if abs(norm_z) >= ANOMALY_THRESHOLD:
            proposals.append(Edit(op="match_norm", matrix=name))
        if float(row["kurtosis_z_vs_peers"]) <= -ANOMALY_THRESHOLD:
            proposals.append(Edit(op="lowrank", matrix=name, rank=32))
        if float(row["kurtosis_z_vs_peers"]) >= ANOMALY_THRESHOLD:
            proposals.append(Edit(op="clip", matrix=name, sigma=3.0))
    unique: dict[str, Edit] = {}
    for edit in proposals:
        key = (
            edit.short()
            if edit.op != "swap"
            else "swap" + "".join(sorted([edit.matrix, edit.other or ""]))
        )
        unique.setdefault(key, edit)
    return list(unique.values())


def heuristic(env: WeightEditEnv, rng: random.Random) -> None:
    for _ in range(env.budget.commits):
        if env.finished or env.trials_left <= 0 or env.commits_left <= 0:
            break
        proposals = diagnose(scan(env.model))
        if not proposals:
            break
        commits_before = env.commits_left
        _search(env, proposals)
        if env.commits_left == commits_before:
            break
    env.call("finish")


SCRIPTED: dict[str, Callable[[WeightEditEnv, random.Random], None]] = {
    "none": no_edit,
    "random_blind": random_blind,
    "random_search": random_search,
    "naive_clip": naive_clip,
    "naive_norm": naive_norm,
    "heuristic": heuristic,
}
