"""Turn the raw episode rows into the tables in results/RESULTS.md and the README.

Every number in those tables is computed here from `results/raw/episodes.jsonl` (and
`results/colab/episodes.jsonl` when the Colab notebook has been run). Editors with
fewer rows than planned are marked partial; editors with none say "not yet run".
"""

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weightedit.corrupt import KINDS

REPAIRED_FRACTION = 0.9
BROKE_DROP = 0.05
MARK_BEGIN, MARK_END = "<!-- results:begin -->", "<!-- results:end -->"


@dataclass(frozen=True)
class PlannedEditor:
    editor: str
    label: str
    seeds: int


LOCAL_PLAN: tuple[PlannedEditor, ...] = (
    PlannedEditor("none", "No edit", 1),
    PlannedEditor("random_blind", "Random edits, committed blind", 5),
    PlannedEditor("random_search", "Random search (same trial budget)", 5),
    PlannedEditor("naive_clip", "Naive: clip every matrix at 3 sd", 1),
    PlannedEditor("naive_norm", "Naive: rescale every matrix to peer norm", 1),
    PlannedEditor("heuristic", "Heuristic editor (statistics + trials)", 1),
    PlannedEditor("llm:llama3.2:latest", "Llama 3.2 3B agent", 1),
    PlannedEditor("llm:qwen2.5-coder:latest", "Qwen 2.5 Coder 7B agent", 1),
    PlannedEditor("gradient", "Gradient fine-tune on practice set (reference)", 1),
)
COLAB_PLAN: tuple[PlannedEditor, ...] = (
    PlannedEditor("llm:hf:Qwen/Qwen2.5-7B-Instruct", "Qwen 2.5 7B Instruct agent", 1),
    PlannedEditor("llm:hf:Qwen/Qwen2.5-14B-Instruct", "Qwen 2.5 14B Instruct agent", 1),
)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean(values: list[float], seed: int = 0, draws: int = 2000) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(draws, len(data)))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def recovered(row: dict[str, Any]) -> float | None:
    gap = row["heldout_reference"] - row["heldout_before"]
    if gap < 0.01:
        return None
    return float((row["heldout_after"] - row["heldout_before"]) / gap)


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _status(n: int, planned: int) -> str:
    return "" if n >= planned else f" (partial: {n} of {planned})"


def repair_table(rows: list[dict[str, Any]], plan: tuple[PlannedEditor, ...], cases: int) -> str:
    head = (
        "| Editor | Episodes | Repaired (90% of gap) | 95% interval | Mean gap recovered "
        "| 95% interval | Touched damaged matrix | Made it worse |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = [head]
    by_editor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["task"] == "repair":
            by_editor[row["editor"]].append(row)
    for planned in plan:
        group = by_editor.get(planned.editor, [])
        if not group:
            lines.append(f"| {planned.label} | not yet run | | | | | | |")
            continue
        fractions = [f for f in (recovered(r) for r in group) if f is not None]
        repaired = sum(f >= REPAIRED_FRACTION for f in fractions)
        low, high = wilson(repaired, len(fractions))
        mean = float(np.mean(fractions)) if fractions else math.nan
        b_low, b_high = bootstrap_mean(fractions)
        found = f"{sum(bool(r['found_committed']) for r in group)} of {len(group)}"
        if planned.editor == "gradient":
            found = "all weights changed"
        elif all(r.get("used_global") for r in group):
            found = "all matrices (global edit)"
        worse = sum(r["heldout_after"] < r["heldout_before"] - BROKE_DROP for r in group)
        status = _status(len(group), cases * planned.seeds)
        lines.append(
            f"| {planned.label}{status} | {len(group)} | {repaired} of {len(fractions)} | "
            f"{_pct(low)} to {_pct(high)} | {mean:+.2f} | {b_low:+.2f} to {b_high:+.2f} | "
            f"{found} | {worse} of {len(group)} |"
        )
    return "\n".join(lines)


def kind_table(rows: list[dict[str, Any]], plan: tuple[PlannedEditor, ...]) -> str:
    header = "| Editor | " + " | ".join(KINDS) + " |\n| --- |" + " --- |" * len(KINDS)
    lines = [header]
    for planned in plan:
        cells = []
        for kind in KINDS:
            values = [
                f
                for r in rows
                if r["task"] == "repair" and r["editor"] == planned.editor and r["kind"] == kind
                for f in [recovered(r)]
                if f is not None
            ]
            cells.append(f"{np.mean(values):+.2f} (n={len(values)})" if values else "not yet run")
        lines.append(f"| {planned.label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_delta(row: dict[str, Any], seed: int = 0, draws: int = 2000) -> tuple[float, float]:
    before = np.array([c == "1" for c in row["heldout_before_correct"]], dtype=float)
    after = np.array([c == "1" for c in row["heldout_after_correct"]], dtype=float)
    diff = after - before
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def improve_table(rows: list[dict[str, Any]], plan: tuple[PlannedEditor, ...]) -> str:
    lines = [
        "| Editor | Episodes | Held-out before | Held-out after | Change | 95% interval "
        "(paired, first episode) | Edits committed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for planned in plan:
        group = [r for r in rows if r["task"] == "improve" and r["editor"] == planned.editor]
        if not group:
            lines.append(f"| {planned.label} | not yet run | | | | | |")
            continue
        before = float(np.mean([r["heldout_before"] for r in group]))
        after = float(np.mean([r["heldout_after"] for r in group]))
        low, high = paired_delta(group[0])
        edits = "; ".join(group[0]["committed"]) or "none"
        status = _status(len(group), planned.seeds)
        lines.append(
            f"| {planned.label}{status} | {len(group)} | {_pct(before)} | {_pct(after)} | "
            f"{100 * (after - before):+.1f} pts | {100 * low:+.1f} to {100 * high:+.1f} pts | "
            f"{edits} |"
        )
    return "\n".join(lines)


def agent_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Editor | Episodes | Mean turns | Invalid actions per episode | Episodes with code "
        "edits | Ended by finish | Ended by last commit | Ran out of turns | Output tokens "
        "per episode |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    editors = sorted({r["editor"] for r in rows if r["editor"].startswith("llm:")})
    if not editors:
        lines.append("| language-model agents | not yet run | | | | | | | |")
    for editor in editors:
        group = [r for r in rows if r["editor"] == editor]
        reasons = [r.get("finish_reason") for r in group]
        lines.append(
            f"| {editor.removeprefix('llm:')} | {len(group)} | "
            f"{np.mean([r['turns'] for r in group]):.1f} | "
            f"{np.mean([r['invalid_actions'] for r in group]):.1f} | "
            f"{sum(bool(r['used_code']) for r in group)} | {reasons.count('finish')} | "
            f"{reasons.count('commits_used')} | {reasons.count('max_turns')} | "
            f"{np.mean([r['output_tokens'] for r in group]):.0f} |"
        )
    return "\n".join(lines)


def build_markdown(root: Path) -> tuple[str, str]:
    """(full results document, README block)."""
    suite = json.loads((root / "data" / "corruption_suite.json").read_text())
    local = read_rows(root / "results" / "raw" / "episodes.jsonl")
    colab = read_rows(root / "results" / "colab" / "episodes.jsonl")
    cases = len(suite)
    reference = next((r["heldout_reference"] for r in local if r["task"] == "repair"), None)
    ref_text = "not yet run" if reference is None else f"{round(reference * 400)} of 400"
    readme = "\n\n".join(
        [
            f"**Repair** ({cases} damaged models, 400 held-out problems; "
            f"undamaged model: {ref_text}). "
            "Gap recovered is (after - damaged) / (undamaged - damaged); 1.00 is a full repair, "
            "negative means the editor made it worse.",
            repair_table(local, LOCAL_PLAN, cases),
            "**Gap recovered by kind of damage** (mean over episodes):",
            kind_table(local, LOCAL_PLAN),
            "**Improve** (start: the weaker LoRA-merged checkpoint, no damage added):",
            improve_table(local, LOCAL_PLAN),
            "**Colab editors** (larger models on a GPU; rows appear after the notebook is run):",
            repair_table(colab, COLAB_PLAN, cases),
        ]
    )
    suite_lines = "\n".join(
        f"| {c['case_id']} | {c['kind']} | {c['matrix']} {'with ' + (c['other'] or '')} |"
        if c["other"]
        else f"| {c['case_id']} | {c['kind']} | {c['matrix']} |"
        for c in suite
    )
    full = "\n\n".join(
        [
            "# Results",
            "Generated by `make results` from `results/raw/episodes.jsonl`"
            " and, when present, `results/colab/episodes.jsonl`. Do not edit by hand.",
            "## Corruption suite (frozen before any editor ran)",
            "| Case | Kind | Location |\n| --- | --- | --- |\n" + suite_lines,
            readme,
            "## Agent behaviour",
            agent_table(local + colab),
            "## Every episode",
            episode_list(local + colab),
        ]
    )
    return full + "\n", readme


def episode_list(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Task | Case | Editor | Seed | Before | After | Committed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        edits = "; ".join(r["committed"]).replace("|", "/") or "none"
        lines.append(
            f"| {r['task']} | {r['case_id']} | {r['editor']} | {r['seed']} | "
            f"{_pct(r['heldout_before'])} | {_pct(r['heldout_after'])} | {edits} |"
        )
    return "\n".join(lines)


def write_report(root: Path) -> None:
    full, block = build_markdown(root)
    (root / "results" / "RESULTS.md").write_text(full, encoding="utf-8")
    readme = root / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        pattern = re.compile(re.escape(MARK_BEGIN) + ".*?" + re.escape(MARK_END), re.DOTALL)
        if pattern.search(text):
            text = pattern.sub(lambda _: f"{MARK_BEGIN}\n{block}\n{MARK_END}", text)
            readme.write_text(text, encoding="utf-8")
