import json
from pathlib import Path

import pytest

from weightedit import report
from weightedit.editors.backends import BackendUnavailableError, OllamaBackend, ScriptedBackend
from weightedit.experiment import (
    IMPROVE_CASE,
    Context,
    Planned,
    done_keys,
    plan,
    run_chunk,
    run_episode,
)
from weightedit.report import build_markdown, wilson, write_report


def test_episode_rows_record_before_after_and_localisation(context: Context) -> None:
    item = Planned("repair", context.suite[0], "heuristic", 0)
    row, transcript = run_episode(context, item)
    assert row["key"] == "repair|scale-0|heuristic|0" and transcript == []
    assert row["damaged"] == ["blocks.1.mlp.fc"]
    assert len(row["heldout_after_correct"]) == len(context.heldout)
    if row["committed"]:
        assert row["found_committed"]
    for field in ("heldout_reference", "heldout_before", "practice_after", "load_average_1m"):
        assert field in row


def test_gradient_and_llm_episodes(context: Context) -> None:
    row, _ = run_episode(context, Planned("repair", context.suite[1], "gradient", 0))
    assert row["steps"] == 100 and row["committed"] == []
    backend = ScriptedBackend(
        [
            '{"tool": "commit_edit", "args": {"op": "swap", '
            '"matrix": "blocks.0.attn.proj", "other": "blocks.2.attn.proj"}}'
        ]
    )
    item = Planned("repair", context.suite[1], "llm:scripted", 0)
    row, transcript = run_episode(context, item, backend)
    assert row["found_committed"] and row["heldout_after"] == row["heldout_reference"]
    assert row["turns"] == 2 and len(transcript) == 2 and row["finish_reason"] == "finish"
    improve, _ = run_episode(context, Planned("improve", IMPROVE_CASE, "none", 0))
    assert improve["damaged"] == [] and not improve["found_committed"]


def test_chunks_resume_without_rerunning(context: Context, tmp_path: Path) -> None:
    items = plan(context, ["repair", "improve"], ["none", "naive_norm"], [0, 1])
    assert len(items) == 2 * 2 * 2 + 2 * 2
    rows = tmp_path / "rows.jsonl"
    assert run_chunk(context, items[:3], rows, tmp_path / "traces", 600) == 3
    assert run_chunk(context, items, rows, tmp_path / "traces", 600) == len(items) - 3
    assert run_chunk(context, items, rows, tmp_path / "traces", 600) == 0
    assert len(done_keys(rows)) == len(items)


def test_unreachable_ollama_is_an_error_not_a_score() -> None:
    backend = OllamaBackend("none", url="http://127.0.0.1:8834", timeout=2)
    with pytest.raises(BackendUnavailableError):
        backend.chat([{"role": "user", "content": "hi"}], seed=0)


def _row(
    editor: str,
    case: str,
    kind: str,
    before: float,
    after: float,
    task: str = "repair",
    seed: int = 0,
) -> dict[str, object]:
    return {
        "key": f"{task}|{case}|{editor}|{seed}",
        "task": task,
        "case_id": case,
        "kind": kind,
        "editor": editor,
        "seed": seed,
        "heldout_reference": 1.0,
        "heldout_before": before,
        "heldout_after": after,
        "heldout_before_correct": "1" * int(before * 10) + "0" * (10 - int(before * 10)),
        "heldout_after_correct": "1" * int(after * 10) + "0" * (10 - int(after * 10)),
        "committed": ["match_norm(blocks.0.mlp.fc)"],
        "found_committed": True,
        "used_code": False,
        "turns": 3,
        "invalid_actions": 1,
        "finish_reason": "finish",
        "output_tokens": 50,
    }


def _root(tmp_path: Path, rows: list[dict[str, object]], colab: list[dict[str, object]]) -> Path:
    (tmp_path / "data").mkdir()
    suite = [
        {"case_id": "scale-0", "kind": "scale", "matrix": "blocks.0.mlp.fc", "other": None},
        {"case_id": "swap-0", "kind": "swap", "matrix": "a", "other": "b"},
    ]
    (tmp_path / "data" / "corruption_suite.json").write_text(json.dumps(suite))
    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "raw" / "episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    if colab:
        (tmp_path / "results" / "colab").mkdir()
        (tmp_path / "results" / "colab" / "episodes.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in colab)
        )
    (tmp_path / "README.md").write_text(
        f"intro\n{report.MARK_BEGIN}\nold\n{report.MARK_END}\nend\n"
    )
    return tmp_path


def test_report_marks_partial_and_missing_editors(tmp_path: Path) -> None:
    root = _root(tmp_path, [_row("heuristic", "scale-0", "scale", 0.2, 1.0)], [])
    full, block = build_markdown(root)
    assert "Heuristic editor (statistics + trials) (partial: 1 of 2)" in block
    assert "| Llama 3.2 3B agent | not yet run |" in block
    assert "| Qwen 2.5 14B Instruct agent | not yet run |" in block
    assert "| language-model agents | not yet run |" in full
    write_report(root)
    text = (root / "README.md").read_text()
    assert text.startswith("intro\n") and text.endswith("end\n") and "old" not in text
    assert (root / "results" / "RESULTS.md").exists()


def test_report_on_a_complete_run_with_colab_rows(tmp_path: Path) -> None:
    rows = []
    for planned in report.LOCAL_PLAN:
        for seed in range(planned.seeds):
            rows.append(_row(planned.editor, "scale-0", "scale", 0.2, 1.0, seed=seed))
            rows.append(_row(planned.editor, "swap-0", "swap", 0.2, 0.1, seed=seed))
            rows.append(
                _row(planned.editor, "improve-lora", "none", 0.1, 0.3, task="improve", seed=seed)
            )
    colab = [
        _row("llm:hf:Qwen/Qwen2.5-7B-Instruct", c, k, 0.2, 0.6)
        for c, k in (("scale-0", "scale"), ("swap-0", "swap"))
    ]
    full, block = build_markdown(_root(tmp_path, rows, colab))
    assert "partial" not in block and "not yet run |" not in block.split("**Gap")[0]
    assert "| Gradient fine-tune on practice set (reference) | 2 | 1 of 2 |" in block
    assert "| Qwen 2.5 7B Instruct agent | 2 | 0 of 2 |" in block
    assert "+20.0 pts" in block
    assert "| llama3.2:latest | 3 |" in full


def test_wilson_interval_edges() -> None:
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(5, 10)
    assert 0.2 < low < 0.5 < high < 0.8
