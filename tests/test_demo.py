from pathlib import Path

import pytest

from weightedit import demo
from weightedit.gpt import GPT
from weightedit.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def test_small_target_trains(tokenizer: BPETokenizer) -> None:
    model = demo.train_small_target(tokenizer, frozenset(), steps=3)
    assert isinstance(model, GPT) and not model.training


def test_demo_fallback_runs_without_the_sibling_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data").mkdir()
    for name in ("practice.jsonl", "heldout.jsonl", "corruption_suite.json"):
        (tmp_path / "data" / name).write_text((ROOT / "data" / name).read_text())
    monkeypatch.setenv("SWR_TARGET", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("SWR_SCRATCH", str(tmp_path / "scratch"))
    real = demo.train_small_target
    monkeypatch.setattr(demo, "train_small_target", lambda t, e: real(t, e, steps=5))
    lines = demo.run_demo(tmp_path)
    text = (tmp_path / "docs" / "demo.txt").read_text()
    assert "training a small byte-level GPT" in lines[0]
    assert "Heuristic editor" in text and "sandbox" in text
    assert "not allowed" in text
    assert "ok, practice accuracy" in text
