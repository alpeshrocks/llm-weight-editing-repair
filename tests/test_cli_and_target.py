import json
from pathlib import Path

import pytest

from weightedit.cli import _seeds, main
from weightedit.experiment import Paths

ROOT = Path(__file__).resolve().parents[1]


def test_freeze_sets_reproduces_the_frozen_hashes(tmp_path: Path) -> None:
    assert main(["--root", str(tmp_path), "freeze-sets"]) == 0
    fresh = json.loads((tmp_path / "data" / "frozen_sets.json").read_text())
    frozen = json.loads((ROOT / "data" / "frozen_sets.json").read_text())
    assert fresh == frozen


def test_seed_ranges() -> None:
    assert _seeds("0-2") == [0, 1, 2]
    assert _seeds("3,5") == [3, 5]


def test_paths_default_to_the_sibling_and_honour_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(Path("repo"))
    assert paths.target.as_posix().endswith("pytorch-gpt-tool-calling/runs/toolcall/full.pt")
    monkeypatch.setenv("SWR_TARGET", "elsewhere.pt")
    assert paths.target == Path("elsewhere.pt")


@pytest.mark.checkpoint
@pytest.mark.skipif(not Paths(ROOT).target.exists(), reason="sibling checkpoint not present")
def test_real_target_is_nearly_perfect_and_suite_cases_are_damaging() -> None:
    from weightedit.corrupt import apply_corruption
    from weightedit.experiment import load_context
    from weightedit.tasks import score

    ctx = load_context(Paths(ROOT), need_improve=False)
    assert ctx.clean.num_parameters() == 3_443_136
    assert score(ctx.clean, ctx.practice).accuracy == 1.0
    assert score(ctx.clean, ctx.heldout).n_correct >= 396
    for case in ctx.suite:
        assert score(apply_corruption(ctx.clean, case), ctx.practice).accuracy <= 0.7
