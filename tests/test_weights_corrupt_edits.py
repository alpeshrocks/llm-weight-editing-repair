from pathlib import Path

import pytest
import torch

from weightedit import corrupt
from weightedit.corrupt import Corruption, apply_corruption, build_suite, read_suite, write_suite
from weightedit.edits import Edit, apply_edit, parse_edit
from weightedit.gpt import GPT
from weightedit.tasks import EncodedSet, Score
from weightedit.weights import activation_profile, editable_names, get_matrix, matrix_stats, scan


def _row(model: GPT, name: str) -> dict[str, object]:
    return next(r for r in scan(model) if r["matrix"] == name)


def test_editable_names_cover_four_matrices_per_layer(tiny_model: GPT) -> None:
    names = editable_names(tiny_model)
    assert len(names) == 4 * tiny_model.config.n_layer
    with pytest.raises(KeyError):
        get_matrix(tiny_model, "tok_emb")


def test_scan_flags_a_scaled_matrix(tiny_model: GPT) -> None:
    damaged = apply_corruption(tiny_model, Corruption("c", "scale", "blocks.1.mlp.fc", None, 10, 0))
    assert float(str(_row(damaged, "blocks.1.mlp.fc")["norm_z_vs_peers"])) > 3
    assert abs(float(str(_row(tiny_model, "blocks.1.mlp.fc")["norm_z_vs_peers"]))) < 3


def test_stats_of_a_zero_matrix(tiny_model: GPT) -> None:
    weight = torch.zeros(4, 3)
    stats = matrix_stats("x", weight)
    assert stats.frac_zero == 1.0 and stats.kurtosis == 0.0 and stats.frobenius == 0.0


@pytest.mark.parametrize("kind", corrupt.KINDS)
def test_each_corruption_touches_only_its_matrices(tiny_model: GPT, kind: str) -> None:
    other = "blocks.2.mlp.fc" if kind == "swap" else None
    case = Corruption("c", kind, "blocks.0.mlp.fc", other, corrupt.SEVERITY[kind], 3)
    original = {n: get_matrix(tiny_model, n).clone() for n in editable_names(tiny_model)}
    damaged = apply_corruption(tiny_model, case)
    for name in editable_names(tiny_model):
        assert torch.equal(get_matrix(tiny_model, name), original[name]), "input was modified"
        changed = not torch.equal(get_matrix(damaged, name), original[name])
        assert changed == (name in case.damaged())
    if kind == "swap":
        assert torch.equal(get_matrix(damaged, "blocks.0.mlp.fc"), original["blocks.2.mlp.fc"])


def test_unknown_corruption_kind_is_refused(tiny_model: GPT) -> None:
    with pytest.raises(ValueError, match="unknown"):
        apply_corruption(tiny_model, Corruption("c", "melt", "blocks.0.mlp.fc", None, 1, 0))


def test_suite_keeps_only_harmful_locations(
    tiny_model: GPT, practice: EncodedSet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_score(model: GPT, data: EncodedSet, batch_size: int = 128) -> Score:
        harmed = not torch.equal(
            get_matrix(model, "blocks.1.attn.qkv"), get_matrix(tiny_model, "blocks.1.attn.qkv")
        )
        harmed |= not torch.equal(
            get_matrix(model, "blocks.2.mlp.proj"), get_matrix(tiny_model, "blocks.2.mlp.proj")
        )
        return Score(0.1 if harmed else 1.0, 0.0, ())

    monkeypatch.setattr(corrupt, "score", fake_score)
    suite, calibration = build_suite(tiny_model, practice, per_kind=2)
    assert len(calibration) == 5 * len(editable_names(tiny_model))
    assert {c.matrix for c in suite if c.kind != "swap"} == {
        "blocks.1.attn.qkv",
        "blocks.2.mlp.proj",
    }
    assert all(c.case_id.startswith(c.kind) for c in suite)
    path = tmp_path / "suite.json"
    write_suite(path, suite)
    assert read_suite(path) == suite


def test_edits_undo_matching_damage(tiny_model: GPT, scratch: Path) -> None:
    name = "blocks.1.mlp.fc"
    original = get_matrix(tiny_model, name).clone()
    model = apply_corruption(tiny_model, Corruption("c", "scale", name, None, 10, 0))
    assert apply_edit(model, Edit(op="scale", matrix=name, factor=0.1), scratch) is None
    assert torch.allclose(get_matrix(model, name), original, atol=1e-6)
    model = apply_corruption(tiny_model, Corruption("c", "sign_flip", name, None, 1, 0))
    assert apply_edit(model, Edit(op="negate", matrix=name), scratch) is None
    assert torch.equal(get_matrix(model, name), original)
    swapped = Corruption("c", "swap", name, "blocks.0.mlp.fc", 1, 0)
    model = apply_corruption(tiny_model, swapped)
    edit = Edit(op="swap", matrix="blocks.0.mlp.fc", other=name)
    assert apply_edit(model, edit, scratch) is None
    assert torch.equal(get_matrix(model, name), original)


def test_other_ops_change_the_matrix_as_described(tiny_model: GPT, scratch: Path) -> None:
    name = "blocks.0.attn.qkv"
    w = get_matrix(tiny_model, name).clone()
    model = apply_corruption(tiny_model, Corruption("c", "scale", name, None, 1.0, 0))
    apply_edit(model, Edit(op="clip", matrix=name, sigma=1.0), scratch)
    assert float(get_matrix(model, name).abs().max()) <= float(w.std()) + 1e-6
    apply_edit(model, Edit(op="lowrank", matrix=name, rank=2), scratch)
    assert int(torch.linalg.matrix_rank(get_matrix(model, name))) == 2
    apply_edit(model, Edit(op="peer_mean", matrix=name), scratch)
    peers = [get_matrix(model, f"blocks.{i}.attn.qkv") for i in (1, 2)]
    assert torch.allclose(get_matrix(model, name), (peers[0] + peers[1]) / 2)
    apply_edit(model, Edit(op="scale", matrix=name, factor=7.0), scratch)
    apply_edit(model, Edit(op="match_norm", matrix=name), scratch)
    norms = sorted(float(p.norm()) for p in peers)
    assert abs(float(get_matrix(model, name).norm()) - norms[1]) < 1e-4


def test_global_edit_applies_to_every_matrix(tiny_model: GPT, scratch: Path) -> None:
    model = apply_corruption(tiny_model, Corruption("c", "scale", "blocks.0.mlp.fc", None, 1, 0))
    assert apply_edit(model, Edit(op="scale", matrix="*", factor=2.0), scratch) is None
    for name in editable_names(model):
        assert torch.allclose(get_matrix(model, name), 2 * get_matrix(tiny_model, name))
    assert "cannot" in str(apply_edit(model, Edit(op="negate", matrix="*"), scratch))


def test_bad_edits_come_back_as_messages(tiny_model: GPT, scratch: Path) -> None:
    assert "unknown matrix" in str(apply_edit(tiny_model, Edit(op="negate", matrix="x"), scratch))
    assert "needs the field" in str(apply_edit(tiny_model, Edit(op="scale", matrix="*"), scratch))
    bad_swap = Edit(op="swap", matrix="blocks.0.mlp.fc", other="blocks.0.attn.proj")
    assert "shapes" in str(apply_edit(tiny_model, bad_swap, scratch))
    assert isinstance(parse_edit({"op": "melt", "matrix": "x"}), str)
    assert isinstance(parse_edit({"op": "scale", "matrix": "x", "factor": 1e9}), str)
    assert isinstance(parse_edit({"op": "negate", "matrix": "x", "extra": 1}), Edit)


def test_code_edit_runs_in_the_sandbox(tiny_model: GPT, scratch: Path) -> None:
    name = "blocks.0.mlp.proj"
    model = apply_corruption(tiny_model, Corruption("c", "scale", name, None, 1, 0))
    assert apply_edit(model, Edit(op="code", matrix=name, code="W_new = W * 0"), scratch) is None
    assert float(get_matrix(model, name).abs().sum()) == 0.0
    message = apply_edit(model, Edit(op="code", matrix=name, code="import os\nW_new = W"), scratch)
    assert message is not None and message.startswith("code failed")


def test_activation_profile_reports_every_layer(tiny_model: GPT, practice: EncodedSet) -> None:
    rows = activation_profile(tiny_model, practice, tuple([True, False] * 4))
    assert [r["layer"] for r in rows] == [0, 1, 2]
    assert all(r["right_vs_wrong_gap"] is not None for r in rows)
    none_right = activation_profile(tiny_model, practice, tuple([False] * 8))
    assert all(r["right_vs_wrong_gap"] is None for r in none_right)
