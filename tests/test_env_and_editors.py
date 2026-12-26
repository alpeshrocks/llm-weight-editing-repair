import json
import random
from pathlib import Path

import torch

from weightedit.corrupt import Corruption, apply_corruption
from weightedit.editors.backends import ScriptedBackend
from weightedit.editors.gradient import finetune
from weightedit.editors.llm import parse_action, run_agent, system_prompt
from weightedit.editors.scripted import SCRIPTED, diagnose, random_edit
from weightedit.env import Budget, WeightEditEnv
from weightedit.gpt import GPT, ModelConfig
from weightedit.tasks import EncodedSet, score
from weightedit.tokenizer import BPETokenizer
from weightedit.weights import get_matrix, scan


def _env(
    model: GPT,
    tokenizer: BPETokenizer,
    practice: EncodedSet,
    scratch: Path,
    budget: Budget | None = None,
) -> WeightEditEnv:
    return WeightEditEnv(model, tokenizer, practice, scratch, budget or Budget(trials=2, commits=1))


def test_tools_return_data_and_errors_never_raise(tiny_model, tokenizer, practice, scratch) -> None:
    env = _env(tiny_model, tokenizer, practice, scratch)
    assert len(env.call("overview")["matrices"]) == 12
    assert len(env.call("scan")["matrices"]) == 12
    assert env.call("stats", {"matrix": "blocks.0.mlp.fc"})["shape"] == (64, 16)
    assert "error" in env.call("stats", {"matrix": "nope"})
    assert len(env.call("activations")["layers"]) == 3
    report = env.call("practice")
    assert report["correct"].endswith("of 8") and len(report["wrong_examples"]) == 2
    assert "error" in env.call("teleport")
    assert "error" in env.call("try_edit", {"edit": {"op": "melt"}})


def test_trials_do_not_change_the_model_and_budgets_hold(
    tiny_model, tokenizer, practice, scratch
) -> None:
    env = _env(tiny_model, tokenizer, practice, scratch)
    before = get_matrix(env.model, "blocks.0.mlp.fc").clone()
    edit = {"op": "scale", "matrix": "blocks.0.mlp.fc", "factor": 3.0}
    assert "practice_accuracy_after" in env.call("try_edit", {"edit": edit})
    assert torch.equal(get_matrix(env.model, "blocks.0.mlp.fc"), before)
    env.call("try_edit", edit)
    assert "no trials left" in env.call("try_edit", {"edit": edit})["error"]
    env.call("commit_edit", {"edit": edit})
    assert torch.allclose(get_matrix(env.model, "blocks.0.mlp.fc"), 3 * before)
    assert env.finished and "finished" in env.call("scan")["error"]
    assert len(env.tried) == 2 and len(env.committed) == 1


def test_diagnosis_proposes_the_matching_fix(tiny_model) -> None:
    scaled = apply_corruption(tiny_model, Corruption("c", "scale", "blocks.1.mlp.fc", None, 10, 0))
    first = diagnose(scan(scaled))[0]
    assert (first.op, first.matrix) == ("match_norm", "blocks.1.mlp.fc")
    zeroed = apply_corruption(tiny_model, Corruption("c", "zero", "blocks.2.attn.qkv", None, 1, 0))
    assert diagnose(scan(zeroed))[0].op == "peer_mean"
    torch.manual_seed(1)
    six = GPT(ModelConfig(vocab_size=64, n_layer=6, n_head=2, d_model=16))
    model = apply_corruption(six, Corruption("c", "scale", "blocks.0.mlp.fc", None, 6, 0))
    with torch.no_grad():
        get_matrix(model, "blocks.2.mlp.fc").mul_(1 / 6)
    swaps = [e for e in diagnose(scan(model)) if e.op == "swap"]
    assert swaps and {swaps[0].matrix, swaps[0].other} == {"blocks.0.mlp.fc", "blocks.2.mlp.fc"}
    assert diagnose(scan(six)) == []


def test_heuristic_commits_only_improvements(
    tiny_model, tokenizer, practice, scratch, monkeypatch
) -> None:
    damaged = apply_corruption(tiny_model, Corruption("c", "scale", "blocks.1.mlp.fc", None, 10, 0))
    env = _env(damaged, tokenizer, practice, scratch, Budget(trials=4, commits=2))
    SCRIPTED["heuristic"](env, random.Random(0))
    assert env.tried and env.tried[0].op == "match_norm"
    for edit in env.committed:
        assert edit.matrix == "blocks.1.mlp.fc"
    assert env.finished


def test_every_scripted_editor_runs(tiny_model, tokenizer, practice, scratch) -> None:
    for name, editor in SCRIPTED.items():
        env = _env(
            apply_corruption(tiny_model, Corruption("c", "zero", "blocks.0.mlp.fc", None, 1, 0)),
            tokenizer,
            practice,
            scratch,
        )
        editor(env, random.Random(1))
        assert env.finished, name
        assert len(env.tried) <= 2 and len(env.committed) <= 1


def test_random_edits_are_valid(tiny_model, tokenizer, practice, scratch) -> None:
    env = _env(tiny_model, tokenizer, practice, scratch)
    rng = random.Random(0)
    for _ in range(30):
        from weightedit.edits import apply_edit

        assert apply_edit(env.model, random_edit(env, rng), scratch) is None


def test_gradient_reference_lowers_the_loss(tiny_model, practice) -> None:
    losses = finetune(tiny_model, practice, steps=15)
    assert losses[-1] < losses[0]
    assert not tiny_model.training


def test_parse_action_handles_noise() -> None:
    assert parse_action('{"tool": "scan", "args": {}}') == ("scan", {})
    assert parse_action('Sure! {"thought": "x", "tool": "stats", "args": {"matrix": "m"}} ok') == (
        "stats",
        {"matrix": "m"},
    )
    assert isinstance(parse_action("no json here"), str)
    assert isinstance(parse_action('{"args": {}}'), str)
    assert isinstance(parse_action('{"tool": "scan", "args": [1]}'), str)


def test_agent_loop_runs_tools_and_stops_after_last_commit(
    tiny_model, tokenizer, practice, scratch
) -> None:
    edit = {"op": "negate", "matrix": "blocks.0.attn.proj"}
    backend = ScriptedBackend(
        [
            '{"thought": "look", "tool": "scan", "args": {}}',
            "not json",
            json.dumps({"tool": "try_edit", "args": {"edit": edit}}),
            json.dumps({"tool": "commit_edit", "args": edit}),
            '{"tool": "scan", "args": {}}',
        ]
    )
    env = _env(tiny_model, tokenizer, practice, scratch)
    log = run_agent(env, backend, "repair", seed=0, max_turns=10)
    assert log.turns == 4 and log.invalid == 1
    assert log.finish_reason == "commits_used"
    assert [e.op for e in env.committed] == ["negate"]
    assert "Result of scan" in backend.seen[1][-1]["content"]
    assert "turn 2 of 10" in backend.seen[1][-1]["content"]


def test_agent_loop_respects_max_turns(tiny_model, tokenizer, practice, scratch) -> None:
    env = _env(tiny_model, tokenizer, practice, scratch)
    log = run_agent(env, ScriptedBackend(['{"tool": "scan", "args": {}}'] * 9), "improve", 0, 3)
    assert log.turns == 3 and log.finish_reason == "max_turns"
    prompt = system_prompt("improve", env, 3)
    assert "answers more" in prompt and "2 try_edit" in prompt


def test_scores_are_unchanged_by_reading_tools(tiny_model, tokenizer, practice, scratch) -> None:
    env = _env(tiny_model, tokenizer, practice, scratch)
    before = score(env.model, practice)
    for tool in ("overview", "scan", "activations", "practice"):
        env.call(tool)
    assert score(env.model, practice) == before
