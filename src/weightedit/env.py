"""The weight-editing environment: the only door through which an editor touches the model.

Every editor, scripted or language model, gets the same tools and the same budget:
inspect matrices, compute statistics, probe activations, run the model on the
practice set, try an edit on a copy (costs a trial) and commit an edit (costs a
commit). The held-out set is not reachable from here. Errors come back as data,
because a model has to read them and act.
"""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from weightedit.edits import Edit, apply_edit, parse_edit
from weightedit.gpt import GPT
from weightedit.tasks import EncodedSet, Score, score
from weightedit.tokenizer import BPETokenizer
from weightedit.weights import activation_profile, editable_names, get_matrix, matrix_stats, scan

TOOLS: dict[str, str] = {
    "overview": "list the editable matrices with their shapes, and the budget",
    "scan": "statistics of every editable matrix, with z-scores against same-role matrices "
    "in other layers",
    "stats": 'detailed statistics of one matrix; args {"matrix": name}',
    "activations": "per-layer output sizes on the practice set, and how right and wrong "
    "answers differ",
    "practice": "run the model on the 64 practice problems: accuracy, mean log-probability "
    "and two wrong answers",
    "try_edit": "apply an edit to a copy and report practice results (costs one trial); "
    'args {"edit": {...}}',
    "commit_edit": 'apply an edit to the model for real (costs one commit); args {"edit": {...}}',
    "finish": "stop editing",
}


@dataclass(frozen=True)
class Budget:
    trials: int = 6
    commits: int = 2


@dataclass
class Step:
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class WeightEditEnv:
    model: GPT
    tokenizer: BPETokenizer
    practice: EncodedSet
    scratch: Path
    budget: Budget = field(default_factory=Budget)
    trials_left: int = 0
    commits_left: int = 0
    finished: bool = False
    steps: list[Step] = field(default_factory=list)
    committed: list[Edit] = field(default_factory=list)
    tried: list[Edit] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.trials_left = self.budget.trials
        self.commits_left = self.budget.commits
        self._score: Score | None = None

    # ------------------------------------------------------------------ helpers

    def current_score(self) -> Score:
        if self._score is None:
            self._score = score(self.model, self.practice)
        return self._score

    def budget_line(self) -> str:
        return f"trials left {self.trials_left}, commits left {self.commits_left}"

    def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one tool and record it. Never raises on bad input from an editor."""
        args = args or {}
        if self.finished:
            result: dict[str, Any] = {"error": "the episode has finished"}
        elif tool not in TOOLS:
            result = {"error": f"unknown tool {tool!r}; tools are {', '.join(TOOLS)}"}
        else:
            result = getattr(self, f"_tool_{tool}")(args)
        self.steps.append(Step(tool, args, result))
        return result

    # -------------------------------------------------------------------- tools

    def _tool_overview(self, args: dict[str, Any]) -> dict[str, Any]:
        shapes = {n: list(get_matrix(self.model, n).shape) for n in editable_names(self.model)}
        return {
            "matrices": shapes,
            "budget": self.budget_line(),
            "edit_ops": "scale(factor) negate clip(sigma) match_norm swap(other) "
            "lowrank(rank) peer_mean code(code)",
        }

    def _tool_scan(self, args: dict[str, Any]) -> dict[str, Any]:
        lines = [
            f"{r['matrix']}: fro={r['frobenius']} std={r['std']} max={r['max_abs']} "
            f"zero={r['frac_zero']} kurt={r['kurtosis']} norm_z={r['norm_z_vs_peers']} "
            f"kurt_z={r['kurtosis_z_vs_peers']}"
            for r in scan(self.model)
        ]
        return {"matrices": lines}

    def _tool_stats(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("matrix", ""))
        if name not in editable_names(self.model):
            return {"error": f"unknown matrix {name!r}"}
        return matrix_stats(name, get_matrix(self.model, name)).as_dict()

    def _tool_activations(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "layers": activation_profile(self.model, self.practice, self.current_score().correct)
        }

    def _tool_practice(self, args: dict[str, Any]) -> dict[str, Any]:
        current = self.current_score()
        wrong = [i for i, ok in enumerate(current.correct) if not ok][:2]
        examples = []
        if wrong:
            logits = self.model(self.practice.ids[wrong])
            for row, index in enumerate(wrong):
                mask = self.practice.targets[index] != -100
                expected = self.practice.targets[index][mask].tolist()
                predicted = logits[row].argmax(-1)[mask].tolist()
                examples.append(
                    {
                        "request": self.practice.examples[index].request,
                        "expected": self.tokenizer.decode(expected),
                        "model_output": self.tokenizer.decode(predicted)[:160],
                    }
                )
        return {
            "accuracy": round(current.accuracy, 4),
            "correct": f"{current.n_correct} of {len(current.correct)}",
            "mean_logprob": round(current.mean_logprob, 4),
            "wrong_examples": examples,
        }

    def _edit_from(self, args: dict[str, Any]) -> Edit | str:
        payload = args.get("edit", args)
        return parse_edit(payload)

    def _tool_try_edit(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.trials_left <= 0:
            return {"error": "no trials left; commit an edit or finish"}
        edit = self._edit_from(args)
        if isinstance(edit, str):
            return {"error": edit}
        trial = copy.deepcopy(self.model)
        problem = apply_edit(trial, edit, self.scratch)
        if problem is not None:
            return {"error": problem}
        self.trials_left -= 1
        self.tried.append(edit)
        before, after = self.current_score(), score(trial, self.practice)
        return {
            "edit": edit.short(),
            "practice_accuracy_before": round(before.accuracy, 4),
            "practice_accuracy_after": round(after.accuracy, 4),
            "mean_logprob_before": round(before.mean_logprob, 4),
            "mean_logprob_after": round(after.mean_logprob, 4),
            "budget": self.budget_line(),
        }

    def _tool_commit_edit(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.commits_left <= 0:
            return {"error": "no commits left; finish"}
        edit = self._edit_from(args)
        if isinstance(edit, str):
            return {"error": edit}
        before = self.current_score()
        problem = apply_edit(self.model, edit, self.scratch)
        if problem is not None:
            return {"error": problem}
        self.commits_left -= 1
        self.committed.append(edit)
        self._score = None
        after = self.current_score()
        if self.commits_left == 0:
            self.finished = True
        return {
            "edit": edit.short(),
            "practice_accuracy_before": round(before.accuracy, 4),
            "practice_accuracy_after": round(after.accuracy, 4),
            "budget": self.budget_line(),
        }

    def _tool_finish(self, args: dict[str, Any]) -> dict[str, Any]:
        self.finished = True
        return {"finished": True}
