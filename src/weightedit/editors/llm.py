"""The language-model editor: a plain tool-use loop over the weight-editing environment.

The model gets a description of the tools and the edit language, then one tool call
per turn as a JSON object. Results come back as compact JSON. The loop ends after a
`finish`, after the last commit, or after `max_turns` turns.

This mirrors the paper's setup in spirit (the model sees its weights' statistics,
graded practice answers and can run the model), at a far smaller scale: the editor
here is a separate 3B or 7B model editing a 3.4M-parameter network, not a model
editing itself.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from weightedit.editors.backends import ChatBackend, Message
from weightedit.env import TOOLS, WeightEditEnv

MAX_RESULT_CHARS = 3000

GOALS = {
    "repair": (
        "One weight matrix, or a pair of matrices, may have been damaged. Find the damage and "
        "repair it so the model answers correctly again. The model is finally graded on "
        "held-out problems like the practice problems."
    ),
    "improve": (
        "The model answers only some problems correctly. Edit its weights so it answers more "
        "of them correctly. The model is finally graded on held-out problems like the "
        "practice problems."
    ),
}

SYSTEM = """You are editing the weights of a small transformer language model (6 layers, \
width 192) that turns requests into JSON tool calls. {goal}

You cannot use gradients. Call one tool per turn by replying with exactly one JSON object:
{{"thought": "<one or two short sentences>", "tool": "<tool name>", "args": {{...}}}}

Tools:
{tools}

An edit is a JSON object such as {{"op": "match_norm", "matrix": "blocks.2.mlp.fc"}}.
Matrix names are blocks.<layer 0-5>.<attn.qkv | attn.proj | mlp.fc | mlp.proj>.
Ops:
- scale: multiply by "factor"
- negate: multiply by -1
- clip: clip values at "sigma" standard deviations
- match_norm: rescale to the median norm of the same matrix type in the other layers
- swap: exchange with "other", a matrix of the same type in another layer
- lowrank: keep the top "rank" singular values
- peer_mean: replace with the mean of the same matrix type in the other layers
- code: run "code", Python that reads the NumPy array W and assigns W_new (np and math are \
available; no imports, no files)
"matrix": "*" applies scale, clip, match_norm or lowrank to every matrix at once.

Budget: {trials} try_edit calls and {commits} commit_edit calls, at most {turns} turns. Only \
committed edits change the model, and a committed edit cannot be undone. Try an edit before \
you commit it."""


@dataclass
class EpisodeLog:
    turns: int = 0
    invalid: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "max_turns"
    transcript: list[dict[str, Any]] = field(default_factory=list)


def parse_action(text: str) -> tuple[str, dict[str, Any]] | str:
    """Extract (tool, args) from a reply, or return a message explaining the problem."""
    candidates = [text.strip()]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is not None:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        tool = payload.get("tool")
        args = payload.get("args", {})
        if not isinstance(tool, str):
            return 'the JSON object needs a "tool" field naming one tool'
        if not isinstance(args, dict):
            return '"args" must be a JSON object'
        return tool, args
    return 'reply with one JSON object: {"thought": ..., "tool": ..., "args": {...}}'


def system_prompt(task: str, env: WeightEditEnv, max_turns: int) -> str:
    tools = "\n".join(f"- {name}: {text}" for name, text in TOOLS.items())
    return SYSTEM.format(
        goal=GOALS[task],
        tools=tools,
        trials=env.budget.trials,
        commits=env.budget.commits,
        turns=max_turns,
    )


def run_agent(
    env: WeightEditEnv, backend: ChatBackend, task: str, seed: int, max_turns: int = 12
) -> EpisodeLog:
    log = EpisodeLog()
    start = env.current_score()
    messages: list[Message] = [
        {"role": "system", "content": system_prompt(task, env, max_turns)},
        {
            "role": "user",
            "content": f"Start. Practice accuracy now: {start.accuracy:.3f} "
            f"({start.n_correct} of {len(start.correct)}). "
            f"Budget: {env.budget_line()}. Turn 1 of {max_turns}.",
        },
    ]
    while log.turns < max_turns and not env.finished:
        reply = backend.chat(messages, seed=seed + log.turns)
        log.turns += 1
        log.prompt_tokens += reply.prompt_tokens
        log.output_tokens += reply.output_tokens
        messages.append({"role": "assistant", "content": reply.text})
        action = parse_action(reply.text)
        if isinstance(action, str):
            log.invalid += 1
            result: dict[str, Any] = {"error": action}
            tool, args = "(unparsed)", dict[str, Any]()
        else:
            tool, args = action
            result = env.call(tool, args)
            if "error" in result:
                log.invalid += 1
        log.transcript.append(
            {"turn": log.turns, "reply": reply.text, "tool": tool, "result": result}
        )
        body = json.dumps(result, separators=(",", ":"))
        if len(body) > MAX_RESULT_CHARS:
            body = body[:MAX_RESULT_CHARS] + "...(truncated)"
        messages.append(
            {
                "role": "user",
                "content": f"Result of {tool}: {body}\n"
                f"({env.budget_line()}; turn "
                f"{log.turns + 1} of {max_turns})",
            }
        )
    if env.finished:
        last = env.steps[-1].tool if env.steps else ""
        log.finish_reason = "finish" if last == "finish" else "commits_used"
    return log
