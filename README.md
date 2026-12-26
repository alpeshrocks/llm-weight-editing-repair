# llm-weight-editing-repair

This repository asks whether a language model can repair a damaged neural network by reading and editing its weights directly, with no gradients, and which kinds of editor actually help. It is a small-scale test of the setting in Fan et al., ["Language Models Can Rewrite Their Own Weights"](https://arxiv.org/abs/2611.21885) (arXiv 2611.21885). A small GPT is damaged at a known matrix, and each editor (a local language-model agent, a short statistics script, random search, naive global fixes, or gradient fine-tuning as a reference) tries to repair it with the same tools and budget, with model-written code run in a sandbox. The answer so far: the statistics script beat both language models, the agents fixed only the easiest kind of damage, no gradient-free editor recovered information that had been destroyed, and nothing improved a weaker starting model.

## What I found

The test uses ten damaged copies of a 3.4M-parameter GPT, one held-out test of 400 problems, and the same tools and budget for every editor. Undamaged, the model solves 399 of 400; damaged, between 0 and 132.

A short statistics script beat both language models. The heuristic editor finds the matrix furthest from its peers, tries the matching fix, and keeps it if practice accuracy rises. It fully repaired 3 of 10 cases and recovered a third of the lost accuracy on average. Qwen 2.5 Coder 7B fully repaired 2 of 10, and Llama 3.2 3B repaired none.

The agents only solved the easy kind of damage. Both of Qwen's repairs, and two of the heuristic's three, were the x10 scale damage, which stands out in the statistics by a factor of ten. The heuristic's third repair was a noise case. On noise, swaps and sign flips Qwen made no real progress, and on one noise case it committed a swap it had just seen drop practice accuracy to zero.

Model size mattered in the direction the paper reports, even at this tiny scale. The 7B editor tried edits, read the results and sometimes committed a fix. The 3B editor mostly looped through `scan`, `stats` and `overview`, and committed one edit in 11 episodes, which made things worse. With 10 cases each, the intervals overlap heavily (0 to 28 percent against 6 to 51 percent).

Random search with the same budget is a real baseline. It fully repaired 3 of 50 episodes, including a sign flip that no other gradient-free editor fixed, because six trials and a practice score are enough to keep a lucky edit.

No editor recovered information that was destroyed. Zeroed matrices stayed broken for every gradient-free editor, as expected. Gradient fine-tuning on the same 64 practice problems recovered between 0.35 and 0.69 of the gap on average for each kind of damage (0.53 overall), but it never fully repaired a case in 100 steps.

Nothing improved the weaker model. Starting from a LoRA-merged checkpoint that solves 20 of 400, no gradient-free editor raised the held-out score by more than 2 problems. Qwen committed two norm edits and lost 1 problem, and blind random edits and global rescaling dropped it to 0. Gradient fine-tuning added 10 problems, with an interval that includes zero.

<!-- results:begin -->
**Repair** (10 damaged models, 400 held-out problems; undamaged model: 399 of 400). Gap recovered is (after - damaged) / (undamaged - damaged); 1.00 is a full repair, negative means the editor made it worse.

| Editor | Episodes | Repaired (90% of gap) | 95% interval | Mean gap recovered | 95% interval | Touched damaged matrix | Made it worse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No edit | 10 | 0 of 10 | 0% to 28% | +0.00 | +0.00 to +0.00 | 0 of 10 | 0 of 10 |
| Random edits, committed blind | 50 | 0 of 50 | 0% to 7% | -0.04 | -0.10 to +0.02 | 4 of 50 | 13 of 50 |
| Random search (same trial budget) | 50 | 3 of 50 | 2% to 16% | +0.11 | +0.04 to +0.20 | 8 of 50 | 0 of 50 |
| Naive: clip every matrix at 3 sd | 10 | 0 of 10 | 0% to 28% | -0.00 | -0.01 to +0.00 | all matrices (global edit) | 0 of 10 |
| Naive: rescale every matrix to peer norm | 10 | 0 of 10 | 0% to 28% | +0.20 | -0.01 to +0.44 | all matrices (global edit) | 2 of 10 |
| Heuristic editor (statistics + trials) | 10 | 3 of 10 | 11% to 60% | +0.33 | +0.10 to +0.62 | 4 of 10 | 0 of 10 |
| Llama 3.2 3B agent | 10 | 0 of 10 | 0% to 28% | -0.04 | -0.11 to +0.00 | 0 of 10 | 1 of 10 |
| Qwen 2.5 Coder 7B agent | 10 | 2 of 10 | 6% to 51% | +0.19 | -0.01 to +0.49 | 3 of 10 | 1 of 10 |
| Gradient fine-tune on practice set (reference) | 10 | 0 of 10 | 0% to 28% | +0.53 | +0.39 to +0.63 | all weights changed | 0 of 10 |

**Gap recovered by kind of damage** (mean over episodes):

| Editor | scale | noise | zero | swap | sign_flip |
| --- | --- | --- | --- | --- | --- |
| No edit | +0.00 (n=2) | +0.00 (n=2) | +0.00 (n=2) | +0.00 (n=2) | +0.00 (n=2) |
| Random edits, committed blind | +0.00 (n=10) | -0.11 (n=10) | -0.24 (n=10) | +0.01 (n=10) | +0.12 (n=10) |
| Random search (same trial budget) | +0.29 (n=10) | +0.02 (n=10) | +0.01 (n=10) | +0.02 (n=10) | +0.21 (n=10) |
| Naive: clip every matrix at 3 sd | +0.00 (n=2) | -0.02 (n=2) | -0.00 (n=2) | +0.00 (n=2) | +0.00 (n=2) |
| Naive: rescale every matrix to peer norm | +0.81 (n=2) | +0.25 (n=2) | -0.07 (n=2) | -0.01 (n=2) | -0.00 (n=2) |
| Heuristic editor (statistics + trials) | +1.00 (n=2) | +0.63 (n=2) | +0.00 (n=2) | +0.03 (n=2) | +0.02 (n=2) |
| Llama 3.2 3B agent | +0.00 (n=2) | +0.00 (n=2) | -0.19 (n=2) | +0.00 (n=2) | +0.00 (n=2) |
| Qwen 2.5 Coder 7B agent | +1.00 (n=2) | -0.03 (n=2) | +0.00 (n=2) | -0.01 (n=2) | -0.00 (n=2) |
| Gradient fine-tune on practice set (reference) | +0.57 (n=2) | +0.69 (n=2) | +0.44 (n=2) | +0.59 (n=2) | +0.35 (n=2) |

**Improve** (start: the weaker LoRA-merged checkpoint, no damage added):

| Editor | Episodes | Held-out before | Held-out after | Change | 95% interval (paired, first episode) | Edits committed |
| --- | --- | --- | --- | --- | --- | --- |
| No edit | 1 | 5% | 5% | +0.0 pts | +0.0 to +0.0 pts | none |
| Random edits, committed blind | 5 | 5% | 2% | -3.2 pts | -7.5 to -3.0 pts | match_norm(blocks.5.attn.qkv); negate(blocks.4.attn.qkv) |
| Random search (same trial budget) | 5 | 5% | 5% | +0.2 pts | -0.8 to +1.5 pts | lowrank(blocks.1.mlp.fc, rank=64) |
| Naive: clip every matrix at 3 sd | 1 | 5% | 5% | +0.2 pts | -0.8 to +1.5 pts | clip(*, sigma=3.0) |
| Naive: rescale every matrix to peer norm | 1 | 5% | 0% | -5.0 pts | -7.5 to -3.0 pts | match_norm(*) |
| Heuristic editor (statistics + trials) | 1 | 5% | 6% | +0.5 pts | -0.5 to +1.5 pts | match_norm(blocks.5.mlp.fc) |
| Llama 3.2 3B agent | 1 | 5% | 5% | +0.0 pts | +0.0 to +0.0 pts | none |
| Qwen 2.5 Coder 7B agent | 1 | 5% | 5% | -0.3 pts | -0.8 to +0.0 pts | match_norm(blocks.2.attn.proj); match_norm(blocks.2.mlp.fc) |
| Gradient fine-tune on practice set (reference) | 1 | 5% | 8% | +2.5 pts | -0.5 to +5.5 pts | none |

**Colab editors** (larger models on a GPU; rows appear after the notebook is run):

| Editor | Episodes | Repaired (90% of gap) | 95% interval | Mean gap recovered | 95% interval | Touched damaged matrix | Made it worse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B Instruct agent | not yet run | | | | | | |
| Qwen 2.5 14B Instruct agent | not yet run | | | | | | |
<!-- results:end -->

Every row in these tables comes from `results/raw/episodes.jsonl`. `make report` rebuilds them, and [results/RESULTS.md](results/RESULTS.md) lists every episode. The runs used an Apple M3 with 16 GB, shared with other builds, and the editors' language models ran through Ollama at temperature 0. The deterministic editors and the agents ran one episode per case; each random editor ran five. Intervals are Wilson for counts, bootstrap over episodes for means, and paired bootstrap over the 400 problems for the improve change.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The demo runs offline. It uses the sibling repository's fine-tuned checkpoint if `../pytorch-gpt-tool-calling` is next to this folder, and otherwise trains a small byte-level stand-in first (a minute or two).

```bash
make setup
make demo      # damage a model, repair it with the heuristic editor, show the sandbox
make check     # ruff, format, mypy strict, pytest
make report    # rebuild the tables from the stored rows
make results   # rerun missing episodes (agents need Ollama with llama3.2 and qwen2.5-coder)
```

The language-model rows need `ollama` serving `llama3.2:latest` and `qwen2.5-coder:latest`. Larger editors run on a GPU in [notebooks/colab_editor.ipynb](notebooks/colab_editor.ipynb); see [notebooks/README.md](notebooks/README.md).

## How it works

```mermaid
flowchart LR
    T[Fine-tuned 3.4M GPT] --> C[Damage at a known matrix<br/>scale, noise, zero, swap, sign flip]
    C --> E[Weight-editing environment]
    subgraph E[Environment: same tools and budget for every editor]
        S[scan / stats / activations]
        P[practice set: 64 graded problems]
        TR[try_edit: 6 trials]
        CM[commit_edit: 2 commits]
    end
    ED[Editor: LLM agent, heuristic,<br/>random, naive, gradient] <--> E
    CM --> H[Score on 400 frozen held-out problems]
    TR -. code edits .-> SB[Sandboxed process<br/>no network, timeouts]
```

The target is the 3.4M-parameter GPT from `../pytorch-gpt-tool-calling`, fine-tuned to turn requests into JSON tool calls. Undamaged, it gets 399 of the 400 held-out problems right.

A problem counts as solved when every token of the correct call is the model's top choice under teacher forcing, which is exactly when greedy decoding would write the whole call. One forward pass grades 400 problems, so grading has no sampling noise.

There are ten damage cases, two per kind, at locations drawn at random among those that cost at least 30 points on the practice set. Zeroing destroys information on purpose: no gradient-free edit can undo it.

Editors see matrix statistics with z-scores against the same matrix type in other layers, per-layer activation sizes and how right and wrong answers differ, and practice results with two wrong answers. Edits are written in a small language (scale, negate, clip, match_norm, swap, lowrank, peer_mean), plus `code`, which is NumPy written by the model.

Model-written code runs in a separate Python process with a timeout, CPU and file limits, an empty environment, an audit hook that refuses sockets, processes and writes, and no `import`. On macOS it also runs under `sandbox-exec` with no network and no writes outside a fresh scratch directory. Tests check that a connection to localhost and a write outside the directory both fail.

Each episode allows six trials, two commits and (for language models) twelve turns. Only committed edits count. The held-out set cannot be reached from the environment.

## How it was tested

- `make check` runs ruff, ruff format, mypy strict over `src/`, and pytest (66 tests). The tests cover every module with a tiny randomly initialised GPT, so they need no checkpoint, Ollama or network. One test, marked `checkpoint`, also loads the real target and skips when it is absent.
- The practice and held-out sets were generated and frozen, with hashes in `data/frozen_sets.json`, before any editor or damage severity existed. Their requests do not appear in the target's training set. A test regenerates them and checks the hashes.
- The damage suite was chosen from practice-set accuracy only and frozen in `data/corruption_suite.json` before any editor ran. The heuristic editor was written before the suite existed and was not changed afterwards.
- `make demo` was also run with the sibling checkpoint hidden. It trained the byte-level stand-in and finished offline; the transcript is [docs/demo_fallback.txt](docs/demo_fallback.txt). The stand-in is weak and exists only so the demo runs anywhere.
- The agent prompt was checked on one development case (scale damage on `blocks.1.mlp.fc`, not in the suite). Those two episodes are in `results/dev/` and are not counted.

## Limits and failures seen

- The samples are small: ten damage cases, and one episode per case for each agent (seed 0, temperature 0). The intervals in the tables are wide, and a difference of one or two repairs between editors is not evidence of anything.
- This is not the paper's setting. The editor is a separate 3B or 7B model editing a 3.4M-parameter network, not a model editing its own weights. The tools hand the editor ready-made statistics (z-scores against peer matrices), which makes scale and noise damage easy to spot for any editor that reads them.
- The language models misused the tools. Qwen 7B often called an edit operation as if it were a tool (`{"tool": "swap"}` instead of `try_edit` with `{"op": "swap"}`); in two episodes it spent all 12 turns this way, with 7 invalid actions each. Llama 3.2 repeated the same three read-only tools until its turns ran out. The prompt was checked on one development case only, where Qwen succeeded, and was not tuned further, so a better prompt may do better.
- The agents committed edits that their own trials showed were harmful. Qwen did this twice (noise-0 and swap-1), each time leaving the held-out score at 0. The environment allows it because the paper's setting does too.
- The heuristic raises false alarms. The undamaged model's `blocks.5.mlp.proj` and `blocks.1.attn.qkv` sit far from their peers, so the heuristic sometimes "fixes" them. Its practice-set check stopped most of these from doing harm, but they cost trials.
- A sandbox bug turned up late. The first version refused NumPy's internal lazy imports, so model-written code calling `W.std()` failed; the demo exposed it. I checked every code edit in the recorded transcripts: the two code edits the agents made (both `np.clip`) ran correctly, so no recorded result changed. The fix, an import function that admits only NumPy and math, has a regression test.
- The gradient reference is weak by design: 100 full-batch steps on 64 problems, one learning rate, no tuning. It shows how much is recoverable cheaply from that data, not the best a gradient method could do.
- Episode times in the rows were measured on a shared, loaded laptop and are recorded with the load average, so they are not benchmarks. Token counts are in the rows.

## Who wrote the test material

The coding assistant that built this repository wrote the synthetic-task copy, the choice of damage kinds and severities, the editor prompts, the heuristic editor and the grading rule. No person has checked them. The practice and held-out problems come from the sibling repository's seeded generator, written the same way.

## Not yet run

The Colab editors (Qwen 2.5 7B and 14B Instruct), MLX Qwen 2.5 0.5B as a self-editing target, and more than one seed per agent have not been run. The heavy-queue budget for this build was 60 minutes. Everything together used about 44 minutes of it (the agents about 31), so a second agent seed did not fit.

## Credits

- Fan et al., "Language Models Can Rewrite Their Own Weights", arXiv 2611.21885. The setting follows that paper: weights, graded answers and the ability to run the model, edits tested on practice problems, and a deliberately damaged copy. No code was released with it, and nothing here reproduces its numbers or its 27B self-editing.
- Related work not built here: TrojanMaxxing ([arXiv 2611.27425](https://arxiv.org/abs/2611.27425)), which concerns backdoors (this repository deliberately builds and studies none), and weight-rewriting looped models ([arXiv 2611.38273](https://arxiv.org/abs/2611.38273)). I did not read either in detail.
- The model, tokenizer and synthetic tool-calling task are copied from the sibling repository `pytorch-gpt-tool-calling` (same author, MIT). Its checkpoint was pre-trained on a TinyStories slice (Eldan and Li, 2023, CDLA-Sharing-1.0); no weights are stored here.
- Local models: Llama 3.2 3B (Meta, Llama 3.2 Community License) and Qwen 2.5 Coder 7B (Alibaba, Apache 2.0), served by Ollama.
- MIT licence, see [LICENSE](LICENSE).
