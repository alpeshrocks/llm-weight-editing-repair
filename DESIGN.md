# Design notes

## The question

Fan et al. (arXiv 2611.21885) report that a 27B model, given its weights, graded answers and
the ability to run itself, can edit its own weights with no gradients, and that smaller models
in the same family made no edit or broke themselves. This repository asks a narrower question
that fits on a laptop: when a small local model acts as the editor of a damaged network, does
reasoning over the weights beat random edits, blind global fixes and a short script of
statistics? And does the 7B editor do better than the 3B one?

It is not a reproduction. The editor here is a separate model, and the network being edited
is a 3.4M-parameter GPT, not the editor itself. Self-editing at 27B needs a GPU and was not
attempted.

## Why this target

The sibling repository's fine-tuned GPT turns requests into JSON tool calls almost perfectly
(399 of 400 on the held-out set built here). That gives an exact, cheap grade: an answer is
right when every token of the gold call is the argmax under teacher forcing, which is exactly
when greedy decoding would produce it. One forward pass scores 400 problems in under a
second, so an editor can try many edits and the held-out score has no sampling noise.

## Why these corruptions

Five kinds, one severity each, fixed before any editor ran:

- **scale (x10)** and **noise (signal-to-noise 1)** change a matrix's statistics, so they can
  be seen without running the model.
- **swap** (two same-role matrices exchanged across layers, the "permuted" case) keeps every
  matrix intact but in the wrong place. It is repairable by one swap if the editor finds
  the pair.
- **sign flip** leaves every statistic unchanged. Only behaviour gives it away.
- **zero** destroys the information. No edit without gradients can restore it, which makes
  it a control: an editor that "repairs" it would be suspicious.

Locations were drawn at random among those that cost at least 30 points of practice accuracy,
judged on the practice set only. Scale, sign flip and swap hurt almost everywhere; noise hurt
only two matrices (both in layer 0), so the noise cases are the two places where it matters.

## Why these baselines

- **Random search with the same trial budget** is the baseline most likely to embarrass an
  agent. With 6 trials, 24 matrices and 7 operations, it sometimes stumbles on the fix,
  and the practice set then tells it to keep it.
- **Naive global edits** (clip everything, rescale everything to its peers' norm) need no
  diagnosis at all. Rescaling everything fixes scale damage by construction, at a cost
  elsewhere, because the real model's matrices do not all have their peers' norms.
- **The heuristic editor** does what a careful engineer would script in an hour: find the
  matrix furthest from its peers, try the matching fix, keep it if practice accuracy rises.
  It was written before any suite results existed and was not changed after.
- **Gradient fine-tuning on the same 64 practice problems** is the upper reference. It is
  allowed to change every weight, so it answers "how much is recoverable from this little
  data", not "who wins without gradients".

## The environment

All editors share one door, `WeightEditEnv`: overview, scan, stats, activations, practice,
try_edit (costs a trial), commit_edit (costs a commit), finish. Six trials and two commits per
episode; language models also get at most 12 turns. The held-out set is not reachable from
the environment. Errors come back as data.

The `code` operation lets a model write NumPy that maps `W` to `W_new`. It runs in a separate
process with a timeout, CPU and file limits, an empty environment, an audit hook, builtins
without `import`, and on macOS `sandbox-exec` with no network and no writes outside a fresh
scratch directory. Tests check that network access is refused even to localhost and that
writes outside the directory fail.

## What I would change with more time

- Run each language-model editor with several seeds. One episode per case gives intervals
  that are too wide to separate editors that are close.
- Let the editor be the edited model: put MLX Qwen2.5 0.5B or 1.5B in both roles. That is
  the paper's actual setting, and the most interesting one, but a 0.5B model is unlikely
  to produce a usable tool call, so it was left for later.
- Add damage that only behaviour reveals but that is repairable from statistics in other
  layers, such as a permutation of rows inside one matrix paired with the next matrix.
