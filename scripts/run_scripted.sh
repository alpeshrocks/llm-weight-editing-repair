#!/bin/sh
# Scripted baselines and the gradient reference, all cases, both tasks. Resumable.
set -e
uv run weightedit run --tasks repair,improve --editors none,naive_clip,naive_norm,heuristic,gradient --seeds 0 --max-minutes 3
uv run weightedit run --tasks repair,improve --editors random_search,random_blind --seeds 0-4 --max-minutes 3.5
