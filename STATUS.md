# Status

Builder state for this repository. Read this first after a restart.

## Done (build finished 2026-12-26)
- Frozen sets (`data/frozen_sets.json`) and corruption suite (`data/corruption_suite.json`).
- All planned local episodes: 187 rows in `results/raw/episodes.jsonl` (scripted baselines,
  gradient reference, Llama 3.2 3B and Qwen 2.5 Coder 7B, repair and improve, seed 0 for agents).
- Dev smoke rows in `results/dev/` (not counted).
- Report generated: `results/RESULTS.md` and the README block (`make report`).
- Demo transcripts: `docs/demo.txt` (real target), `docs/demo_fallback.txt` (no sibling checkpoint).
- Colab notebook `notebooks/colab_editor.ipynb` built from `src/` and tested; not run.
- Sandbox lazy-import bug found and fixed; no recorded episode affected.
- `make check`: ruff, format, mypy strict, 66 tests passing.

## Running
- nothing

## Next (owner or a later build)
- Run the Colab notebook (A100, about 30-45 min estimated), copy rows to `results/colab/`, `make report`.
- More agent seeds: about 31 heavy minutes per seed for both agents.
- Heavy budget 60 min; used about 44 (build-queue/state/log.tsv).
