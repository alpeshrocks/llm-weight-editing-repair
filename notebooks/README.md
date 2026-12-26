# Colab notebook

`colab_editor.ipynb` runs the repair study with two editors too large for the laptop:
Qwen 2.5 7B Instruct and Qwen 2.5 14B Instruct, through Hugging Face `transformers`.
It is generated from `src/` by `make notebook` (`scripts/build_colab_notebook.py`); a test
fails if the committed notebook is out of date.

- **GPU:** A100 (40 GB) recommended. On a smaller GPU (L4, T4) the 14B model loads in 4-bit,
  which changes the editor; the rows record the GPU name in `hardware`.
- **Expected time:** about 30 to 45 minutes in total, of which roughly 10 is downloading the
  two models (about 15 GB and 30 GB). This is an estimate; the notebook has not been run.
- **Uploads needed:** two files from the sibling repository, put in `/content`:
  `pytorch-gpt-tool-calling/runs/toolcall/full.pt` (about 14 MB) and
  `pytorch-gpt-tool-calling/runs/tokenizer.json` (about 48 KB). The notebook stops with a
  message if they are missing.
- **Downloads it makes on Colab:** the Python packages listed in its second cell and the two
  public Qwen models from Hugging Face.
- **Output:** `results/colab/episodes.jsonl`, the same row schema as the local runs with
  `"hardware": "colab-<gpu>"`. Copy it to `results/colab/` here and run `make report`.
  Until then the Colab table in the README says "not yet run".

The notebook rebuilds the practice and held-out sets from the seeded generator and refuses
to run if their hashes differ from `data/frozen_sets.json`.
