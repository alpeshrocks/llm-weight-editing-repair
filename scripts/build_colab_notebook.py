"""Write notebooks/colab_editor.ipynb: a self-contained Colab run of the larger editors.

The repository is not on GitHub, so the notebook carries the package source in
`%%writefile` cells generated from `src/`. It rebuilds the frozen practice and held-out
sets from the seeded generator and refuses to run if their hashes differ from the
frozen manifest. The two small target files (the sibling's fine-tuned checkpoint and
its tokenizer) must be uploaded to the Colab session by hand; the notebook says so.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = "results/colab/episodes.jsonl"
EDITORS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct")


def _cell(kind: str, text: str) -> dict[str, object]:
    cell: dict[str, object] = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    if kind == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


INTRO = """# Weight-editing agents on a GPU (llm-weight-editing-repair)

Runs the repair study with larger editors than the laptop can hold: Qwen 2.5 7B Instruct
and Qwen 2.5 14B Instruct. Everything else (target model, damaged models, practice and
held-out sets, tools, budgets) is identical to the local run.

**Before running:** choose a GPU runtime (A100 recommended; on a smaller GPU the 14B model
loads in 4-bit), then upload two files from the sibling repository to `/content`:
`pytorch-gpt-tool-calling/runs/toolcall/full.pt` (about 14 MB) and
`pytorch-gpt-tool-calling/runs/tokenizer.json` (about 48 KB).

The last cell names the JSONL file to download into `results/colab/` of the repository.
"""

SETUP = """!pip -q install "pydantic>=2.8" "httpx>=0.27" "transformers>=4.45"
!pip -q install accelerate bitsandbytes
import os, sys
os.makedirs("weightedit/editors", exist_ok=True)
os.makedirs("data", exist_ok=True)
sys.path.insert(0, os.getcwd())
"""

CHECK = """import json, os
from pathlib import Path
for needed in ("full.pt", "tokenizer.json"):
    if not Path(needed).exists():
        raise SystemExit(f"Upload {{needed}} to /content first (see the first cell).")
from weightedit.tasks import write_sets
manifest = write_sets(Path("data"))
FROZEN = {frozen}
for name in ("practice", "heldout"):
    assert manifest[name]["sha256"] == FROZEN[name], f"{{name}} set differs from the frozen one"
Path("data/corruption_suite.json").write_text({suite!r})
print("sets and suite match the frozen versions")
"""

RUN = """import gc, json, os, torch
from pathlib import Path
from weightedit.editors.backends import HFBackend
from weightedit.experiment import Paths, load_context, plan, run_chunk

os.environ["SWR_TARGET"] = "/content/full.pt"
os.environ["SWR_TOKENIZER"] = "/content/tokenizer.json"
os.environ["SWR_SCRATCH"] = "/content/sandbox"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
memory_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if gpu != "none" else 0
ctx = load_context(Paths(Path(".")), need_improve=False)
ctx.hardware = "colab-" + gpu.replace(" ", "-")
rows = Path({rows!r})
for model_id in {editors!r}:
    four_bit = "14B" in model_id and memory_gb < 35
    backend = HFBackend(model_id, load_in_4bit=four_bit)
    items = plan(ctx, ["repair"], ["llm:hf:" + model_id], [0])
    run_chunk(ctx, items, rows, rows.parent / "traces", max_seconds=3 * 3600,
              backends={{"hf:" + model_id: backend}})
    del backend
    gc.collect()
    torch.cuda.empty_cache()
print(sum(1 for _ in rows.open()), "rows written")
"""

LAST = """# Download this file and put it at results/colab/episodes.jsonl in the repository,
# then run `make results` there.
ROWS_FILE = {rows!r}
print(ROWS_FILE)
try:
    from google.colab import files
    files.download(ROWS_FILE)
except ImportError:
    pass
"""


def build(root: Path = ROOT) -> dict[str, object]:
    frozen = json.loads((root / "data" / "frozen_sets.json").read_text())
    suite = (root / "data" / "corruption_suite.json").read_text()
    cells = [_cell("markdown", INTRO), _cell("code", SETUP)]
    for path in sorted((root / "src" / "weightedit").rglob("*.py")):
        relative = path.relative_to(root / "src").as_posix()
        cells.append(_cell("code", f"%%writefile {relative}\n" + path.read_text()))
    hashes = {name: frozen[name]["sha256"] for name in ("practice", "heldout")}
    cells.append(_cell("code", CHECK.format(frozen=repr(hashes), suite=suite)))
    cells.append(_cell("code", RUN.format(rows=ROWS, editors=EDITORS)))
    cells.append(_cell("code", LAST.format(rows=ROWS)))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": cells,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "notebooks" / "colab_editor.ipynb"))
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
