import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "builder", ROOT / "scripts" / "build_colab_notebook.py"
)
assert spec is not None and spec.loader is not None
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def _sources(notebook: dict[str, object]) -> list[str]:
    cells = notebook["cells"]
    assert isinstance(cells, list)
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_notebook_carries_every_source_file_verbatim() -> None:
    sources = _sources(builder.build(ROOT))
    written = {
        s.split("\n", 1)[0].removeprefix("%%writefile "): s.split("\n", 1)[1]
        for s in sources
        if s.startswith("%%writefile")
    }
    files = sorted((ROOT / "src" / "weightedit").rglob("*.py"))
    assert len(written) == len(files)
    for path in files:
        assert written[path.relative_to(ROOT / "src").as_posix()] == path.read_text()


def test_python_cells_parse_and_last_cell_names_the_rows_file() -> None:
    sources = _sources(builder.build(ROOT))
    for source in sources:
        if source.startswith("%%writefile"):
            continue
        ast.parse("\n".join(line for line in source.splitlines() if not line.startswith("!")))
    assert "results/colab/episodes.jsonl" in sources[-1]
    suite = json.loads((ROOT / "data" / "corruption_suite.json").read_text())
    assert suite[0]["case_id"] in sources[-3]


def test_committed_notebook_is_up_to_date() -> None:
    on_disk = json.loads((ROOT / "notebooks" / "colab_editor.ipynb").read_text())
    assert on_disk == json.loads(json.dumps(builder.build(ROOT)))
