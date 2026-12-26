.PHONY: setup lint typecheck test check results report notebook demo

# Jobs that load models go through the shared machine queue when it exists next to this folder.
HEAVY := $(if $(wildcard ../build-queue/heavy.py),python3 ../build-queue/heavy.py --name llm-weight-editing-repair --max-minutes 8 --,)

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## resumable: episodes already in results/raw are skipped; needs Ollama for the agents
	$(HEAVY) sh scripts/run_scripted.sh
	$(HEAVY) sh scripts/run_llm.sh llama3.2:latest 0
	$(HEAVY) sh scripts/run_llm.sh qwen2.5-coder:latest 0
	$(MAKE) report

report:  ## rebuild results/RESULTS.md and the README tables from the stored rows
	uv run weightedit report

notebook:  ## regenerate the self-contained Colab notebook from src/
	uv run python scripts/build_colab_notebook.py

demo:  ## offline; writes docs/demo.txt
	$(HEAVY) uv run weightedit demo
