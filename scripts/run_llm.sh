#!/bin/sh
# One resumable chunk of language-model episodes (both tasks) for the Ollama model in $1.
# Stops starting new episodes after 5 minutes so the queue's 8-minute limit is never hit.
set -e
uv run weightedit run --tasks repair,improve --editors "llm:$1" --seeds "${2:-0}" --max-minutes 5
