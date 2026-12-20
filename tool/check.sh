#!/usr/bin/env bash
# Every check a change must pass. The pre-commit hook and GitHub run this same file,
# so they can never disagree.
set -euo pipefail
cd "$(dirname "$0")/.."

run() { printf '\n▸ %s\n' "$*"; "$@"; }

run uv lock --check
run uv run ruff format --check .
run uv run ruff check .
run uv run mypy
run uv run pytest -q
