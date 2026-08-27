#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/shun/elma-check-app"
cd "$PROJECT_ROOT"
exec uv run python app.py "$@"
