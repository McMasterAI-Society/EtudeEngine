#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed" >&2
  exit 1
fi

# arbitrary amount of arguments
uv run pytest "$@"