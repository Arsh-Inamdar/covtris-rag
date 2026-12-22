#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Install Python 3.10 or newer, then run setup again." >&2
  exit 1
fi
exec python3 -m src.launcher "$@"
