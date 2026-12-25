#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

if [[ -x .venv/Scripts/python.exe ]]; then
  exec .venv/Scripts/python.exe scripts/dev.py
fi
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python scripts/dev.py
fi
echo '请先安装依赖 / Run python3 backend/setup_backend.py && npm --prefix frontend ci' >&2
exit 1
