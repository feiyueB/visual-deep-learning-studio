#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

for name in backend frontend; do
  pid_file="logs/${name}.pid"
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" || true
      echo "已停止 ${name}（PID ${pid}）"
    else
      echo "${name} 进程已不存在"
    fi
    rm -f "$pid_file"
  else
    echo "没有找到 logs/${name}.pid"
  fi
done
