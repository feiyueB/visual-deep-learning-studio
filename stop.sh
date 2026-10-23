#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

stop_pid_group() {
  local pid="$1"
  if kill -0 "$pid" 2>/dev/null; then
    kill -- "-${pid}" 2>/dev/null || kill "$pid" 2>/dev/null || true
  fi
}

for name in backend frontend; do
  pid_file="logs/${name}.pid"
  if [[ -f "$pid_file" ]]; then
    stop_pid_group "$(cat "$pid_file")"
    rm -f "$pid_file"
    echo "已停止 ${name}"
  else
    echo "没有找到 logs/${name}.pid"
  fi
done

# Also stop orphaned dev-server children that may have been detached by npm.
for port in 5173 8000; do
  while read -r pid; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done < <(ss -ltnp 2>/dev/null | awk -v p=":${port}" '$4 ~ p { if (match($0, /pid=[0-9]+/)) print substr($0, RSTART+4, RLENGTH-4) }')
done
sleep 1
