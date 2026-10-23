#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p logs

if [[ ! -x .venv/bin/python ]]; then
  echo "错误：没有找到 .venv。请先按 README 安装 Python 依赖。" >&2
  exit 1
fi
if [[ ! -d frontend/node_modules ]]; then
  echo "错误：没有找到 frontend/node_modules。请先执行 cd frontend && npm install。" >&2
  exit 1
fi

if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
  echo "后端已在运行：http://localhost:8000"
else
  setsid nohup .venv/bin/python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 \
    > logs/backend.log 2>&1 < /dev/null &
  echo $! > logs/backend.pid
  echo "已启动后端（PID $(cat logs/backend.pid)）"
fi

if curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
  echo "前端已在运行：http://localhost:5173"
else
  (
    cd frontend
    setsid nohup npm run dev > ../logs/frontend.log 2>&1 < /dev/null &
    echo $! > ../logs/frontend.pid
  )
  echo "已启动前端（PID $(cat logs/frontend.pid)）"
fi

sleep 2
echo
echo "Visual Deep Learning Studio:"
echo "  前端开发地址: http://localhost:5173"
echo "  后端 API/生产页面: http://localhost:8000"
echo "  健康检查:     http://localhost:8000/api/health"
echo
curl -fsS http://127.0.0.1:8000/api/health || true
echo
