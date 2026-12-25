"""同时启动本地 API 与 Vite，退出时只关闭自己启动的进程。"""

import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
python = ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
vite = ROOT / "frontend/node_modules/vite/bin/vite.js"
if not python.exists() or not vite.exists():
    sys.exit("请先运行 python backend/setup_backend.py 和 npm --prefix frontend ci。")

processes = []
try:
    processes.append(subprocess.Popen(
        [python, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=ROOT / "backend",
    ))
    processes.append(subprocess.Popen(["node", vite, "--host", "127.0.0.1"], cwd=ROOT / "frontend"))
    while all(p.poll() is None for p in processes):
        time.sleep(0.5)
    sys.exit(next((p.returncode for p in processes if p.returncode), 0))
except KeyboardInterrupt:
    pass
finally:
    for process in processes:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
