"""Run the streaming training worker as an isolated subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
TRAINING_TIMEOUT_SECONDS = 180


def stream_training_events(
    graph_payload: dict[str, Any],
    data_id: str,
    *,
    epochs: int,
    learning_rate: float,
    compute_device: str,
) -> Iterator[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    payload = {
        "graph": graph_payload,
        "data_id": data_id,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "compute_device": compute_device,
    }
    process = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-m", "app.training_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        bufsize=1,
        cwd=str(BACKEND_DIR),
        env=env,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdin.write(json.dumps(payload, ensure_ascii=False))
    process.stdin.close()

    emitted_done = False
    try:
        for line in process.stdout:
            stripped = line.strip()
            if not stripped:
                continue
            yield stripped + "\n"
            try:
                event = json.loads(stripped)
                if event.get("type") in {"done", "error"}:
                    emitted_done = True
                    break
            except json.JSONDecodeError:
                emitted_done = True
                yield json.dumps({"type": "error", "error": "训练工作进程返回了无法解析的数据。"}, ensure_ascii=False) + "\n"
                break
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        yield json.dumps({"type": "error", "error": "训练工作进程超时。"}, ensure_ascii=False) + "\n"
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        if not emitted_done:
            stderr = ""
            if process.stderr is not None:
                stderr = process.stderr.read().strip().splitlines()[-3:]
            if stderr:
                yield json.dumps(
                    {"type": "error", "error": "训练进程异常结束：" + " | ".join(stderr)},
                    ensure_ascii=False,
                ) + "\n"
            elif process.returncode not in {0, None}:
                yield json.dumps(
                    {"type": "error", "error": f"训练进程意外退出（code={process.returncode}）。"},
                    ensure_ascii=False,
                ) + "\n"
