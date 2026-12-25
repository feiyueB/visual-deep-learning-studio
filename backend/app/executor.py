"""Helpers to run graph execution in a short-lived subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .schemas import GraphDocument

BACKEND_DIR = Path(__file__).resolve().parent.parent
EXECUTION_TIMEOUT_SECONDS = 15


def execute_graph_isolated(
    graph: GraphDocument,
    data_id: str | None = None,
    compute_device: str = "auto",
) -> dict[str, Any]:
    """Execute a graph in a separate Python process with a hard timeout."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    payload = {
        "graph": graph.model_dump(mode="json"),
        "data_id": data_id,
        "compute_device": compute_device,
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "app.worker"],
            input=json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
            capture_output=True,
            cwd=str(BACKEND_DIR),
            env=env,
            timeout=EXECUTION_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "status": "error",
            "error": f"PyTorch 执行超过 {EXECUTION_TIMEOUT_SECONDS} 秒，已安全终止。请缩小模型或输入。",
            "errors": [],
            "warnings": [],
            "parameterCount": 0,
            "outputShape": None,
            "elapsedMs": EXECUTION_TIMEOUT_SECONDS * 1000,
        }

    stdout = completed.stdout.strip()
    if not stdout:
        stderr_tail = completed.stderr.strip().splitlines()[-5:]
        return {
            "success": False,
            "status": "error",
            "error": "PyTorch 工作进程没有返回结果。" + (" " + " | ".join(stderr_tail) if stderr_tail else ""),
            "errors": [],
            "warnings": [],
            "parameterCount": 0,
            "outputShape": None,
            "elapsedMs": 0,
        }

    try:
        payload_result = json.loads(stdout)
    except json.JSONDecodeError:
        return {
            "success": False,
            "status": "error",
            "error": f"PyTorch 工作进程返回了无法解析的结果：{stdout[:500]}",
            "errors": [],
            "warnings": [],
            "parameterCount": 0,
            "outputShape": None,
            "elapsedMs": 0,
        }

    if not payload_result.get("ok"):
        return {
            "success": False,
            "status": "error",
            "error": payload_result.get("error", "未知 PyTorch 错误。"),
            "errors": [],
            "warnings": [],
            "parameterCount": 0,
            "outputShape": None,
            "elapsedMs": 0,
        }
    return payload_result["result"]
