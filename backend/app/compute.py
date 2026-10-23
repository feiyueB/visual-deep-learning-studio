"""Compute device discovery for CPU/CUDA execution."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def compute_info() -> dict[str, Any]:
    """Detect available local compute backends.

    The frontend uses this to enable/disable the device selector.  Both normal
    inference and streaming visualization pass the chosen ``compute_device`` to
    their isolated PyTorch worker.
    """
    devices: list[dict[str, Any]] = [
        {
            "id": "cpu",
            "label": "本地 CPU",
            "available": True,
            "detail": f"PyTorch CPU · 最多 {min(32, os.cpu_count() or 1)} 线程",
        }
    ]
    default = "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            for index in range(count):
                properties = torch.cuda.get_device_properties(index)
                total_gb = properties.total_memory / (1024 ** 3)
                devices.append(
                    {
                        "id": f"cuda:{index}",
                        "label": f"CUDA GPU {index}: {properties.name}",
                        "available": True,
                        "detail": f"{total_gb:.1f} GB 显存 · CUDA {torch.version.cuda}",
                    }
                )
            if devices:
                default = "cpu"
        else:
            devices.append(
                {
                    "id": "cuda",
                    "label": "CUDA GPU",
                    "available": False,
                    "detail": f"未检测到 CUDA（PyTorch CUDA 构建: {torch.version.cuda or '否'}）",
                }
            )
    except Exception as exc:  # pragma: no cover - depends on local runtime
        devices.append(
            {
                "id": "cuda",
                "label": "CUDA GPU",
                "available": False,
                "detail": f"CUDA 探测失败：{type(exc).__name__}",
            }
        )

    return {
        "default": default,
        "parallelBackend": "PyTorch CPU/CUDA",
        "devices": devices,
    }
