"""安装、工作台和计算进程共用的 PyTorch 设备探测。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _unavailable(reason: str, device: str = "cuda") -> dict[str, Any]:
    return {"id": device, "label": device.upper(), "available": False, "detail": reason}


def cuda_devices(torch: Any, index: int | None = None) -> Iterator[dict[str, Any]]:
    """按 PyTorch 可见顺序逐卡验证，运行时可在首张成功的卡处停止。"""
    if not torch.version.cuda:
        install = "Enable-CUDA.cmd" if os.environ.get("VDL_PORTABLE") else "python backend/setup_backend.py"
        yield _unavailable(f"当前 PyTorch 不支持 CUDA，可运行 {install} 配置。")
        return
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception as exc:
        yield _unavailable(f"CUDA 初始化失败（{type(exc).__name__}），请检查 NVIDIA 驱动。")
        return
    if not count:
        yield _unavailable("PyTorch 未发现可用的 CUDA 设备，请检查驱动和 CUDA_VISIBLE_DEVICES。")
        return
    if index is not None and not 0 <= index < count:
        yield _unavailable(f"当前只检测到 {count} 张可见显卡。", f"cuda:{index}")
        return

    for number in range(count) if index is None else [index]:
        device = f"cuda:{number}"
        try:
            props = torch.cuda.get_device_properties(number)
            # 读回运算结果，让不兼容的 CUDA 内核在模型启动前暴露错误。
            if (torch.ones(1, device=device) + 1).item() != 2:
                raise RuntimeError("GPU 自检结果异常")
            yield {
                "id": device,
                "label": f"CUDA {number} · {props.name}",
                "available": True,
                "detail": f"{props.total_memory / 1024**3:.1f} GiB 显存 · CUDA {torch.version.cuda}",
            }
        except Exception as exc:
            reason = str(exc).split("\n", 1)[0][:150] or type(exc).__name__
            yield _unavailable(f"{device} 运算自检失败（{reason}）", device)


def compute_info() -> dict[str, Any]:
    try:
        import torch

        cpu_ok = (torch.ones(1, device="cpu") + 1).item() == 2
        version = torch.__version__
        gpus = list(cuda_devices(torch))
        detail = f"PyTorch CPU · 最多 {min(32, os.cpu_count() or 1)} 线程"
    except Exception as exc:
        cpu_ok = False
        version = None
        detail = f"PyTorch 无法运行（{type(exc).__name__}），请运行 python backend/setup_backend.py。"
        gpus = [_unavailable(detail)]

    cpu = {"id": "cpu", "label": "CPU", "available": cpu_ok, "detail": detail}
    selected = next((gpu for gpu in gpus if gpu["available"]), cpu)
    return {
        "default": "auto",
        "autoDevice": selected["id"] if selected["available"] else None,
        "torchVersion": version,
        "cudaVersion": torch.version.cuda if version else None,
        "parallelBackend": "PyTorch CPU/CUDA",
        "devices": [cpu, *gpus],
    }


def probe_compute(python: str = sys.executable) -> dict[str, Any]:
    """在短生命周期的进程内自检，避免 API 服务持续占用显存。"""
    result = subprocess.run(
        [python, str(Path(__file__).resolve())],
        capture_output=True,
        timeout=45,
        check=True,
    )
    return json.loads(result.stdout)


if __name__ == "__main__":
    print(json.dumps(compute_info()))
