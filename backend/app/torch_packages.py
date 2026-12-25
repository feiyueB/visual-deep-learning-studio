"""安装程序和 Windows 发行包使用同一份官方 PyTorch 选包规则。"""

import re
import subprocess

TORCH_VERSION = "2.14.1"


def cuda_channel(output: str) -> str | None:
    """按驱动支持的上限选择此版 PyTorch 发布的 CUDA 包。"""
    match = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", output)
    if match:
        version = tuple(map(int, match.groups()))
        for minimum, channel in [((13, 2), "cu132"), ((13, 0), "cu130"), ((12, 6), "cu126")]:
            if version >= minimum:
                return channel
    return None


def detect_channel() -> str | None:
    try:
        output = subprocess.check_output(["nvidia-smi"], timeout=10, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return cuda_channel(output.decode(errors="replace"))
