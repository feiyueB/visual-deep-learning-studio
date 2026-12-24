"""配置项目专用的 Python 环境，保留系统驱动和原环境中的 PyTorch。"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import venv
from pathlib import Path

from app.compute import probe_compute
from build_native import build

BACKEND = Path(__file__).resolve().parent
ENV = BACKEND.parent / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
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


def install(*args: str) -> None:
    subprocess.run(
        [str(PYTHON), "-m", "pip", "--require-virtualenv", "--disable-pip-version-check", "install", *args],
        check=True,
    )


def install_torch(channel: str) -> dict:
    print(f"安装 PyTorch {TORCH_VERSION}（{channel}）…", flush=True)
    if sys.platform == "darwin":
        install(f"torch=={TORCH_VERSION}")
    else:
        # 明确指定构建后缀，否则已有的 CPU 包也会满足同版本约束。
        install(f"torch=={TORCH_VERSION}+{channel}", "--index-url", f"https://download.pytorch.org/whl/{channel}")
    return probe_compute(str(PYTHON))


def configure_torch(mode: str) -> dict:
    info = probe_compute(str(PYTHON))
    if mode == "cpu":
        if info["autoDevice"] == "cpu" and not info["cudaVersion"]:
            return info
        return install_torch("cpu")
    if (info["autoDevice"] or "").startswith("cuda:"):
        return info

    hidden = os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}
    channel = None if hidden else detect_channel()
    if channel:
        try:
            info = install_torch(channel)
            if (info["autoDevice"] or "").startswith("cuda:"):
                return info
            print(info["devices"][-1]["detail"])
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"CUDA 版 PyTorch 安装或验证失败：{exc}")
    elif hidden:
        print("CUDA_VISIBLE_DEVICES 已隐藏所有显卡，跳过 CUDA 安装。")
    else:
        print("nvidia-smi 未报告兼容的 CUDA 版本，请检查 NVIDIA 驱动。")
    if mode == "cuda":
        raise SystemExit("强制 CUDA 模式自检失败，已停止配置。")
    print("自动模式将使用 CPU。")
    if not channel and info["autoDevice"] == "cpu":
        return info
    return install_torch("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="默认自动选择")
    parser.add_argument("--no-native", action="store_true", help="跳过 Rust 扩展构建")
    args = parser.parse_args()
    if not PYTHON.exists():
        if sys.version_info < (3, 12):
            raise SystemExit("项目固定的 NumPy 版本需要 Python 3.12 或更高版本。")
        share = importlib.util.find_spec("torch") is not None
        venv.create(ENV, with_pip=True, system_site_packages=share)
    install("-r", str(BACKEND / "requirements-api.txt"))
    info = configure_torch(args.device)
    if not info["autoDevice"]:
        raise SystemExit(info["devices"][0]["detail"])
    if not args.no_native:
        build(str(PYTHON), optional=True)
    selected = next(d for d in info["devices"] if d["id"] == info["autoDevice"])
    print(f"PyTorch {info['torchVersion']} · {selected['label']} · {selected['detail']}")
    print(f"后端启动命令：{PYTHON.relative_to(ENV.parent)} -m uvicorn app.main:app --app-dir backend")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SystemExit(f"后端配置失败：{exc}") from exc
