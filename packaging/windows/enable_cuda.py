"""可选的 GPU 支持。保留只读 CPU 运行时，成功自检后再启用。"""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from app.torch_packages import TORCH_VERSION, detect_channel

runtime = Path(sys.executable).parent
target = runtime / "cuda"
channel = detect_channel()
if not channel or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
    sys.exit("没有检测到兼容的 NVIDIA 设备和驱动，请直接运行 Start.cmd。")
if target.exists():
    sys.exit("本目录已启用 CUDA。要恢复 CPU，请关闭工作台并将 runtime/cuda 改名。")

print(f"将从 PyTorch 官方站点下载 {channel}，可能需要数 GB 空间。不会修改驱动或系统 Python。")
with TemporaryDirectory(dir=runtime) as tmp:
    packages = Path(tmp) / "packages"
    subprocess.run([
        sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
        "--only-binary=:all:", "--no-compile", "--no-deps", "--no-cache-dir",
        "--index-url", f"https://download.pytorch.org/whl/{channel}",
        "--target", str(packages), f"torch=={TORCH_VERSION}+{channel}",
    ], check=True)
    # 新进程退出后才移动目录，避免 Windows 锁定正在使用的 DLL。
    check = """import sys
sys.path.insert(0, sys.argv[1])
from app.compute import compute_info
info = compute_info()
if not (info['autoDevice'] or '').startswith('cuda:'):
    sys.exit(info['devices'][-1]['detail'])
print(info['autoDevice'], info['torchVersion'])
"""
    subprocess.run([sys.executable, "-X", "utf8", "-c", check, str(packages)], check=True, timeout=90)
    packages.rename(target)
print("CUDA 已就绪，重新运行 Start.cmd 即可。")
