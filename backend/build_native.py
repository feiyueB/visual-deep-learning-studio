"""使用 Cargo 构建当前平台的 PyO3 扩展，安装到项目后端。"""

import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def build(python: str = sys.executable, *, optional: bool = False) -> None:
    env = os.environ.copy()
    local = ROOT.parent / ".venv"
    if (local / "cargo/bin/cargo.exe").exists():
        env["CARGO_HOME"] = str(local / "cargo")
        env["RUSTUP_HOME"] = str(local / "rustup")
        env["PATH"] = str(local / "cargo/bin") + os.pathsep + env["PATH"]
    cargo = shutil.which("cargo", path=env["PATH"])
    if not cargo:
        if optional:
            print("未找到 Cargo，使用 Python 兼容实现。安装 Rust 后可运行 python backend/build_native.py。")
            return
        raise SystemExit("请先安装 Rust 和 Cargo。")

    env["PYO3_PYTHON"] = python
    target = ROOT / "native/target"
    subprocess.run(
        [cargo, "build", "--release", "--locked", "--target-dir", str(target)],
        cwd=ROOT / "native", env=env, check=True,
    )
    library = {"win32": "studio_native.dll", "darwin": "libstudio_native.dylib"}.get(sys.platform, "libstudio_native.so")
    suffix = ".pyd" if os.name == "nt" else ".so"
    source = target / "release" / library
    destination = ROOT / "app" / ("studio_native" + suffix)
    # Windows 会锁定已加载的扩展。重复安装同一版本时无需覆盖。
    if not destination.exists() or not filecmp.cmp(source, destination, shallow=False):
        try:
            shutil.copyfile(source, destination)
        except PermissionError as exc:
            raise SystemExit("无法更新 Rust 扩展，请停止后端并检查项目目录写入权限。") from exc
    subprocess.run([python, "-c", "from app.studio_native import ExecutionPlan, snapshots, read_table"], cwd=ROOT, check=True)
    print("Rust 扩展已就绪。")


if __name__ == "__main__":
    build()
