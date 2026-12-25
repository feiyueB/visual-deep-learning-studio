"""生成开发者源码包和可离线使用的 Windows x64 发行包。"""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "packaging/windows"
CACHE = ROOT / ".venv/release-cache"
DIST = ROOT / "dist"
PYTHON = "python-3.14.7-embed-amd64.zip"
PYTHON_HASH = "d297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15"
sys.path.insert(0, str(ROOT / "backend"))
from app import __version__
from build_native import build, cargo_env


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sources():
    # 源码 ZIP 自带文件清单，解压后无需 Git 即可再次构建。
    if (ROOT / ".git").exists():
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1]
    else:
        files = (ROOT / "SOURCE_FILES.txt").read_text(encoding="utf-8").splitlines()
    for name in files:
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or path.is_symlink() or not path.is_file()
                or any(part in {".git", ".venv", "node_modules", "target", "__pycache__", "logs", "dist"}
                       for part in path.relative_to(ROOT).parts)
                or name.startswith("data/") and path.name != ".gitkeep"
                or path.name.startswith(".env") or path.suffix in {".key", ".pem", ".pfx", ".npy", ".pyd", ".zip"}):
            raise ValueError(f"请检查源码清单中的文件 {name}")
    return sorted(files)


def licenses(dest, offline):
    # 取实际安装版本的许可文件，保留原作者的署名和版权声明。
    env = cargo_env()
    cargo = shutil.which("cargo", path=env["PATH"])
    args = [cargo, "metadata", "--locked", "--format-version", "1"]
    if offline:
        args.append("--offline")
    metadata = json.loads(subprocess.check_output(args, env=env, cwd=ROOT / "backend/native"))
    crates = [(p["name"], p["version"], Path(p["manifest_path"]).parent)
              for p in metadata["packages"] if p["source"]]
    packages = json.loads((ROOT / "frontend/package-lock.json").read_bytes())["packages"]
    npm = [(n.removeprefix("node_modules/"), p["version"], ROOT / "frontend" / n)
           for n, p in packages.items() if n and not p.get("dev")]
    dest.mkdir()
    for group, entries in (("frontend", npm), ("rust", crates)):
        with (dest / f"{group}.txt").open("w", encoding="utf-8") as f:
            for name, version, directory in entries:
                files = [p for p in directory.iterdir()
                         if p.is_file() and p.name.lower().startswith(("license", "copying", "notice", "unlicense"))]
                if not files:
                    raise RuntimeError(f"缺少 {name} 的许可文本")
                for path in sorted(files):
                    print(f"\n=== {name} {version} / {path.name} ===\n", path.read_text(encoding="utf-8"), file=f)


def runtime(dest, offline):
    CACHE.mkdir(exist_ok=True, parents=True)
    embedded = CACHE / PYTHON
    if not embedded.exists() and not offline:
        with urlopen(f"https://www.python.org/ftp/python/3.14.7/{PYTHON}", timeout=120) as response:
            embedded.write_bytes(response.read())
    if digest(embedded) != PYTHON_HASH:
        raise RuntimeError("Python 运行时校验失败")
    with ZipFile(embedded) as z:
        z.extractall(dest)
    (dest / "python314._pth").write_text("python314.zip\n.\ncuda\npackages\n../backend\n", encoding="ascii")
    locked = ["--require-hashes", "--only-binary=:all:", "--no-deps", "-r", WIN / "requirements.lock"]
    pip = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
    if not offline:
        subprocess.run([*pip, "download", "-d", CACHE, "--extra-index-url",
                        "https://download.pytorch.org/whl/cpu", *locked], check=True)
    subprocess.run([*pip, "install", "-q", "--no-index", "--find-links", CACHE, "--no-compile",
                    "--target", dest / "packages", *locked], check=True)
    # pip 生成的命令行包装器含有构建机绝对路径，桌面版不需要它们。
    for folder in ("bin", "Scripts"):
        path = dest / "packages" / folder
        if path.is_dir():
            shutil.rmtree(path)


def windows(out, files, offline):
    if not (sys.platform == "win32" and sys.version_info[:2] == (3, 14)
            and sys.maxsize > 2**32 and os.environ.get("PROCESSOR_ARCHITECTURE") == "AMD64"):
        sys.exit("Windows 打包需要 Windows x64 和 64 位 CPython 3.14")
    env = dict(os.environ, VITE_API_BASE="")
    subprocess.run(["npm.cmd", "run", "build"], cwd=ROOT / "frontend", env=env, check=True)
    for file in files:
        if file.startswith("backend/app/") and file.endswith(".py") or file in {"LICENSE", "THIRD_PARTY_NOTICES.md"}:
            (out / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / file, out / file)
    # 限定前端产物，拒绝包含未跟踪的 public 文件。
    dist = ROOT / "frontend/dist"
    for path in dist.rglob("*"):
        if path.is_dir():
            continue
        name = path.relative_to(dist).as_posix()
        if not (name == "index.html" or f"frontend/public/{name}" in files
                or re.fullmatch(r"assets/[\w.-]+\.(js|css)", name)):
            raise ValueError(f"前端包含未预期文件 {name}")
        target = out / "frontend/dist" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name in ("Start.cmd", "Enable-CUDA.cmd", "launch.py", "enable_cuda.py", "README.txt"):
        content = (WIN / name).read_text(encoding="utf-8")
        (out / name).write_text(content, encoding="utf-8", newline="\r\n")
    build(output=out / "backend")
    licenses(out / "licenses", offline)
    runtime(out / "runtime", offline)
    subprocess.run([out / "runtime/python.exe", "-B", "-X", "utf8", "-c",
                    "from app.main import app, native; import torch; "
                    "assert native and torch.ones(1).item() == 1 and torch.version.cuda is None"],
                   cwd=out, check=True, env=dict(os.environ, PATH=os.environ["SystemRoot"] + r"\System32"))


def archive(folder, suffix, files):
    prefix = f"visual-deep-learning-studio-{__version__}-{suffix}"
    target = DIST / (prefix + ".zip")
    temporary = target.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=5) as z:
        for name in files:
            z.write(folder / name, prefix + "/" + name)
        if suffix == "source":
            z.writestr(prefix + "/SOURCE_FILES.txt", "\n".join(files) + "\n")
    temporary.replace(target)
    print(target.name, target.stat().st_size, flush=True)
    return f"{digest(target)}  {target.name}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", action="store_true", help="同时构建 Windows CPU 版")
    parser.add_argument("--offline", action="store_true", help="只用本地缓存中的依赖")
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    files = sources()
    hashes = archive(ROOT, "source", files)
    if args.windows:
        with TemporaryDirectory(dir=DIST) as tmp:
            out = Path(tmp)
            windows(out, files, args.offline)
            hashes += archive(out, "windows-x64", sorted(p.relative_to(out).as_posix()
                              for p in out.rglob("*") if p.is_file() and "__pycache__" not in p.parts))
    (DIST / "SHA256SUMS.txt").write_text(hashes, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
