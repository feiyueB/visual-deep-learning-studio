"""Windows 本地启动器，仅绑定回环地址。"""

import argparse
import os
from pathlib import Path
import signal
import socket
import webbrowser

import uvicorn

os.environ["VDL_PORTABLE"] = "1"
parser = argparse.ArgumentParser()
parser.add_argument("--no-browser", action="store_true")
parser.add_argument("--port", type=int)
args = parser.parse_args()
if not os.environ.get("VDL_DATA_DIR"):
    os.environ["VDL_DATA_DIR"] = str(Path(os.environ["LOCALAPPDATA"]) / "VisualDeepLearningStudio" / "data")

# 先占用监听端口，再打开浏览器，避免打开另一个本地应用。
host = "127.0.0.1"
try:
    listener = socket.create_server((host, 8000 if args.port is None else args.port))
except OSError:
    if args.port is not None:
        raise
    listener = socket.create_server((host, 0))

with listener:
    from app.main import app
    from app import DATA_DIR

    port = listener.getsockname()[1]
    url = f"http://{host}:{port}"
    print(f"Visual Deep Learning Studio    {url}\n数据目录  {DATA_DIR}\n按 Ctrl+C 停止服务。", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, access_log=False))
    # 服务关闭后 Uvicorn 会重新发出中断信号。用户主动退出时正常结束启动器。
    signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        server.run(sockets=[listener])
    except KeyboardInterrupt:
        pass
