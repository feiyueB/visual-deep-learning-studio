"""工作台后端和各个独立进程共享的数据目录。"""

import os
from pathlib import Path

__version__ = "0.1.0"
DATA_DIR = Path(os.environ.get("VDL_DATA_DIR") or Path(__file__).resolve().parents[2] / "data").resolve()
