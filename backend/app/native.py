"""本机扩展可选，缺少工具链时仍可使用 Python 路径。"""

import os

native = None
if os.environ.get("VDL_NATIVE") != "0":
    try:
        from . import studio_native as native
    except ImportError:
        if os.environ.get("VDL_NATIVE") == "1":
            raise
