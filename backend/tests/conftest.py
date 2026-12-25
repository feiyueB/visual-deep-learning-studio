"""将测试文件与开发者的项目和上传记录隔离。"""

import os
import tempfile

# 测试导入 app 时就要设置路径，子进程也会继承它。
_storage = tempfile.TemporaryDirectory(prefix="studio-tests-")
os.environ["VDL_DATA_DIR"] = _storage.name
