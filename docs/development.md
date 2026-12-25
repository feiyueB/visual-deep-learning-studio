# 开发与打包

## 技术栈

- 前端：React 19 + TypeScript + Vite + React Flow (`@xyflow/react`)
- 后端：Python 3.14 + FastAPI + Pydantic
- Rust 扩展通过 PyO3 加速 CSV、计算图调度和梯度快照，PyTorch 负责 CPU / CUDA 算子和自动微分
- 数据处理：NumPy + Pillow + python-multipart
- 实时流：FastAPI StreamingResponse + NDJSON + 独立 PyTorch 训练子进程
- 测试：pytest + FastAPI TestClient + Playwright 无头 Chromium

## 目录

| 路径 | 内容 |
| --- | --- |
| `backend/app/` | FastAPI 路由、图校验、推理与独立训练进程 |
| `backend/native/src/` | Rust 图调度、CSV 和梯度渲染 |
| `frontend/src/` | React 画布、工具窗口和训练可视化 |
| `frontend/public/` | 字体、示例、来源及授权 |
| `backend/tests/`、`frontend/tests/` | pytest 与 Playwright |
| `scripts/`、`packaging/windows/` | 开发入口、打包工具、Windows 运行时清单和启动器 |
| `data/`、`dist/` | 本地开发数据和制品，禁止加入发行源码 |
| `.github/` | 自动检查与协作模板 |

## 环境要求

必需：

- Python 3.12 及以上，建议使用 64 位 Python 3.14
- Node.js 20.19 或 22.12 及以上兼容版本，建议使用 24
- npm
- 安装脚本会检查 PyTorch 并安装 `backend/requirements-api.txt` 中的依赖。

可选：

- 使用原生加速需要 [Rust 稳定版和 Cargo](https://rustup.rs/) 及本平台的链接工具。没有 Cargo 也能使用 Python 版本。
- 使用 CUDA 需要后端机器有兼容的 NVIDIA 显卡和驱动。已在 CUDA GPU、PyTorch 2.14.1+cu130 上验证。

## 安装

在项目根目录运行以下命令。若系统使用 `python3`，请替换第一行的 `python`。

```bash
python backend/setup_backend.py
npm --prefix frontend ci
```

脚本只向项目 `.venv` 安装依赖，不修改驱动或全局 PyTorch。首次创建时，若当前 Python 能找到 torch，虚拟环境将通过 `--system-site-packages` 读取基础解释器的包。已有的 `.venv` 保持原来的隔离设置。脚本会在项目解释器中做小张量运算，能用的 CUDA 版 PyTorch 会直接复用。

| 命令参数 | 行为 |
| --- | --- |
| `--device auto`（默认） | 需要新装时通过 `nvidia-smi` 选择驱动支持的 CUDA 包。无法匹配、下载或验证时说明原因并尝试 CPU。 |
| `--device cuda` | 必须有通过自检的 CUDA 设备，否则报错退出。 |
| `--device cpu` | 配置 CPU 版 PyTorch。只想让某个模型用 CPU 时，在工作台手动选择即可。 |
| `--no-native` | 跳过 Rust 构建，已安装的扩展仍可使用。 |

当 `CUDA_VISIBLE_DEVICES` 为空字符串或 `-1` 时，自动模式会跳过 CUDA 安装，保留已有的可用 CPU 环境。

新装时按 [PyTorch 2.14.1 官方列表](https://pytorch.org/get-started/previous-versions/#v2141) 选择 CUDA 13.2、13.0、12.6 或 CPU 包。[NVIDIA 驱动报告的 CUDA 版本](https://docs.nvidia.com/deploy/nvidia-smi/index.html#cuda-umd-version) 表示驱动支持的上限，实际能否运行以 PyTorch 自检为准。更换环境后请重启后端并刷新页面。

### Rust 加速

安装脚本检测到 Cargo 后会按 `Cargo.lock` 构建 release 版扩展。要单独更新扩展，请停止后端，在项目根目录用项目解释器运行以下命令，再重启服务。

```powershell
.\.venv\Scripts\python.exe backend/build_native.py
```

Linux 和 macOS 使用 `.venv/bin/python backend/build_native.py`。`/api/health` 返回 `"native": true` 即表示扩展已加载。启动后端前可设置环境变量 `VDL_NATIVE=0` 强制使用 Python，或设置 `VDL_NATIVE=1` 要求成功加载扩展。默认在扩展缺失时使用 Python。

- Rust 逐行解析 CSV，NumPy 直接接收特征缓冲区。遇到特殊格式时交由 Python 兼容处理。
- Rust 按拓扑顺序调度 PyTorch 算子，在最后一次读取后释放中间张量引用。反向传播依赖的张量由 PyTorch 保留。
- 在原计算设备批量计算梯度范数，每层最多采样 4096 个元素，合并为一次读回。Rust 负责着色和 PNG 编码。

#### 分项测量示例

Windows、CUDA GPU、PyTorch 2.14.1+cu130。下表对比改动前后的相同输入，耗时取中位数。

| 测量项目 | 改动前 | 启用 Rust 后 |
| --- | ---: | ---: |
| 10,000 × 128 数值 CSV 解析，4 次 | 724 ms | 40 ms |
| 同一 CSV 测试的进程峰值工作集增量 | 130 MiB | 5 MiB |
| Nano-GPT 每轮 7 张梯度快照，CPU | 18.0 ms | 1.1 ms |
| Nano-GPT 每轮 7 张梯度快照，CUDA | 22.6 ms | 1.4 ms |
| 12 层 ReLU 推理的额外峰值显存 | 48 MiB | 8 MiB |

CSV 使用约 6.4 MB 的无标签输入。梯度测试使用形状 `[32,8,16]`，预热 3 轮后测 15 轮，在计时前同步 CUDA。显存测试使用形状 `[128,8192]`，预热后统计 200 次推理的 `max_memory_allocated` 相对增量。以上仅描述对应步骤，端到端耗时还包括子进程启动、数据加载、模型计算等开销。

## 本地启动

在项目根目录运行 `python scripts/dev.py`（Bash 用户也可运行 `bash start.sh`），打开 <http://127.0.0.1:5173>。开发入口直启 Vite 和 Uvicorn。退出时仅停止本次启动的子进程。

需要只用一个进程托管时可先运行 `npm --prefix frontend run build`，再执行以下命令之一。

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend
```

```bash
.venv/bin/python -m uvicorn app.main:app --app-dir backend
```

打开 <http://127.0.0.1:8000>。设置 `VDL_DATA_DIR` 可指定独立数据目录，请使用绝对路径。测试会写入示例数据，测试服务应使用独立目录。

## 生成私有候选包

在项目根目录使用项目解释器执行 `python scripts/package.py` 生成开发者 ZIP。文件列表来自 Git 索引，新增源码须先暂存。解压源码包时使用内置的 `SOURCE_FILES.txt`。构建前检查工作区，包括对已跟踪文件的未提交更改。

Windows x64 构建机还需 64 位 CPython 3.14、可用的 Cargo 和链接器、已安装的前端依赖。

```powershell
.\.venv\Scripts\python.exe scripts\package.py --windows
Get-FileHash dist\*.zip -Algorithm SHA256
```

工具会校验来自 python.org 的嵌入式 Python，按 `packaging/windows/requirements.lock` 的 SHA-256 获取 PyPI 和官方 PyTorch CPU 轮子，并构建 Rust 扩展、前端和依赖许可清单。缓存完整后可加 `--offline`。生成的两个 ZIP 和校验文件位于 `dist/`。本命令不上传文件。

验收时请解压到新目录，在 Windows 运行 `Start.cmd --no-browser --port 8765`，检查 `/api/health`，再用 `VDL_TEST_URL=http://127.0.0.1:8765` 运行浏览器测试。开发环境的前端测试默认使用 5173 端口。

## 测试

Windows 下可将示例中的 `../.venv/bin/python` 替换为 `..\.venv\Scripts\python.exe`。后端命令在仓库根目录开始执行。

```bash
cd backend
../.venv/bin/python -m pytest -q tests
```

后端测试覆盖以下场景。

- PyTorch 版本健康检查
- Rust 与 Python 的 CSV、前向和反向结果、梯度范数及热力图像素对照
- Linear 分类网络形状推断与真实前向传播
- Conv2D 网络形状推断与真实前向传播
- Add 双分支形状推断与真实前向传播
- Iris CSV 上传、标签识别、batch=150 真实分类推理
- 合成回归 CSV 上传、batch=442 真实回归推理
- `.npy` 上传和 batch 推理
- 手写数字图片上传、预览和真实 Conv2D 推理
- 上传数据与 Input 形状不匹配的错误拒绝
- 非法 Conv2D 连接的中文错误解释
- 模型保存、列表、重新加载
- 导出代码内容检查与独立执行
- CPU/CUDA 自检、跳过故障卡、手选设备、CPU 回退及安装脚本的选包策略
- NDJSON 流式训练事件、真实 loss/accuracy 和梯度图片
- 封装模型的保存、列表与重新加载
- Transformer Encoder / Decoder、因果 Attention、PosEncoding、LayerNorm、SwiGLU 的真实前向
- 自定义 Loss（CrossEntropy/AdamW）训练配置
- Transformer 导出代码独立运行

前端：

```bash
cd frontend
npm run build
npx playwright install chromium
npx playwright test
```

浏览器测试覆盖以下场景。

- Iris CSV 通过真实文件选择框上传，显示 `[150,4]` 和数据表预览
- 运行后显示“当前使用的是导入数据。”和 `[150,3]` 分类输出
- Conv2D 上传真实手写数字图片，显示图片预览并输出 `[1,10]`
- 合成回归 CSV 上传后输出 `[442,1]` 回归结果
- 快捷键切换工具窗口、搜索并拖入节点、定位错误、键盘删除修复
- 通过界面保存模型、从服务端列表重新打开
- 新建模型标签页并验证不同标签页状态独立
- 共享设备检测结果，延迟响应保留用户手选的设备
- 当前标签页内切换模型/数据视图
- 导出代码弹窗显示生成的 `nn.Linear(...)` 内容
- 勾选实时可视化后自动新建标签页，显示 Loss/Accuracy 曲线和梯度图像
- Transformer Encoder 示例、Loss/Optimizer 配置与梯度图像
- Attention 模型封装后从“我的封装”一键在新标签页复用
- 模块项重排、数据项跨目录移动、模块库/数据库排序及刷新后持久化
- Nano-GPT 20 节点示例的 next-token 推理、Token Accuracy 和真实梯度图

> 如果全新环境运行 Playwright，需要先执行 `npx playwright install chromium`。Linux 上若缺少浏览器系统库，需要安装 Playwright 对应的系统依赖。当前开发环境已用项目内本地库完成过真实浏览器验证。

## API 概览

- `GET /api/health` 返回后端、PyTorch 版本与 Rust 扩展加载状态
- `GET /api/modules`：模块注册表元数据
- `POST /api/infer`：图校验与形状推断
- `GET /api/compute`：返回可用 CPU/CUDA 设备和并行后端元数据
- `POST /api/custom-models`：把一个已验证模型图封装为可复用模型
- `GET /api/custom-models`：封装模型列表
- `GET /api/custom-models/{id}`：加载封装模型
- `POST /api/data/upload`：上传并解析 CSV/NPY/图片，返回数据 ID、形状与预览
- `DELETE /api/data/{id}`：删除上传数据
- `POST /api/run`：真实 PyTorch 前向传播；可选传 `data_id` 和 `compute_device`
- `POST /api/visualize/stream`：NDJSON 流式返回真实训练指标和梯度热力图
- `POST /api/export/code`：导出独立 PyTorch 源码
- `POST /api/models`：保存模型图
- `GET /api/models`：模型列表
- `GET /api/models/{id}`：加载模型图

## 扩展新模块

当前扩展接口是为后续 AlexNet、ResNet、Transformer、Attention、训练流程和自定义模块预留的。增加一个基础模块通常需要：

1. 在 `backend/app/module_registry.py` 增加模块元数据、参数定义和端口规则。
2. 在 `backend/app/graph_engine.py` 增加该模块的形状推断/参数校验分支。
3. 在 `backend/app/runtime.py` 增加真实 PyTorch 模块或算子。
4. 在 `backend/app/exporter.py` 增加导出代码生成规则。
5. 在前端 `frontend/src/lib/modules.ts` 同步参数目录；若模块端口特殊，在 `frontend/src/components/ModuleNode.tsx` 增加 Handle。
6. 为新模块添加 pytest 形状/执行测试。
