# Visual Deep Learning Studio

一个模块化的深度学习可视化工作台：像搭积木一样拖拽节点、连接模块，点击 **Run** 后由 Python + PyTorch 执行**真实的前向传播**，并展示 Tensor 形状、参数量、运行状态和错误解释。


## 已实现功能

- **React Flow 图形编辑器**：拖拽添加、节点移动、端口连线、删除节点/连线、缩放和平移。
- **模块库**：Input、Linear、Conv2D、ReLU、Flatten、Add、Output。
- **后端形状推断**：自动计算每个节点输入/输出形状，按 PyTorch 规则检查 Linear、Conv2D、Add 等模块。
- **中文错误解释**：例如把 784 维向量接到 Conv2D 时，会明确指出需要 `[batch, C, H, W]` 4D 输入，而不是只报 Python traceback。
- **真实 PyTorch 执行**：后端用结构化计算图动态组装真实 `torch.nn.Module`，在独立子进程中运行 `forward`。不是静态演示、没有写死结果。
- **真实数据输入（数据与模型分开显示）**：右侧“数据”面板独立于模型画布和节点参数面板。
- **Linear 数据导入**：支持 `.csv` 和 `.npy`，支持多样本 batch、自动识别表头与标签列。
- **Conv2D 图片导入**：支持 PNG/JPEG/WebP/BMP，按 Input 节点的 `[C,H,W]` 自动灰度/RGB 转换、缩放和归一化。
- **数据预览**：上传后显示文件名、数据形状、单样本形状、batch、标签、数值表格、标签预览和图片缩略图。
- **真实任务示例**：Iris 三分类、合成回归、真实手写数字图片分类；示例数据随项目提供。
- **运行结果面板**：显示输入/输出形状、batch、参数量、设备、前向耗时、数据来源、分类/回归预测预览和输出统计。
- **导入数据标识**：使用上传数据运行时明确显示“当前使用的是导入数据。”。
- **保存/重新打开**：模型图保存到服务端 `data/models/`，可从“打开”列表重新加载；数据与模型分开保存。
- **PyTorch 代码导出**：生成可独立运行的 `.py` 文件，同时写入 `data/exports/` 并提供下载。
- **内置中文字体子集**：不依赖用户系统是否安装中文字体。
- **安全边界**：后端只解释 JSON 图结构，不执行用户上传的 Python 源码；节点数、输入大小、参数量和运行时间有限制。

## 技术栈

- 前端：React 19 + TypeScript + Vite + React Flow (`@xyflow/react`)
- 后端：Python 3.14 + FastAPI + Pydantic
- 模型执行：PyTorch 2.14.1 CPU
- 数据处理：NumPy + Pillow + python-multipart
- 测试：pytest + FastAPI TestClient + Playwright 无头 Chromium

## 项目结构

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 路由、静态前端托管
│   │   ├── module_registry.py   # 模块定义/参数元数据/端口规则
│   │   ├── graph_engine.py      # 图校验与 Tensor 形状推断
│   │   ├── runtime.py           # 动态组装 nn.Module + 真实 forward
│   │   ├── data_store.py        # CSV/NPY/图片解析、形状校验与上传数据存储
│   │   ├── executor.py          # 独立子进程执行与超时控制
│   │   ├── exporter.py          # 导出可独立运行的 PyTorch 代码
│   │   ├── storage.py           # 模型 JSON 保存/加载
│   │   ├── worker.py            # PyTorch 子进程入口
│   │   └── schemas.py
│   └── tests/test_api.py        # 后端/运行/保存导出测试
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # 编辑器主界面与 API 交互
│   │   ├── components/          # 数据面板、节点、侧栏、检查器、运行面板、弹窗
│   │   ├── lib/api.ts           # 前端 API 客户端
│   │   ├── lib/modules.ts       # 前端模块目录（与后端注册表对应）
│   │   └── lib/templates.ts     # 示例计算图
│   ├── tests/e2e.spec.ts        # 浏览器端完整流程测试
│   ├── public/fonts/            # 中文字体子集及许可证
│   └── public/samples/          # Iris、合成回归 和手写数字真实示例数据
├── data/models/                 # 保存的模型 JSON（运行时生成）
├── data/exports/                # 导出的 PyTorch 代码（运行时生成）
├── data/uploads/                # 上传数据解析结果与元数据（运行时生成）
├── start.sh
└── stop.sh
```

## 环境要求

必需：

- Python 3.10+（本项目实际验证于 Python 3.14.7）
- Node.js 20+（实际验证于 Node.js 24.21.0）
- npm
- PyTorch（CPU 版即可；实际验证版本 2.14.1+cpu）
- NumPy、Pillow、python-multipart（已包含在 `backend/requirements-api.txt`）

可选：

- CUDA 显卡。代码会检测 `torch.cuda.is_available()`，但当前环境是纯 CPU，未验证 CUDA。

## 安装

在项目根目录执行：

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements-api.txt
.venv/bin/pip install -r backend/requirements-torch-cpu.txt

cd frontend
npm install
cd ..
```

如果使用 CUDA 或已有 PyTorch，可以跳过 `requirements-torch-cpu.txt`，改用符合本机环境的 PyTorch 安装方式。

## 启动

```bash
./start.sh
```

打开：

- 前端开发地址：<http://localhost:5173>
- 生产页面（后端同时托管已构建前端）：<http://localhost:8000>
- 健康检查：<http://localhost:8000/api/health>

停止：

```bash
./stop.sh
```

也可以手动启动：

```bash
# 终端 1
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000

# 终端 2
cd frontend && npm run dev
```

## 使用方法

1. 打开 <http://localhost:5173>。
2. 初始画布会加载 **Iris 三分类（真实数据）**。顶部“加载示例…”还可以选择 合成回归、手写数字图片分类和 Add 分支示例。
3. 在右侧 **数据** 面板点击“上传 .csv / .npy”或“上传图片”。模型结构和输入数据是两个独立区域。
4. CSV/NPY 会按 Input 节点形状校验；CSV 支持自动识别表头，并可用“标签列”选择自动识别、无标签或最后一列为标签。
5. 上传后数据面板会显示数据形状、单样本形状、batch、标签和数值/图片预览。
6. 点击节点，在右侧修改模型参数；选中节点时会出现独立的“节点参数”面板。
7. 如果数据形状与 Input 不匹配，Run 会被禁用并给出中文原因。
8. 点击 **Run**，后端使用真实 Tensor 执行 PyTorch 前向传播，并显示“当前使用的是导入数据。”。
9. 结果区会展示输入/输出形状、batch、参数量、耗时、分类或回归预测预览；有标签时同时显示真实标签。
10. 点击 **保存** 可保存模型结构；点击 **打开** 可重新加载模型。保存的是模型，不包含上传数据，重新打开后需要重新上传数据。
11. 点击 **导出代码** 查看、复制或下载独立运行的 PyTorch 源码。

### 支持的数据格式

- Linear / 表格数据：`.csv`、`.npy`。
  - CSV 第一行可以是表头，标签列默认自动识别；也可以在数据面板手动指定。
  - 一维数组视为单样本；二维数组视为 `[batch, features]`。
  - 数据会转换成 `float32`，不能包含 NaN/Infinity。
- Conv2D / 图片数据：`.png`、`.jpg`、`.jpeg`、`.webp`、`.bmp`。
  - 图片会按 Input 节点形状 `[C,H,W]` 转为灰度/RGB、缩放到目标大小并归一化到 `[0,1]`。
  - 目前一次上传一张图片，batch=1。
- 文件大小上限 10 MB，元素数量上限 5,000,000，CSV 行数上限 10,000。
- `.npy` 使用 `allow_pickle=False` 读取；上传文件不会被当成 Python 代码执行。

## 已验证的测试

后端：

```bash
cd backend
../.venv/bin/python -m pytest -q tests/test_api.py
```

实际结果：**13 passed**。覆盖：

- PyTorch 版本健康检查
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

前端：

```bash
cd frontend
npm run build
npx playwright test
```

实际结果：**3 passed**。浏览器完整流程覆盖：

- Iris CSV 通过真实文件选择框上传，显示 `[150,4]` 和数据表预览
- Run 显示“当前使用的是导入数据。”和 `[150,3]` 分类输出
- Conv2D 上传真实手写数字图片，显示图片预览并输出 `[1,10]`
- 合成回归 CSV 上传后输出 `[442,1]` 回归结果
- 从模块库添加节点并触发错误、键盘删除恢复
- 通过界面保存模型、从服务端列表重新打开
- 导出代码弹窗显示生成的 `nn.Linear(...)` 内容

> 如果全新环境运行 Playwright，需要先执行 `npx playwright install chromium`。Linux 上若缺少浏览器系统库，需要安装 Playwright 对应的系统依赖。当前开发环境已用项目内本地库完成过真实浏览器验证。

## API 概览

- `GET /api/health`：后端与 PyTorch 状态
- `GET /api/modules`：模块注册表元数据
- `POST /api/infer`：图校验与形状推断
- `POST /api/data/upload`：上传并解析 CSV/NPY/图片，返回数据 ID、形状与预览
- `DELETE /api/data/{id}`：删除上传数据
- `POST /api/run`：真实 PyTorch 前向传播；可选传 `data_id` 使用导入数据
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

后续可扩展方向：

- 将前端模块面板改为完全由 `GET /api/modules` 动态生成
- 加入 ResNet 残差块、Transformer Encoder、Multi-Head Attention 等复合模块
- 增加训练流程节点（损失、优化器、DataLoader）
- 增加模型权重保存/加载、真实数据集训练和评估指标（accuracy / MAE 等）
- 增加多用户认证、任务队列与更严格的资源隔离

## 当前限制

- 当前版本是**推理工作台**，不包含训练。模型权重仍随机初始化，分类/回归预览只证明真实数据、真实 shape 和真实 PyTorch 运算链路，不代表预测精度。
- Conv2D 图片一次上传一张，batch 固定为 1；Linear/NPY 支持多样本 batch。
- Add 只接受两个形状完全相同的输入，不实现 PyTorch broadcasting。
- 模型保存不包含上传数据；重新打开模型后需要重新上传样本。
- 目前只验证了 CPU 执行；CUDA 路径未在真实 GPU 上测试。
- 模型图、上传数据保存在本服务端本地磁盘，没有登录和权限系统，适合本地开发使用。
- 导出代码是可运行的前向模型，不包含数据加载和训练循环。
- 前端、后端默认面向本地使用，未做公网部署安全加固。

## 说明

本项目是从空目录新建的实现，没有覆盖任何已有项目文件。运行中生成的模型 JSON 和导出 `.py` 文件位于 `data/`，默认不提交到 Git。
