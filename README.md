# Visual Deep Learning Studio

一个模块化的深度学习可视化工作台：像搭积木一样拖拽节点、连接模块，点击 **Run** 后由 Python + PyTorch 执行**真实的前向传播**，并展示 Tensor 形状、参数量、运行状态和错误解释。


## 已实现功能

- **React Flow 图形编辑器**：拖拽添加、节点移动、端口连线、删除节点/连线、缩放和平移。
- **模块库**：Input、Linear、Conv2D、ReLU、Flatten、Add、Output。
- **后端形状推断**：自动计算每个节点输入/输出形状，按 PyTorch 规则检查 Linear、Conv2D、Add 等模块。
- **中文错误解释**：例如把 784 维向量接到 Conv2D 时，会明确指出需要 `[batch, C, H, W]` 4D 输入，而不是只报 Python traceback。
- **真实 PyTorch 执行**：后端用结构化计算图动态组装真实 `torch.nn.Module`，在独立子进程中运行 `forward`。不是静态演示、没有写死结果。
- **运行结果面板**：输出形状、参数量、设备、前向耗时、输出 min/max/mean 和数值预览。
- **保存/重新打开**：模型图保存到服务端 `data/models/`，可从“打开”列表重新加载。
- **PyTorch 代码导出**：生成可独立运行的 `.py` 文件，同时写入 `data/exports/` 并提供下载。
- **示例模板**：Linear 分类网络、Conv2D 图像网络、Add 分支示例。
- **内置中文字体子集**：不依赖用户系统是否安装中文字体。
- **安全边界**：后端只解释 JSON 图结构，不执行用户上传的 Python 源码；节点数、输入大小、参数量和运行时间有限制。

## 技术栈

- 前端：React 19 + TypeScript + Vite + React Flow (`@xyflow/react`)
- 后端：Python 3.14 + FastAPI + Pydantic
- 模型执行：PyTorch 2.14.1 CPU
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
│   │   ├── executor.py          # 独立子进程执行与超时控制
│   │   ├── exporter.py          # 导出可独立运行的 PyTorch 代码
│   │   ├── storage.py           # 模型 JSON 保存/加载
│   │   ├── worker.py            # PyTorch 子进程入口
│   │   └── schemas.py
│   └── tests/test_api.py        # 后端/运行/保存导出测试
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # 编辑器主界面与 API 交互
│   │   ├── components/          # 节点、侧栏、检查器、运行面板、弹窗
│   │   ├── lib/api.ts           # 前端 API 客户端
│   │   ├── lib/modules.ts       # 前端模块目录（与后端注册表对应）
│   │   └── lib/templates.ts     # 示例计算图
│   ├── tests/e2e.spec.ts        # 浏览器端完整流程测试
│   └── public/fonts/            # 中文字体子集及许可证
├── data/models/                 # 保存的模型 JSON（运行时生成）
├── data/exports/                # 导出的 PyTorch 代码（运行时生成）
├── start.sh
└── stop.sh
```

## 环境要求

必需：

- Python 3.10+（本项目实际验证于 Python 3.14.7）
- Node.js 20+（实际验证于 Node.js 24.21.0）
- npm
- PyTorch（CPU 版即可；实际验证版本 2.14.1+cpu）

可选：

- CUDA 显卡。代码会检测 `torch.cuda.is_available()`，但当前环境是纯 CPU，未验证 CUDA。
- NumPy 不是运行必需项。当前环境没有安装它，PyTorch 可能打印一条可忽略的 NumPy 初始化提示。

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
2. 初始画布会自动加载 Linear 分类示例，也可以从顶部“加载示例…”选择 Conv2D 或 Add 示例。
3. 从左侧模块库拖入节点；拖动节点右侧端口到另一个节点左侧端口即可连线。
4. 点击节点，在右侧修改参数。形状推断会自动进行。
5. 如果连线不合法，画布、节点和右侧诊断区会显示中文原因。
6. 点击 **Run**，后端执行真实 PyTorch 前向传播。输入使用固定随机种子的随机 Tensor（batch=1）。
7. 点击 **保存** 可保存图结构；点击 **打开** 可从服务端重新加载。
8. 点击 **导出代码** 查看、复制或下载独立运行的 PyTorch 源码。

## 已验证的测试

后端：

```bash
cd backend
../.venv/bin/python -m pytest -q tests/test_api.py
```

实际结果：**8 passed**。覆盖：

- PyTorch 版本健康检查
- Linear 分类网络形状推断与真实前向传播
- Conv2D 网络形状推断与真实前向传播
- Add 双分支形状推断与真实前向传播
- 非法 Conv2D 连接的中文错误解释
- 模型保存、列表、重新加载
- 导出代码内容检查
- 导出的 `.py` 文件独立执行

前端：

```bash
cd frontend
npm run build
npx playwright test
```

实际结果：**1 passed**。浏览器完整流程覆盖：

- React Flow 节点正常渲染
- 自动形状推断完成
- 点击 Run 显示真实 `[1, 10]` / `101,770` 参数结果
- 从模块库添加节点并触发错误
- 键盘删除节点并恢复合法
- 通过界面保存模型、从服务端列表重新打开
- 导出代码弹窗显示 `import torch`、`nn.Linear(784, 128)` 等内容

> 如果全新环境运行 Playwright，需要先执行 `npx playwright install chromium`。Linux 上若缺少浏览器系统库，需要安装 Playwright 对应的系统依赖。当前开发环境已用项目内本地库完成过真实浏览器验证。

## API 概览

- `GET /api/health`：后端与 PyTorch 状态
- `GET /api/modules`：模块注册表元数据
- `POST /api/infer`：图校验与形状推断
- `POST /api/run`：真实 PyTorch 前向传播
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
- 增加模型权重保存/加载和真实数据集输入
- 增加多用户认证、任务队列与更严格的资源隔离

## 当前限制

- 输入 batch 固定为 1，使用随机 Tensor，不提供训练或数据集上传。
- Add 只接受两个形状完全相同的输入，不实现 PyTorch broadcasting。
- 目前只验证了 CPU 执行；CUDA 路径未在真实 GPU 上测试。
- 模型图保存在本服务端本地磁盘，没有登录和权限系统，适合本地开发使用。
- 导出代码是可运行的前向模型，不包含训练循环。
- 前端、后端默认面向本地使用，未做公网部署安全加固。

## 说明

本项目是从空目录新建的实现，没有覆盖任何已有项目文件。运行中生成的模型 JSON 和导出 `.py` 文件位于 `data/`，默认不提交到 Git。
