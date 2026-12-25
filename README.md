# Visual Deep Learning Studio

[English](README.en.md) · [使用手册](docs/guide.md) · [开发与打包](docs/development.md) · [贡献指南](CONTRIBUTING.md)

在画布上连接神经网络模块，运行真实的 PyTorch 模型。切换到训练视图，逐轮查看损失、准确率和各层的梯度变化。适用于本机教学和小模型实验。

![模型工作台中的 Iris 三分类网络](docs/screenshot.png)

## Windows 用户

在发行文件中选择 `visual-deep-learning-studio-0.1.0-windows-x64.zip`，完整解压到可写目录。双击 **Start.cmd**，工作台会自动在浏览器打开。关闭时在启动窗口按 `Ctrl+C`。

- 内置前端、Python、CPU 版 PyTorch 和 Rust 扩展，首次启动可以离线进行。
- 如需 NVIDIA 加速，关闭工作台，联网运行 **Enable-CUDA.cmd**，等待运算自检通过后重新启动。需要兼容的驱动和数 GB 空间。
- 用户数据默认保存在 `%LOCALAPPDATA%\VisualDeepLearningStudio\data`。解压新版不会覆盖这个目录。[安装与排错](packaging/windows/README.txt)

## 开发者

使用 Python 3.14、Node.js 24 和 npm。在源码目录执行下列命令。Windows PowerShell 如限制 npm 脚本，可将 `npm` 换为 `npm.cmd`。

```sh
python backend/setup_backend.py
npm --prefix frontend ci
python scripts/dev.py
```

浏览器打开 <http://127.0.0.1:5173>。后端监听本机 8000 端口。按 `Ctrl+C` 停止本次启动的两个进程。使用 `--device cpu --no-native` 可跳过 CUDA 安装和 Rust 构建。安装脚本尽可能复用已有 PyTorch。

## 第一次实验

1. 打开默认的 Iris 三分类模型，点击底部 **加载示例数据 iris.csv**。
2. 点击 **运行**，确认 150 条输入得到形状为 `[150, 3]` 的分类输出。
3. 勾选 **训练并可视化**，点击右上角绿色按钮，在新标签页观察两个线性层的梯度变化。

![训练曲线和梯度热力图](docs/visualization.png)

训练使用随机初始化的权重，展示的是训练集指标。保存模型只保存结构。工作台没有用户认证，建议仅在本机使用。

## 项目与许可

- [架构与测试](docs/development.md) · [更新记录](CHANGELOG.md) · [安全与隐私](SECURITY.md)
- 原创代码和文档按 [MIT](LICENSE) 许可分发。字体、外部数据和依赖保留各自许可，详见[第三方声明](THIRD_PARTY_NOTICES.md)及[数据来源](frontend/public/samples/README.md)。
- 引用本项目时可使用 [CITATION.cff](CITATION.cff)。
