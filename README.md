# Visual Deep Learning Studio

[English](README.en.md) · [使用手册](docs/guide.md) · [开发指南](docs/development.md)

在浏览器里拖拽搭建神经网络，查看每层的数据形状，再用自己的数据训练。内置鸢尾花分类、手写数字和文本预测等示例，全部在本机运行。

## 5 分钟跑通第一个模型

**Windows 64 位**　在 GitHub 的 **Releases → v0.1.0** 下载 `visual-deep-learning-studio-0.1.0-windows-x64.zip`，完整解压后双击 **Start.cmd**。浏览器会自动打开，无需安装 Python 或显卡驱动就能用 CPU 体验。只有源码时请看[从源码启动](#从源码启动)。

1. **加载数据**　保留默认的 Iris 三分类模型，点击底部 **加载示例数据 iris.csv**。点画布上方的 **数据** 可以查看 150 朵鸢尾花的四项测量值。
2. **运行模型**　点击右上角 **运行**。底部出现 `[150, 3]` 就成功了，每朵花对应三个品种的得分。
3. **观察训练**　勾选 **训练并可视化**，将轮数设为 30，点击右上角绿色按钮。新标签页会显示损失、训练集准确率和梯度热力图。

右上角 **设置 → 界面语言 → English** 可切换英文。退出时在启动窗口按 `Ctrl+C`。[Windows 安装与排错](packaging/windows/README.txt)

| 点击节点查看参数 | 预览示例数据 |
| --- | --- |
| [![选中 Linear 层查看输入输出形状](docs/screenshot.png)](docs/screenshot.png) | [![Iris 数据表和品种标签](docs/data.png)](docs/data.png) |
| **检查推理结果** | **观察训练过程** |
| [![运行后得到 150 行、3 列的输出](docs/run.png)](docs/run.png) | [![30 轮训练曲线和两层梯度热力图](docs/visualization.png)](docs/visualization.png) |

每次运行从随机权重开始，保存模型只保留网络结构。请仅在本机使用。

## 从源码启动

准备 Python 3.14 和 Node.js 24。在项目根目录运行以下命令，首次下载依赖的时间取决于网络。

```sh
python backend/setup_backend.py --no-native
npm --prefix frontend ci
python scripts/dev.py
```

打开 <http://127.0.0.1:5173>。以后只需运行最后一行，Bash 用户也可以用 `bash start.sh`。

[贡献指南](CONTRIBUTING.md) · [MIT 许可](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [示例数据来源](frontend/public/samples/README.md)
