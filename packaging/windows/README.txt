Visual Deep Learning Studio 0.1.0 · Windows x64

1. 先完整解压到较短且可写的本地路径，例如 D:\Studio。请勿从压缩包内部启动。
2. 双击 Start.cmd。浏览器会打开本机工作台。若浏览器未打开，复制终端显示的本地地址。
3. For English, click the gear (设置) in the top right. Choose English under Language, then click Done.
4. 在底部点击“加载示例数据 iris.csv”，再点击右上角“运行”。勾选“训练并可视化”可查看训练曲线。
5. 在启动窗口按 Ctrl+C 停止。如果 Windows 询问是否终止批处理，按 Y 再回车。关闭浏览器标签页不会停止服务。

本包可离线使用，首次运行无需安装其他开发工具。
工作台只监听本机。模型、上传数据与导出文件默认位于 %LOCALAPPDATA%\VisualDeepLearningStudio\data。
升级时请解压到新文件夹。分享时仅发送原始发行 ZIP，勿发送个人数据目录。

如有 NVIDIA 显卡，可先关闭工作台，再双击 Enable-CUDA.cmd。
此步骤需要联网访问 download.pytorch.org、兼容的驱动和数 GB 可用空间。
验证成功后重新启动，自动选卡才会使用 CUDA。安装不修改驱动或全局 Python。
恢复 CPU 版请先关闭服务，再将 runtime\cuda 目录改名为 cuda.off。

遇到 DLL 加载错误时，请核对 Windows x64 环境及 Microsoft Visual C++ x64 运行库。
https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist
如端口 8000 已被占用，程序会选用其他本机端口。请以启动窗口中的地址为准。
本软件未使用商业代码签名证书，请在运行前对照 SHA256SUMS.txt 核验原始 ZIP。

许可和来源见 LICENSE、THIRD_PARTY_NOTICES.md 及 licenses 目录。
