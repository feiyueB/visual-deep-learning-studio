# 示例数据来源

这些文件用于 Visual Deep Learning Studio 的真实数据输入演示。

- `iris.csv`: Iris 鸢尾花数据集，150 条样本，4 个特征，3 个类别。来源：UCI Machine Learning Repository / scikit-learn 内置副本。
- `regression.csv` 为按固定随机种子生成的合成回归数据，442 条样本、10 个特征。
- `digit_7.png`: 来自 UCI / scikit-learn digits 手写数字数据集的真实 8×8 灰度图像，标签为 7。

示例仅用于验证数据上传、形状推断和真实 PyTorch 前向传播流程。当前版本不包含训练，因此模型权重仍随机初始化，预测数值不表示任务精度。

- `sequence_signals.csv`: 120 条正弦波/方波序列分类样本，每条为 8×4 序列（32 个数值特征）和二分类标签 `pattern`，用于 Transformer Encoder/Decoder 示例。

- `nanogpt_tokens.csv`: 32 条 8-token、16 词表的字符级 one-hot 序列，用于 Nano-GPT next-token 预测和训练可视化示例。
