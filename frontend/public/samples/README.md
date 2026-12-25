# 示例数据与许可

| 文件 | 来源与处理 |
| --- | --- |
| `iris.csv` | R. A. Fisher (1936), [Iris](https://doi.org/10.24432/C56C76), UCI Machine Learning Repository。采用 [scikit-learn 版本](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)，整理为带列名与物种标签的 CSV。 |
| `digit_7.png` | E. Alpaydin 与 C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository。由 [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 的单个样本转换为 8 × 8 灰度 PNG。 |
| `regression.csv` | 442 行、10 列随机特征与一个连续目标值。运行 `python scripts/generate_regression.py` 可用固定种子重新生成。 |
| `sequence_signals.csv` | 120 条合成正弦波与方波，输入形状为 8 × 4。 |
| `nanogpt_tokens.csv` | 32 条教学用序列，每条含 8 个词元，采用大小为 16 的独热编码。 |

前两项按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用，转换后的文件保留相同许可。其余三项为项目提供的合成示例，随项目按 MIT 许可分发。普通推理使用随机初始化的权重，训练可视化展示训练集指标。
