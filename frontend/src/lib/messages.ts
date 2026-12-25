import type { Text } from './i18n'

import { english as labels } from './english'

// 保留后端诊断中的形状、端口和参数值，切换语言时无需重新发起推理。
const messages: [RegExp, string][] = [
  [/^已添加 (.+)$/, 'Added $1'],
  [/^已导入 (.+)，形状 (.+)。$/, 'Loaded $1 · $2'],
  [/^模型“(.+)”已保存到服务端。$/, 'Saved “$1”.'],
  [/^模型“(.+)”已封装.*$/, 'Added “$1” to Reusable models.'],
  [/^已打开模型“(.+)”。$/, 'Opened “$1”.'],
  [/^代码已生成：(.+)$/, 'Code saved to $1'],
  [/^(?:请求|示例数据下载|训练请求|上传)失败（HTTP (\d+)）.*$/, 'Request failed (HTTP $1).'],
  [/^PyTorch CPU · 最多 (\d+) 线程$/, 'PyTorch CPU · up to $1 threads'],
  [/^当前 PyTorch 不支持 CUDA，可运行 (.+) 配置。$/, 'CPU build. For CUDA, run $1.'],
  [/^当前只检测到 (\d+) 张可见显卡。$/, 'Visible GPUs: $1.'],
  [/^CUDA 初始化失败（(.+)）.*$/, 'CUDA initialization failed ($1). Check the NVIDIA driver.'],
  [/^PyTorch 无法运行（(.+)）.*$/, 'PyTorch failed ($1). Check the installation.'],
  [/^(.+) GiB 显存 · CUDA (.+)$/, '$1 GiB VRAM · CUDA $2'],
  [/^(.+) 运算自检失败（(.+)）$/, '$1 failed the device check ($2).'],
  [/^(\d+) 分类$/, '$1-class classification'],
  [/^类别 (\d+)$/, 'Class $1'],
  [/^下一 Token 预测（(\d+) 词表）$/, 'Next token · vocabulary $1'],
  [/^参数 (.+) 必须是整数。$/, '$1 must be an integer.'],
  [/^参数 (.+) 必须是数字。$/, '$1 must be numeric.'],
  [/^参数 (.+) 必须在 (.+) 到 (.+) 之间。$/, '$1 must be between $2 and $3.'],
  [/^输入最多支持 (\d+) 个维度。$/, 'Enter at most $1 dimensions.'],
  [/^输入形状里的 “(.+)” 不是整数。$/, '“$1” is not an integer.'],
  [/^每个维度必须在 1 到 (.+) 之间。$/, 'Each dimension must be between 1 and $1.'],
  [/^计算图必须且只能有一个 (\w+) 节点，当前有 (\d+) 个。$/, 'The graph needs exactly one $1 node. Found $2.'],
  [/^节点 ID “(.+)” 重复.*$/, 'Duplicate node ID “$1”. Remove and re-add the node.'],
  [/^未知节点类型 “(.+)”。$/, 'Unknown node type “$1”.'],
  [/^连线 ID “(.+)” 重复。$/, 'Duplicate edge ID “$1”.'],
  [/^连线 (.+) 的[起终]点节点不存在。$/, 'Edge $1 refers to a missing node.'],
  [/^(.+) 没有可用的输[入出]端口 “(.+)”。$/, '$1 has no port named “$2”.'],
  [/^(.+) 的输入端口 “(.+)” 还没有连接。$/, 'Connect port “$2” on $1.'],
  [/^(.+) 的输入端口 “(.+)” 只能连接一条线。$/, 'Only one edge can connect to port “$2” on $1.'],
  [/^(.+) 没有输出连线.*$/, '$1 has no outgoing edges and cannot affect the result.'],
  [/^(.+) 不在通往 Output 的路径上.*$/, '$1 is outside the path to Output. It will be skipped.'],
  [/^(.+) 没有收到有效输入.*$/, '$1 has no valid input. Check the upstream nodes and ports.'],
  [/^(.+) 缺少输入。$/, '$1 requires an input.'],
  [/^Linear 的 in_features=(\d+)，但上游最后一维是 (\d+)。.*$/, 'Linear expects $1 features but receives $2. Set in_features to $2 or change the previous layer.'],
  [/^Conv2D 的 in_channels=(\d+)，但输入通道数是 (\d+)。.*$/, 'Conv2D expects $1 channels but receives $2. Check in_channels and the input shape.'],
  [/^(.+) 需要(?:至少)? (\d)D 输入(?: (.+?))?，当前输入是 (.+?)。.*$/, '$1 expects $2D input $3. Received $4.'],
  [/^卷积核 (.+) 大于带填充后的输入空间尺寸 (.+)（padding=(.+)）。.*$/, 'Kernel $1 exceeds the padded input ($2, padding=$3). Reduce the kernel or increase padding.'],
  [/^卷积输出过大（(.+)）.*$/, 'Convolution output $1 exceeds the size limit.'],
  [/^SwiGLU 的 in_features=(.+)，但输入形状是 (.+)，.*$/, 'SwiGLU expects the last dimension to equal $1. Received $2.'],
  [/^Transformer 的 embed_dim=(\d+) 必须能被 num_heads=(\d+) 整除。$/, 'embed_dim=$1 must be divisible by num_heads=$2.'],
  [/^Decoder 的 (.+) 输入必须是 (.+)，当前是 (.+)。$/, 'Decoder expects $1 of shape $2. Received $3.'],
  [/^(.+) 需要 3D 输入 (.+)，当前是 (.+)。$/, '$1 expects 3D input $2. Received $3.'],
  [/^位置编码需要 (.+) 输入，当前是 (.+)。$/, 'Positional encoding expects $1. Received $2.'],
  [/^序列长度 (.+) 超过位置编码最大长度 max_seq_len=(.+)。$/, 'Sequence length $1 exceeds max_seq_len=$2.'],
  [/^LayerNorm 的 normalized_shape=(.+)，但输入最后一维是 (.+)。$/, 'LayerNorm expects $1 in the last dimension. Received $2.'],
  [/^Add 的两个输入形状必须完全相同，当前是 (.+) 和 (.+)。请.*$/, 'Add requires matching shapes. Received $1 and $2.'],
  [/^模型参数总量约 (.+)，超过安全上限 (.+)。请.*$/, 'About $1 parameters exceed the limit of $2. Use smaller or fewer layers.'],
  [/^数据标签共有 (.+) 种，但模型输出有 (.+) 类。.*$/, 'Found $1 classes but the model outputs $2. Check the labels and output shape.'],
  [/^上传数据形状 (.+) 与模型输入 (.+) 不(?:兼容|匹配)。$/, 'Data shape $1 does not match model input $2.'],
  [/^分类任务不支持 (.+) 作为损失函数。$/, 'Classification does not support $1.'],
  [/^数据每个样本有 (.+) 个特征，但 Input 节点期望形状 (.+)（共 (.+) 个值）。.*$/, 'Each sample has $1 features. Input expects $2 ($3 values). Change Input or load different data.'],
  [/^CSV 第 (.+) 行第 (.+) 列不是有效数字。.*$/, 'Invalid number in CSV row $1, column $2. Check the label column.'],
  [/^CSV 最多支持 (.+) 行样本。$/, 'The CSV limit is $1 rows.'],
  [/^CSV 列数必须在 1 到 (.+) 之间。$/, 'The CSV needs 1 to $1 columns.'],
  [/^(?:输入|数据|图片)元素数量过大，最多 (.+) 个。$/, 'Too many elements. The limit is $1.'],
  [/^无法读取 .npy：(.+)$/, 'Could not read .npy. $1'],
  [/^\.npy 形状 (.+) 与期望输入 (.+) 不匹配。.*$/, 'Array shape $1 does not match input $2.'],
  [/^文件过大，最大支持 (.+) MB。$/, 'File exceeds the $1 MB limit.'],
  [/^不支持的文件类型 (.+)。支持：(.+)$/, 'Unsupported file type $1. Supported types: $2'],
  [/^读取上传数据失败：(.+)$/, 'Could not read uploaded data. $1'],
  [/^PyTorch 执行超过 (\d+) 秒.*$/, 'PyTorch timed out after $1 seconds. Reduce model or input size.'],
  [/^PyTorch 工作进程没有返回结果。(.*)$/, 'No result from PyTorch. $1'],
  [/^训练进程意外退出（code=(.+)）。$/, 'Training exited unexpectedly (code $1).'],
  [/^训练进程异常结束：(.+)$/, 'Training stopped unexpectedly. $1'],
  [/^模型文件无效：(.+)$/, 'Invalid model file. $1'],
]

export const toEnglish: Text = (source, en) => {
  if (en !== undefined) return en
  if (!/[\u3400-\u9fff]/.test(source)) return source
  if (Object.hasOwn(labels, source)) return labels[source]
  if (source.startsWith('已自动使用 CPU。')) return 'Using CPU. ' + toEnglish(source.slice('已自动使用 CPU。'.length))
  if (source.startsWith('无法封装无效模型：')) return toEnglish(source.slice('无法封装无效模型：'.length))
  const failure = source.match(/^(?:训练可视化|训练工作进程|PyTorch 执行)失败：(\w+): (.+)$/)
  if (failure) return failure[1] + ': ' + toEnglish(failure[2])
  const unavailable = source.match(/^CUDA 设备 (.+) 不可用。(.*)$/)
  if (unavailable) return unavailable[1] + ' unavailable. ' + toEnglish(unavailable[2])
  const text = source.replace(/^([\u3400-\u9fff\w ]+) \(/, (_, label: string) => (labels[label] ?? label) + ' (')
  for (const [pattern, replacement] of messages) {
    if (pattern.test(text)) return text.replace(pattern, replacement)
  }
  return source
}
