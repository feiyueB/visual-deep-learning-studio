import type { StudioEdge, StudioNode } from '../types'

export interface SampleDefinition {
  url: string
  filename: string
  description: string
  labelColumn: 'auto' | 'none' | 'last'
  sampleLabel?: string
}

export interface GraphTemplate {
  id: string
  name: string
  description: string
  taskKind: 'classification' | 'regression' | 'demo'
  sample?: SampleDefinition
  nodes: StudioNode[]
  edges: StudioEdge[]
}

function node(
  id: string,
  moduleType: StudioNode['data']['moduleType'],
  label: string,
  params: Record<string, string | number>,
  x: number,
  y: number,
): StudioNode {
  return {
    id,
    type: 'module',
    position: { x, y },
    data: { moduleType, label, params },
  }
}

function edge(
  id: string,
  source: string,
  target: string,
  targetHandle = 'in',
): StudioEdge {
  return {
    id,
    source,
    target,
    sourceHandle: 'out',
    targetHandle,
    type: 'smoothstep',
  }
}

const irisNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '4' }, 40, 180),
  node('tpl-linear-1', 'linear', 'Linear', { in_features: 4, out_features: 16 }, 300, 180),
  node('tpl-relu', 'relu', 'ReLU', {}, 560, 180),
  node('tpl-linear-2', 'linear', 'Linear', { in_features: 16, out_features: 3 }, 820, 180),
  node('tpl-output', 'output', 'Output', {}, 1080, 180),
]

const regressionNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '10' }, 40, 180),
  node('tpl-linear-1', 'linear', 'Linear', { in_features: 10, out_features: 32 }, 300, 180),
  node('tpl-relu', 'relu', 'ReLU', {}, 560, 180),
  node('tpl-linear-2', 'linear', 'Linear', { in_features: 32, out_features: 1 }, 820, 180),
  node('tpl-output', 'output', 'Output', {}, 1080, 180),
]

const digitsNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '1,8,8' }, 20, 160),
  node('tpl-conv-1', 'conv2d', 'Conv2D', { in_channels: 1, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 }, 260, 160),
  node('tpl-relu-1', 'relu', 'ReLU', {}, 520, 160),
  node('tpl-conv-2', 'conv2d', 'Conv2D', { in_channels: 8, out_channels: 16, kernel_size: 3, stride: 2, padding: 1 }, 760, 160),
  node('tpl-relu-2', 'relu', 'ReLU', {}, 1020, 160),
  node('tpl-flat', 'flatten', 'Flatten', {}, 1260, 160),
  node('tpl-linear', 'linear', 'Linear', { in_features: 256, out_features: 10 }, 1490, 160),
  node('tpl-output', 'output', 'Output', {}, 1730, 160),
]

const addNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '64' }, 40, 190),
  node('tpl-linear', 'linear', 'Linear', { in_features: 64, out_features: 64 }, 300, 100),
  node('tpl-relu', 'relu', 'ReLU', {}, 560, 100),
  node('tpl-add', 'add', 'Add', {}, 820, 190),
  node('tpl-output', 'output', 'Output', {}, 1080, 190),
]


const swigluNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '4' }, 40, 180),
  node('tpl-linear-1', 'linear', 'Linear', { in_features: 4, out_features: 16 }, 300, 180),
  node('tpl-gelu', 'gelu', 'GELU', {}, 560, 180),
  node('tpl-swiglu', 'swiglu', 'SwiGLU', { in_features: 16, hidden_features: 32, out_features: 16 }, 820, 180),
  node('tpl-linear-2', 'linear', 'Linear', { in_features: 16, out_features: 3 }, 1080, 180),
  node('tpl-output', 'output', 'Output', {}, 1340, 180),
  node('tpl-loss', 'loss', 'Loss', { loss_type: 'cross_entropy', huber_delta: 1 }, 300, 380),
  node('tpl-opt', 'optimizer', 'Optimizer', { optimizer_type: 'adamw', learning_rate: 0.05, momentum: 0.9, weight_decay: 0.01 }, 600, 380),
]

const encoderNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '8,4' }, 40, 170),
  node('tpl-proj', 'linear', 'Linear', { in_features: 4, out_features: 8 }, 280, 170),
  node('tpl-gelu', 'gelu', 'GELU', {}, 520, 170),
  node('tpl-encoder', 'encoder', 'Encoder', { embed_dim: 8, num_heads: 2, ff_dim: 16, dropout: 0 }, 760, 170),
  node('tpl-attention', 'attention', 'Attention', { embed_dim: 8, num_heads: 2, dropout: 0 }, 1000, 170),
  node('tpl-flat', 'flatten', 'Flatten', {}, 1240, 170),
  node('tpl-head', 'linear', 'Linear', { in_features: 64, out_features: 2 }, 1470, 170),
  node('tpl-output', 'output', 'Output', {}, 1720, 170),
  node('tpl-loss', 'loss', 'Loss', { loss_type: 'cross_entropy', huber_delta: 1 }, 280, 380),
  node('tpl-opt', 'optimizer', 'Optimizer', { optimizer_type: 'adamw', learning_rate: 0.03, momentum: 0.9, weight_decay: 0.01 }, 600, 380),
]

const decoderNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '8,4' }, 40, 170),
  node('tpl-tgt', 'linear', 'Linear', { in_features: 4, out_features: 8 }, 280, 100),
  node('tpl-memory', 'linear', 'Linear', { in_features: 4, out_features: 8 }, 280, 260),
  node('tpl-gelu', 'gelu', 'GELU', {}, 530, 260),
  node('tpl-decoder', 'decoder', 'Decoder', { embed_dim: 8, num_heads: 2, ff_dim: 16, dropout: 0 }, 760, 170),
  node('tpl-flat', 'flatten', 'Flatten', {}, 1000, 170),
  node('tpl-head', 'linear', 'Linear', { in_features: 64, out_features: 2 }, 1240, 170),
  node('tpl-output', 'output', 'Output', {}, 1480, 170),
  node('tpl-loss', 'loss', 'Loss', { loss_type: 'cross_entropy', huber_delta: 1 }, 280, 410),
  node('tpl-opt', 'optimizer', 'Optimizer', { optimizer_type: 'adam', learning_rate: 0.03, momentum: 0.9, weight_decay: 0.0 }, 600, 410),
]


const attentionPackageNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '8,4' }, 40, 180),
  node('tpl-proj', 'linear', 'Linear', { in_features: 4, out_features: 8 }, 300, 180),
  node('tpl-gelu', 'gelu', 'GELU', {}, 540, 180),
  node('tpl-attention', 'attention', 'Attention', { embed_dim: 8, num_heads: 2, dropout: 0, causal: 'false' }, 780, 180),
  node('tpl-flat', 'flatten', 'Flatten', {}, 1020, 180),
  node('tpl-head', 'linear', 'Linear', { in_features: 64, out_features: 2 }, 1260, 180),
  node('tpl-output', 'output', 'Output', {}, 1500, 180),
  node('tpl-loss', 'loss', 'Loss', { loss_type: 'cross_entropy', huber_delta: 1 }, 300, 390),
  node('tpl-opt', 'optimizer', 'Optimizer', { optimizer_type: 'adam', learning_rate: 0.03, momentum: 0.9, weight_decay: 0 }, 600, 390),
]

const nanoGptNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '8,16' }, 20, 200),
  node('tpl-token', 'linear', 'Token Proj', { in_features: 16, out_features: 16 }, 250, 100),
  node('tpl-pos', 'positional_encoding', 'PosEncoding', { max_seq_len: 16, embed_dim: 16 }, 250, 320),
  node('tpl-add0', 'add', 'Add', {}, 500, 200),
  node('tpl-ln1', 'layer_norm', 'LayerNorm', { normalized_shape: 16 }, 740, 200),
  node('tpl-attn1', 'attention', 'Causal Attention', { embed_dim: 16, num_heads: 4, dropout: 0, causal: 'true' }, 980, 200),
  node('tpl-add1', 'add', 'Residual Add', {}, 1220, 200),
  node('tpl-ln2', 'layer_norm', 'LayerNorm', { normalized_shape: 16 }, 1460, 200),
  node('tpl-swi1', 'swiglu', 'SwiGLU', { in_features: 16, hidden_features: 32, out_features: 16 }, 1700, 200),
  node('tpl-add2', 'add', 'Residual Add', {}, 1940, 200),
  node('tpl-ln3', 'layer_norm', 'LayerNorm', { normalized_shape: 16 }, 2180, 200),
  node('tpl-attn2', 'attention', 'Causal Attention', { embed_dim: 16, num_heads: 4, dropout: 0, causal: 'true' }, 2420, 200),
  node('tpl-add3', 'add', 'Residual Add', {}, 2660, 200),
  node('tpl-ln4', 'layer_norm', 'LayerNorm', { normalized_shape: 16 }, 2900, 200),
  node('tpl-swi2', 'swiglu', 'SwiGLU', { in_features: 16, hidden_features: 32, out_features: 16 }, 3140, 200),
  node('tpl-add4', 'add', 'Residual Add', {}, 3380, 200),
  node('tpl-head', 'linear', 'LM Head', { in_features: 16, out_features: 16 }, 3620, 200),
  node('tpl-output', 'output', 'Output', {}, 3860, 200),
  node('tpl-loss', 'loss', 'Loss', { loss_type: 'next_token', huber_delta: 1 }, 20, 470),
  node('tpl-opt', 'optimizer', 'Optimizer', { optimizer_type: 'adamw', learning_rate: 0.01, momentum: 0.9, weight_decay: 0.01 }, 300, 470),
]

export const GRAPH_TEMPLATES: GraphTemplate[] = [
  {
    id: 'iris',
    name: 'Iris 三分类（真实数据）',
    description: '真实 Iris 数据：4 个特征 → Linear(4,16) → ReLU → Linear(16,3) → Output',
    taskKind: 'classification',
    sample: {
      url: '/samples/iris.csv',
      filename: 'iris.csv',
      description: 'Iris 真实数据集，150 条样本、4 个特征、3 个品种标签。',
      labelColumn: 'auto',
    },
    nodes: irisNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-linear-1'),
      edge('tpl-e2', 'tpl-linear-1', 'tpl-relu'),
      edge('tpl-e3', 'tpl-relu', 'tpl-linear-2'),
      edge('tpl-e4', 'tpl-linear-2', 'tpl-output'),
    ],
  },
  {
    id: 'regression',
    name: '合成回归（教学数据）',
    description: '合成回归数据：10 个特征 → Linear(10,32) → ReLU → Linear(32,1) → Output',
    taskKind: 'regression',
    sample: {
      url: '/samples/regression.csv',
      filename: 'regression.csv',
      description: '合成回归数据集，442 条样本、10 个特征、连续目标值。',
      labelColumn: 'auto',
    },
    nodes: regressionNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-linear-1'),
      edge('tpl-e2', 'tpl-linear-1', 'tpl-relu'),
      edge('tpl-e3', 'tpl-relu', 'tpl-linear-2'),
      edge('tpl-e4', 'tpl-linear-2', 'tpl-output'),
    ],
  },
  {
    id: 'digits',
    name: '手写数字分类（真实图片）',
    description: '真实 8×8 手写数字图片：Conv2D → ReLU → Conv2D → Flatten → Linear(256,10)',
    taskKind: 'classification',
    sample: {
      url: '/samples/digit_7.png',
      filename: 'digit_7.png',
      description: '真实 UCI / scikit-learn digits 手写数字图片，标签为 7。',
      labelColumn: 'none',
      sampleLabel: '7',
    },
    nodes: digitsNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-conv-1'),
      edge('tpl-e2', 'tpl-conv-1', 'tpl-relu-1'),
      edge('tpl-e3', 'tpl-relu-1', 'tpl-conv-2'),
      edge('tpl-e4', 'tpl-conv-2', 'tpl-relu-2'),
      edge('tpl-e5', 'tpl-relu-2', 'tpl-flat'),
      edge('tpl-e6', 'tpl-flat', 'tpl-linear'),
      edge('tpl-e7', 'tpl-linear', 'tpl-output'),
    ],
  },
  {
    id: 'swiglu',
    name: 'GELU + SwiGLU 分类',
    description: '真实 Iris 数据，GELU + 参数化 SwiGLU + CrossEntropy + AdamW。',
    taskKind: 'classification',
    sample: {
      url: '/samples/iris.csv',
      filename: 'iris.csv',
      description: 'Iris 真实分类数据；包含 Loss 和 Optimizer 配置节点，可直接跑可视化训练。',
      labelColumn: 'auto',
    },
    nodes: swigluNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-linear-1'),
      edge('tpl-e2', 'tpl-linear-1', 'tpl-gelu'),
      edge('tpl-e3', 'tpl-gelu', 'tpl-swiglu'),
      edge('tpl-e4', 'tpl-swiglu', 'tpl-linear-2'),
      edge('tpl-e5', 'tpl-linear-2', 'tpl-output'),
    ],
  },
  {
    id: 'attention-package',
    name: 'Attention 封装示例',
    description: 'Attention 小模型：可点击“封装模型”保存到“我的封装”，再一键在新标签页打开。',
    taskKind: 'classification',
    sample: {
      url: '/samples/sequence_signals.csv',
      filename: 'sequence_signals.csv',
      description: 'Attention 封装示例使用 8×4 序列分类数据。',
      labelColumn: 'auto',
    },
    nodes: attentionPackageNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-proj'),
      edge('tpl-e2', 'tpl-proj', 'tpl-gelu'),
      edge('tpl-e3', 'tpl-gelu', 'tpl-attention'),
      edge('tpl-e4', 'tpl-attention', 'tpl-flat'),
      edge('tpl-e5', 'tpl-flat', 'tpl-head'),
      edge('tpl-e6', 'tpl-head', 'tpl-output'),
    ],
  },
  {
    id: 'nanogpt',
    name: 'Nano-GPT 字符语言模型',
    description: 'one-hot Token → 位置编码 → 2 个因果 Attention + LayerNorm + SwiGLU 残差块 → LM Head。',
    taskKind: 'classification',
    sample: {
      url: '/samples/nanogpt_tokens.csv',
      filename: 'nanogpt_tokens.csv',
      description: '32 条 8-token、16 词表 one-hot 序列；使用 next-token Loss 和 AdamW。',
      labelColumn: 'auto',
    },
    nodes: nanoGptNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-token'),
      edge('tpl-e2', 'tpl-token', 'tpl-pos'),
      edge('tpl-e3', 'tpl-token', 'tpl-add0', 'a'),
      edge('tpl-e4', 'tpl-pos', 'tpl-add0', 'b'),
      edge('tpl-e5', 'tpl-add0', 'tpl-ln1'),
      edge('tpl-e6', 'tpl-ln1', 'tpl-attn1'),
      edge('tpl-e7', 'tpl-add0', 'tpl-add1', 'a'),
      edge('tpl-e8', 'tpl-attn1', 'tpl-add1', 'b'),
      edge('tpl-e9', 'tpl-add1', 'tpl-ln2'),
      edge('tpl-e10', 'tpl-ln2', 'tpl-swi1'),
      edge('tpl-e11', 'tpl-add1', 'tpl-add2', 'a'),
      edge('tpl-e12', 'tpl-swi1', 'tpl-add2', 'b'),
      edge('tpl-e13', 'tpl-add2', 'tpl-ln3'),
      edge('tpl-e14', 'tpl-ln3', 'tpl-attn2'),
      edge('tpl-e15', 'tpl-add2', 'tpl-add3', 'a'),
      edge('tpl-e16', 'tpl-attn2', 'tpl-add3', 'b'),
      edge('tpl-e17', 'tpl-add3', 'tpl-ln4'),
      edge('tpl-e18', 'tpl-ln4', 'tpl-swi2'),
      edge('tpl-e19', 'tpl-add3', 'tpl-add4', 'a'),
      edge('tpl-e20', 'tpl-swi2', 'tpl-add4', 'b'),
      edge('tpl-e21', 'tpl-add4', 'tpl-head'),
      edge('tpl-e22', 'tpl-head', 'tpl-output'),
    ],
  },
  {
    id: 'sequence-encoder',
    name: 'Transformer Encoder 序列分类',
    description: '8×4 序列 → Linear → GELU → Encoder → Attention → 分类。',
    taskKind: 'classification',
    sample: {
      url: '/samples/sequence_signals.csv',
      filename: 'sequence_signals.csv',
      description: '120 条正弦/方波序列分类数据，32 个特征值 + pattern 标签。',
      labelColumn: 'auto',
    },
    nodes: encoderNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-proj'),
      edge('tpl-e2', 'tpl-proj', 'tpl-gelu'),
      edge('tpl-e3', 'tpl-gelu', 'tpl-encoder'),
      edge('tpl-e4', 'tpl-encoder', 'tpl-attention'),
      edge('tpl-e5', 'tpl-attention', 'tpl-flat'),
      edge('tpl-e6', 'tpl-flat', 'tpl-head'),
      edge('tpl-e7', 'tpl-head', 'tpl-output'),
    ],
  },
  {
    id: 'sequence-decoder',
    name: 'Transformer Decoder 序列分类',
    description: 'tgt/memory 双分支 → Decoder → 分类；演示多输入 Transformer 模块。',
    taskKind: 'classification',
    sample: {
      url: '/samples/sequence_signals.csv',
      filename: 'sequence_signals.csv',
      description: '同一序列数据分别投影成 tgt 和 memory，输入 Decoder。',
      labelColumn: 'auto',
    },
    nodes: decoderNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-tgt'),
      edge('tpl-e2', 'tpl-input', 'tpl-memory'),
      edge('tpl-e3', 'tpl-memory', 'tpl-gelu'),
      edge('tpl-e4', 'tpl-tgt', 'tpl-decoder', 'tgt'),
      edge('tpl-e5', 'tpl-gelu', 'tpl-decoder', 'memory'),
      edge('tpl-e6', 'tpl-decoder', 'tpl-flat'),
      edge('tpl-e7', 'tpl-flat', 'tpl-head'),
      edge('tpl-e8', 'tpl-head', 'tpl-output'),
    ],
  },
  {
    id: 'add',
    name: 'Add 分支示例',
    description: 'Input 分成两条路径，经 Add 汇合，演示多输入端口 a/b。',
    taskKind: 'demo',
    nodes: addNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-linear'),
      edge('tpl-e2', 'tpl-linear', 'tpl-relu'),
      edge('tpl-e3', 'tpl-input', 'tpl-add', 'a'),
      edge('tpl-e4', 'tpl-relu', 'tpl-add', 'b'),
      edge('tpl-e5', 'tpl-add', 'tpl-output'),
    ],
  },
]

export function cloneTemplate(template: GraphTemplate): {
  nodes: StudioNode[]
  edges: StudioEdge[]
} {
  return {
    nodes: structuredClone(template.nodes),
    edges: structuredClone(template.edges),
  }
}


export interface DataLibraryItem {
  id: string
  name: string
  category: '分类任务' | '回归任务' | '图像任务' | '序列任务' | '语言模型'
  description: string
  sample: SampleDefinition
}

export const DATA_LIBRARY: DataLibraryItem[] = [
  {
    id: 'iris-csv',
    name: 'Iris 鸢尾花',
    category: '分类任务',
    description: '150 条 · 4 特征 · 3 类别',
    sample: {
      url: '/samples/iris.csv',
      filename: 'iris.csv',
      description: '真实 Iris 分类数据，最后两列为花瓣宽度和 species 标签。',
      labelColumn: 'auto',
    },
  },
  {
    id: 'regression-csv',
    name: '合成回归',
    category: '回归任务',
    description: '442 条 · 10 特征 · 连续目标',
    sample: {
      url: '/samples/regression.csv',
      filename: 'regression.csv',
      description: '合成回归数据，最后一列为目标值。',
      labelColumn: 'auto',
    },
  },
  {
    id: 'sequence-signals',
    name: '序列信号分类',
    category: '序列任务',
    description: '120 条 · 8×4 序列 · 2 类别',
    sample: {
      url: '/samples/sequence_signals.csv',
      filename: 'sequence_signals.csv',
      description: '正弦波 / 方波序列分类数据，共 120 条带标签样本。',
      labelColumn: 'auto',
    },
  },
  {
    id: 'nanogpt-tokens',
    name: 'Nano-GPT token 序列',
    category: '语言模型',
    description: '32 条 · 8 tokens · 16 词表 one-hot',
    sample: {
      url: '/samples/nanogpt_tokens.csv',
      filename: 'nanogpt_tokens.csv',
      description: '字符级 one-hot token 序列，用于 Nano-GPT next-token 示例。',
      labelColumn: 'auto',
    },
  },
  {
    id: 'digit-image',
    name: '手写数字 7',
    category: '图像任务',
    description: '8×8 灰度图 · 标签 7',
    sample: {
      url: '/samples/digit_7.png',
      filename: 'digit_7.png',
      description: '真实手写数字图片，用于 Conv2D 图片输入预览。',
      labelColumn: 'none',
      sampleLabel: '7',
    },
  },
]
