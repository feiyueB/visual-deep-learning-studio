import type { ModuleDefinition, ModuleType } from '../types'

export const MODULE_DEFINITIONS: ModuleDefinition[] = [
  {
    type: 'input',
    label: 'Input',
    displayName: '输入',
    category: '基础',
    color: '#22c55e',
    icon: 'IN',
    description: '模型输入张量；形状不包含 batch，运行时 batch=1。',
    params: [
      {
        name: 'shape',
        label: '单样本形状',
        type: 'string',
        default: '784',
        placeholder: '例如 784 或 3,32,32',
        help: '用逗号分隔，不要写 batch 维度。',
      },
    ],
  },
  {
    type: 'linear',
    label: 'Linear',
    displayName: '全连接层',
    category: '基础',
    color: '#6366f1',
    icon: 'L',
    description: '对最后一维做线性变换。',
    params: [
      { name: 'in_features', label: '输入特征数', type: 'number', default: 784, min: 1, max: 1000000 },
      { name: 'out_features', label: '输出特征数', type: 'number', default: 128, min: 1, max: 1000000 },
    ],
  },
  {
    type: 'conv2d',
    label: 'Conv2D',
    displayName: '二维卷积',
    category: '视觉',
    color: '#ec4899',
    icon: 'C',
    description: '输入必须是 [batch, channels, height, width]。',
    params: [
      { name: 'in_channels', label: '输入通道', type: 'number', default: 1, min: 1, max: 4096 },
      { name: 'out_channels', label: '输出通道', type: 'number', default: 8, min: 1, max: 4096 },
      { name: 'kernel_size', label: '卷积核', type: 'number', default: 3, min: 1, max: 511 },
      { name: 'stride', label: '步长', type: 'number', default: 1, min: 1, max: 64 },
      { name: 'padding', label: '填充', type: 'number', default: 1, min: 0, max: 255 },
    ],
  },
  {
    type: 'relu',
    label: 'ReLU',
    displayName: '激活函数',
    category: '激活',
    color: '#f59e0b',
    icon: 'σ',
    description: '逐元素 ReLU 激活，不改变形状。',
    params: [],
  },
  {
    type: 'gelu',
    label: 'GELU',
    displayName: '高斯激活',
    category: '激活',
    color: '#fbbf24',
    icon: 'G',
    description: 'Transformer 常用的 GELU 激活。',
    params: [],
  },
  {
    type: 'silu',
    label: 'SiLU',
    displayName: 'Swish 激活',
    category: '激活',
    color: '#f59e0b',
    icon: 'S',
    description: 'SiLU / Swish 激活，保持形状。',
    params: [],
  },
  {
    type: 'tanh',
    label: 'Tanh',
    displayName: '双曲正切',
    category: '激活',
    color: '#eab308',
    icon: 'T',
    description: 'Tanh 激活，保持形状。',
    params: [],
  },
  {
    type: 'sigmoid',
    label: 'Sigmoid',
    displayName: 'Sigmoid 激活',
    category: '激活',
    color: '#eab308',
    icon: 'SG',
    description: 'Sigmoid 激活，保持形状。',
    params: [],
  },
  {
    type: 'swiglu',
    label: 'SwiGLU',
    displayName: '门控前馈块',
    category: '激活',
    color: '#f59e0b',
    icon: 'SW',
    description: '真实参数化 SwiGLU：down(SiLU(gate(x)) * up(x))。',
    params: [
      { name: 'in_features', label: '输入特征数', type: 'number', default: 16, min: 1, max: 1000000 },
      { name: 'hidden_features', label: '隐藏特征数', type: 'number', default: 32, min: 1, max: 1000000 },
      { name: 'out_features', label: '输出特征数', type: 'number', default: 16, min: 1, max: 1000000 },
    ],
  },
  {
    type: 'attention',
    label: 'Attention',
    displayName: '多头自注意力',
    category: 'Transformer',
    color: '#06b6d4',
    icon: 'AT',
    description: '多头自注意力；输入 [batch, seq, embed_dim]。',
    params: [
      { name: 'embed_dim', label: 'Embedding 维度', type: 'number', default: 8, min: 1, max: 4096 },
      { name: 'num_heads', label: '注意力头数', type: 'number', default: 2, min: 1, max: 128 },
      { name: 'dropout', label: 'Dropout', type: 'number', default: 0, min: 0, max: 0.9 },
      {
        name: 'causal',
        label: '因果掩码',
        type: 'select',
        default: 'false',
        options: [
          { label: '否（双向）', value: 'false' },
          { label: '是（GPT 因果）', value: 'true' },
        ],
      },
    ],
  },
  {
    type: 'encoder',
    label: 'Encoder',
    displayName: 'Transformer Encoder',
    category: 'Transformer',
    color: '#0891b2',
    icon: 'EN',
    description: '一个 Transformer Encoder Layer。',
    params: [
      { name: 'embed_dim', label: 'Embedding 维度', type: 'number', default: 8, min: 1, max: 4096 },
      { name: 'num_heads', label: '注意力头数', type: 'number', default: 2, min: 1, max: 128 },
      { name: 'ff_dim', label: '前馈维度', type: 'number', default: 16, min: 1, max: 1000000 },
      { name: 'dropout', label: 'Dropout', type: 'number', default: 0, min: 0, max: 0.9 },
    ],
  },
  {
    type: 'decoder',
    label: 'Decoder',
    displayName: 'Transformer Decoder',
    category: 'Transformer',
    color: '#0e7490',
    icon: 'DE',
    description: '需要 tgt 和 memory 两个输入。',
    params: [
      { name: 'embed_dim', label: 'Embedding 维度', type: 'number', default: 8, min: 1, max: 4096 },
      { name: 'num_heads', label: '注意力头数', type: 'number', default: 2, min: 1, max: 128 },
      { name: 'ff_dim', label: '前馈维度', type: 'number', default: 16, min: 1, max: 1000000 },
      { name: 'dropout', label: 'Dropout', type: 'number', default: 0, min: 0, max: 0.9 },
    ],
  },
  {
    type: 'positional_encoding',
    label: 'PosEncoding',
    displayName: '位置编码',
    category: 'Transformer',
    color: '#0d9488',
    icon: 'PE',
    description: '可学习位置编码，加入 [batch, seq, embed_dim]。',
    params: [
      { name: 'max_seq_len', label: '最大序列长度', type: 'number', default: 32, min: 1, max: 100000 },
      { name: 'embed_dim', label: 'Embedding 维度', type: 'number', default: 16, min: 1, max: 1000000 },
    ],
  },
  {
    type: 'layer_norm',
    label: 'LayerNorm',
    displayName: '层归一化',
    category: 'Transformer',
    color: '#14b8a6',
    icon: 'LN',
    description: '对最后一维做 LayerNorm。',
    params: [
      { name: 'normalized_shape', label: '归一化维度', type: 'number', default: 16, min: 1, max: 1000000 },
    ],
  },
  {
    type: 'flatten',
    label: 'Flatten',
    displayName: '展平',
    category: '基础',
    color: '#14b8a6',
    icon: 'F',
    description: '保留 batch 维，展平其余维度。',
    params: [],
  },
  {
    type: 'add',
    label: 'Add',
    displayName: '相加',
    category: '组合',
    color: '#8b5cf6',
    icon: '+',
    description: '两个输入逐元素相加，形状必须相同。',
    params: [],
  },
  {
    type: 'output',
    label: 'Output',
    displayName: '输出',
    category: '基础',
    color: '#ef4444',
    icon: 'OUT',
    description: '模型唯一输出，运行后显示形状和数值摘要。',
    params: [],
  },
  {
    type: 'loss',
    label: 'Loss',
    displayName: '损失函数',
    category: '训练配置',
    color: '#fb7185',
    icon: 'LS',
    description: '训练配置节点，不参与前向图连线。',
    params: [
      {
        name: 'loss_type',
        label: '损失函数',
        type: 'select',
        default: 'auto',
        options: [
          { label: '自动选择', value: 'auto' },
          { label: 'CrossEntropy (分类)', value: 'cross_entropy' },
          { label: 'MSE (回归)', value: 'mse' },
          { label: 'L1 (回归)', value: 'l1' },
          { label: 'Huber (回归)', value: 'huber' },
          { label: 'Next Token (语言模型)', value: 'next_token' },
        ],
      },
      { name: 'huber_delta', label: 'Huber delta', type: 'number', default: 1, min: 0.0001, max: 1000 },
    ],
  },
  {
    type: 'optimizer',
    label: 'Optimizer',
    displayName: '优化器',
    category: '训练配置',
    color: '#a78bfa',
    icon: 'OP',
    description: '训练配置节点，选择优化器与学习率。',
    params: [
      {
        name: 'optimizer_type',
        label: '优化器',
        type: 'select',
        default: 'adam',
        options: [
          { label: 'Adam', value: 'adam' },
          { label: 'AdamW', value: 'adamw' },
          { label: 'SGD', value: 'sgd' },
          { label: 'RMSprop', value: 'rmsprop' },
        ],
      },
      { name: 'learning_rate', label: '学习率', type: 'number', default: 0.05, min: 0.000001, max: 1 },
      { name: 'momentum', label: 'SGD Momentum', type: 'number', default: 0.9, min: 0, max: 0.999 },
      { name: 'weight_decay', label: 'Weight Decay', type: 'number', default: 0, min: 0, max: 1 },
    ],
  },
]

export const MODULE_BY_TYPE = Object.fromEntries(
  MODULE_DEFINITIONS.map((definition) => [definition.type, definition]),
) as Record<ModuleType, ModuleDefinition>

export const CATEGORIES = ['基础', '视觉', '激活', 'Transformer', '训练配置', '组合']

export function defaultParams(type: ModuleType): Record<string, string | number> {
  return Object.fromEntries(
    MODULE_BY_TYPE[type].params.map((param) => [param.name, param.default]),
  )
}

export function formatShape(shape: number[] | null | undefined): string {
  if (!shape) return '—'
  return `[${shape.join(', ')}]`
}

export function paramSummary(
  type: ModuleType,
  params: Record<string, string | number>,
): string {
  if (type === 'input') return `shape ${params.shape ?? '—'}`
  if (type === 'linear') return `${params.in_features ?? '?'} → ${params.out_features ?? '?'}`
  if (type === 'conv2d') {
    return `${params.in_channels ?? '?'}→${params.out_channels ?? '?'} · k${params.kernel_size ?? '?'} s${params.stride ?? '?'} p${params.padding ?? '?'}`
  }
  if (['relu', 'gelu', 'silu', 'tanh', 'sigmoid'].includes(type)) return '逐元素激活'
  if (type === 'swiglu') return `${params.in_features ?? '?'}→${params.hidden_features ?? '?'}→${params.out_features ?? '?'}`
  if (type === 'attention') return `${params.num_heads ?? '?'} heads · ${params.embed_dim ?? '?'} dim`
  if (type === 'encoder') return `Transformer · ${params.num_heads ?? '?'} heads`
  if (type === 'decoder') return `tgt + memory · ${params.num_heads ?? '?'} heads`
  if (type === 'positional_encoding') return `max seq ${params.max_seq_len ?? '?'}`
  if (type === 'layer_norm') return `norm ${params.normalized_shape ?? '?'}`
  if (type === 'flatten') return 'batch 保留'
  if (type === 'add') return 'a + b'
  if (type === 'loss') return `${params.loss_type ?? 'auto'}`
  if (type === 'optimizer') return `${params.optimizer_type ?? 'adam'} · lr ${params.learning_rate ?? '?'}`
  return '最终结果'
}
