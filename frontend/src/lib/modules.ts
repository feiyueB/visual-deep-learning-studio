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
    category: '基础',
    color: '#f59e0b',
    icon: 'σ',
    description: '逐元素激活，不改变形状。',
    params: [],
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
]

export const MODULE_BY_TYPE = Object.fromEntries(
  MODULE_DEFINITIONS.map((definition) => [definition.type, definition]),
) as Record<ModuleType, ModuleDefinition>

export const CATEGORIES = ['基础', '视觉', '组合']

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
  if (type === 'relu') return '逐元素'
  if (type === 'flatten') return 'batch 保留'
  if (type === 'add') return 'a + b'
  return '最终结果'
}
