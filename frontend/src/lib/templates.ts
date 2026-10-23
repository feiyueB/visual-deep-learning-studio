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
  category: '分类任务' | '回归任务' | '图像任务'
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
