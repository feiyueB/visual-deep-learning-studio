import type { StudioEdge, StudioNode } from '../types'

export interface GraphTemplate {
  id: string
  name: string
  description: string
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

const linearNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '784' }, 40, 180),
  node('tpl-linear-1', 'linear', 'Linear', { in_features: 784, out_features: 128 }, 300, 180),
  node('tpl-relu', 'relu', 'ReLU', {}, 560, 180),
  node('tpl-linear-2', 'linear', 'Linear', { in_features: 128, out_features: 10 }, 820, 180),
  node('tpl-output', 'output', 'Output', {}, 1080, 180),
]

const convNodes: StudioNode[] = [
  node('tpl-input', 'input', 'Input', { shape: '1,28,28' }, 20, 160),
  node('tpl-conv-1', 'conv2d', 'Conv2D', { in_channels: 1, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 }, 260, 160),
  node('tpl-relu-1', 'relu', 'ReLU', {}, 520, 160),
  node('tpl-conv-2', 'conv2d', 'Conv2D', { in_channels: 8, out_channels: 16, kernel_size: 3, stride: 2, padding: 1 }, 760, 160),
  node('tpl-relu-2', 'relu', 'ReLU', {}, 1020, 160),
  node('tpl-flat', 'flatten', 'Flatten', {}, 1260, 160),
  node('tpl-linear', 'linear', 'Linear', { in_features: 3136, out_features: 10 }, 1490, 160),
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
    id: 'linear',
    name: 'Linear 分类网络',
    description: 'Input → Linear(784,128) → ReLU → Linear(128,10) → Output',
    nodes: linearNodes,
    edges: [
      edge('tpl-e1', 'tpl-input', 'tpl-linear-1'),
      edge('tpl-e2', 'tpl-linear-1', 'tpl-relu'),
      edge('tpl-e3', 'tpl-relu', 'tpl-linear-2'),
      edge('tpl-e4', 'tpl-linear-2', 'tpl-output'),
    ],
  },
  {
    id: 'conv',
    name: 'Conv2D 图像网络',
    description: '两个 Conv2D + ReLU，再 Flatten 后接 Linear 输出 10 类。',
    nodes: convNodes,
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
