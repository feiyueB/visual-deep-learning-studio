import type { Edge, Node } from '@xyflow/react'

export type ModuleType = 'input' | 'linear' | 'conv2d' | 'relu' | 'gelu' | 'silu' | 'tanh' | 'sigmoid' | 'swiglu' | 'attention' | 'encoder' | 'decoder' | 'positional_encoding' | 'layer_norm' | 'flatten' | 'add' | 'output' | 'loss' | 'optimizer'

export interface ParamSpec {
  name: string
  label: string
  type: 'number' | 'string' | 'select'
  default: string | number
  placeholder?: string
  help?: string
  min?: number
  max?: number
  options?: { label: string; value: string }[]
}

export interface ModuleDefinition {
  type: ModuleType
  label: string
  displayName: string
  category: string
  color: string
  icon: string
  description: string
  params: ParamSpec[]
}

export interface NodeInference {
  inputShapes: number[][]
  outputShape: number[] | null
  valid: boolean | null
  error: string | null
  status: 'unknown' | 'ok' | 'error'
  parameterCount: number
}

export interface StudioNodeData extends Record<string, unknown> {
  moduleType: ModuleType
  label: string
  params: Record<string, string | number>
  inference?: NodeInference
}

export type StudioNode = Node<StudioNodeData, 'module'>

export interface EdgeInference {
  valid: boolean
  error: string | null
}

export type StudioEdge = Edge<{ inference?: EdgeInference }>

export interface GraphError {
  message: string
  nodeId?: string
  edgeId?: string
}

export interface InferenceResponse {
  valid: boolean
  nodes: Record<string, NodeInference>
  edges: Record<string, EdgeInference>
  errors: GraphError[]
  warnings: GraphError[]
  topologicalOrder: string[]
  parameterCount: number
}


export type DataKind = 'tabular' | 'array' | 'image'

export interface DatasetInfo {
  dataId: string
  filename: string
  sourceType: 'csv' | 'npy' | 'image'
  kind: DataKind
  sampleShape: number[]
  dataShape: number[]
  batchSize: number
  dtype: string
  columns: string[]
  labelName: string | null
  labelsPreview: (string | number)[]
  labelCount: number
  previewRows: number[][]
  stats: { min: number; max: number; mean: number } | null
  imagePreviewDataUrl: string | null
  message: string
}

export interface TaskPreviewItem {
  sampleIndex: number
  predictedClass?: string
  sequencePosition?: number
  confidence?: number
  prediction?: number
  actualLabel?: string | number
}

export interface TaskPreview {
  type: 'classification' | 'regression' | 'language_model'
  name: string
  numClasses?: number
  classNames?: string[]
  outputValues?: number
  preview: TaskPreviewItem[]
}

export interface RunResponse {
  success: boolean
  status: 'success' | 'error'
  error: string | null
  errors: GraphError[]
  warnings: GraphError[]
  device?: string
  deviceNotice?: string
  outputShape: number[] | null
  outputDtype?: string
  parameterCount: number
  elapsedMs: number
  totalMs?: number
  inputSummary?: TensorSummary
  outputSummary?: TensorSummary
  inputSource?: 'imported' | 'random'
  inputFilename?: string | null
  inputKind?: string
  batchSize?: number
  dataNotice?: string
  task?: TaskPreview
  message?: string
}

export interface TensorSummary {
  shape: number[]
  dtype: string
  elements: number
  min: number | null
  max: number | null
  mean: number | null
  preview: number[]
}

export interface ModelSummary {
  id: string
  name: string
  savedAt: string
  nodeCount: number
  edgeCount: number
}

export interface SavedModel {
  id: string
  name: string
  savedAt: string
  graph: GraphPayload
}

export interface GraphPayload {
  version: number
  name: string
  nodes: {
    id: string
    type: ModuleType
    position: { x: number; y: number }
    data: { params: Record<string, string | number>; label?: string }
  }[]
  edges: {
    id: string
    source: string
    target: string
    sourceHandle?: string | null
    targetHandle?: string | null
  }[]
}

export interface ExportResponse {
  filename: string
  relativePath: string
  code: string
}

export interface ToastMessage {
  id: number
  kind: 'success' | 'error' | 'info'
  message: string
}


export interface ComputeDevice {
  id: string
  label: string
  available: boolean
  detail: string
}

export interface ComputeInfo {
  default: string
  autoDevice: string | null
  parallelBackend: string
  devices: ComputeDevice[]
}

export interface VisualizationLaunchPayload {
  defaultName?: string
  sourceTabId: string
  modelName: string
  graph: GraphPayload
  dataId: string
  dataFilename: string
  dataShape: number[]
  labelCount: number
  taskHint: 'classification' | 'regression' | 'unknown'
  epochs: number
  learningRate: number
  computeDevice: string
  computeLabel: string
}

export interface TrainingMetric {
  epoch: number
  loss: number
  accuracy?: number
  r2?: number
  mae?: number
}

export interface GradientSnapshot {
  epoch: number
  parameter: string
  layer: string
  shape: number[]
  image: string
  norm: number
}

export interface TrainingEvent {
  type: 'start' | 'epoch' | 'done' | 'error'
  taskType?: 'classification' | 'regression' | 'language_model'
  classNames?: string[]
  lossName?: string
  optimizerName?: string
  batchSize?: number
  inputShape?: number[]
  parameterCount?: number
  epochs?: number
  learningRate?: number
  device?: string
  deviceNotice?: string
  threads?: number
  dataFilename?: string
  dataShape?: number[]
  epoch?: number
  metrics?: Record<string, number>
  gradients?: GradientSnapshot[]
  elapsedMs?: number
  error?: string
}


export interface CustomModelSummary {
  id: string
  name: string
  description: string
  savedAt: string
  nodeCount: number
  edgeCount: number
  parameterCount: number
  inputShape: number[] | null
  outputShape: number[] | null
}

export interface SavedCustomModel {
  id: string
  name: string
  description: string
  savedAt: string
  summary: CustomModelSummary
  graph: GraphPayload
}
