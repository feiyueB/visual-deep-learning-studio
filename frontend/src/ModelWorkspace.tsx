import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  Panel,
  ReactFlow,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type EdgeMouseHandler,
  type NodeMouseHandler,
} from '@xyflow/react'
import { UnifiedSidebar } from './components/UnifiedSidebar'
import { DataWorkspace } from './components/DataWorkspace'
import { ModuleNode } from './components/ModuleNode'
import { Inspector } from './components/Inspector'
import { RunPanel } from './components/RunPanel'
import { EncapsulateModelModal, ExportCodeModal, LoadModelModal, SaveModelModal } from './components/Modals'
import {
  buildGraphPayload,
  deleteData,
  exportCode,
  getComputeInfo,
  healthCheck,
  inferGraph,
  listCustomModels,
  loadCustomModel,
  loadModel,
  runGraph,
  saveModel,
  saveCustomModel,
  uploadData,
} from './lib/api'
import { MODULE_BY_TYPE, defaultParams } from './lib/modules'
import { GRAPH_TEMPLATES, cloneTemplate, type SampleDefinition } from './lib/templates'
import type {
  ComputeDevice,
  CustomModelSummary,
  DatasetInfo,
  ExportResponse,
  GraphPayload,
  InferenceResponse,
  ModuleType,
  RunResponse,
  SavedCustomModel,
  StudioEdge,
  StudioNode,
  ToastMessage,
  VisualizationLaunchPayload,
} from './types'

const nodeTypes = { module: ModuleNode }

const EMPTY_INFERENCE: InferenceResponse = {
  valid: false,
  nodes: {},
  edges: {},
  errors: [],
  warnings: [],
  topologicalOrder: [],
  parameterCount: 0,
}

function decoratedEdges(edges: StudioEdge[]): StudioEdge[] {
  return edges.map((edge) => ({
    ...edge,
    type: 'smoothstep',
    markerEnd: { type: MarkerType.ArrowClosed },
    style: { stroke: '#64748b', strokeWidth: 2 },
  }))
}


function parseShapeText(value: unknown): number[] | null {
  if (Array.isArray(value)) return value.map(Number)
  if (typeof value !== 'string' || !value.trim()) return null
  const parts = value.replace(/x/gi, ',').split(',').map((part) => part.trim()).filter(Boolean)
  const parsed = parts.map(Number)
  if (!parsed.length || parsed.some((item) => !Number.isFinite(item) || item < 1)) return null
  return parsed
}

function sameShape(left: number[], right: number[] | null): boolean {
  return Boolean(right && left.length === right.length && left.every((value, index) => value === right[index]))
}


function graphPayloadToStudio(graph: GraphPayload): { nodes: StudioNode[]; edges: StudioEdge[] } {
  return {
    nodes: graph.nodes.map((graphNode) => ({
      id: graphNode.id,
      type: 'module',
      position: graphNode.position,
      data: {
        moduleType: graphNode.type,
        label: graphNode.data.label ?? MODULE_BY_TYPE[graphNode.type].label,
        params: graphNode.data.params,
      },
    })),
    edges: decoratedEdges(
      graph.edges.map((graphEdge) => ({
        ...graphEdge,
        type: 'smoothstep',
      })),
    ),
  }
}

interface ModelWorkspaceProps {
  tabId: string
  initialTemplateId?: string
  initialGraph?: GraphPayload
  initialTitle?: string
  onTitleChange: (title: string) => void
  onOpenVisualization: (payload: VisualizationLaunchPayload) => void
  onReuseCustomModel: (model: SavedCustomModel) => void
}

function ModelWorkspaceInner({
  tabId,
  initialTemplateId,
  initialGraph,
  initialTitle,
  onTitleChange,
  onOpenVisualization,
  onReuseCustomModel,
}: ModelWorkspaceProps) {
  const initialTemplate = useMemo(
    () => initialGraph
      ? null
      : GRAPH_TEMPLATES.find((template) => template.id === initialTemplateId) ?? GRAPH_TEMPLATES[0],
    [initialGraph, initialTemplateId],
  )
  const initial = useMemo(
    () => initialGraph
      ? graphPayloadToStudio(initialGraph)
      : cloneTemplate(initialTemplate ?? GRAPH_TEMPLATES[0]),
    [initialGraph, initialTemplate],
  )
  const [nodes, setNodes, onNodesChange] = useNodesState<StudioNode>(initial.nodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState<StudioEdge>(decoratedEdges(initial.edges))
  const [modelName, setModelName] = useState(initialTitle ?? initialGraph?.name ?? initialTemplate?.name ?? '未命名模型')
  const [dataset, setDataset] = useState<DatasetInfo | null>(null)
  const [sampleDefinition, setSampleDefinition] = useState<SampleDefinition | null>(initialTemplate?.sample ?? null)
  const [uploadingData, setUploadingData] = useState(false)
  const [dataError, setDataError] = useState<string | null>(null)
  const [centerView, setCenterView] = useState<'model' | 'data'>('model')
  const [visualizeRequested, setVisualizeRequested] = useState(false)
  const [visualizationEpochs, setVisualizationEpochs] = useState(20)
  const [computeDevices, setComputeDevices] = useState<ComputeDevice[]>([
    { id: 'cpu', label: '本地 CPU', available: true, detail: 'PyTorch CPU' },
  ])
  const [computeDevice, setComputeDevice] = useState('cpu')
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null)
  const [inference, setInference] = useState<InferenceResponse>(EMPTY_INFERENCE)
  const [inferring, setInferring] = useState(true)
  const [isRunning, setIsRunning] = useState(false)
  const [runResult, setRunResult] = useState<RunResponse | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)
  const [saveOpen, setSaveOpen] = useState(false)
  const [loadOpen, setLoadOpen] = useState(false)
  const [exportData, setExportData] = useState<ExportResponse | null>(null)
  const [encapsulateOpen, setEncapsulateOpen] = useState(false)
  const [customModels, setCustomModels] = useState<CustomModelSummary[]>([])
  const [customModelsLoading, setCustomModelsLoading] = useState(false)
  const [health, setHealth] = useState<'checking' | 'ok' | 'down'>('checking')
  const [torchVersion, setTorchVersion] = useState<string | null>(null)
  const [toasts, setToasts] = useState<ToastMessage[]>([])
  const inferenceRequest = useRef(0)
  const toastCounter = useRef(0)
  const titleCallbackRef = useRef(onTitleChange)
  const { screenToFlowPosition, fitView } = useReactFlow()

  const payload = useMemo(
    () => buildGraphPayload(modelName, nodes, edges),
    [modelName, nodes, edges],
  )
  const inferenceKey = useMemo(
    () => JSON.stringify({ nodes: payload.nodes, edges: payload.edges }),
    [payload.nodes, payload.edges],
  )

  const notify = useCallback((message: string, kind: ToastMessage['kind'] = 'info') => {
    const id = ++toastCounter.current
    setToasts((current) => [...current, { id, kind, message }])
    window.setTimeout(() => {
      setToasts((current) => current.filter((toast) => toast.id !== id))
    }, 4200)
  }, [])

  useEffect(() => {
    let active = true
    healthCheck()
      .then((result) => {
        if (!active) return
        setHealth('ok')
        setTorchVersion(result.torch)
      })
      .catch(() => {
        if (active) setHealth('down')
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    titleCallbackRef.current = onTitleChange
  }, [onTitleChange])

  useEffect(() => {
    titleCallbackRef.current(modelName || '未命名模型')
  }, [modelName])

  useEffect(() => {
    let active = true
    getComputeInfo()
      .then((info) => {
        if (!active) return
        setComputeDevices(info.devices)
        setComputeDevice(info.default)
      })
      .catch(() => undefined)
    return () => {
      active = false
    }
  }, [])

  const refreshCustomModels = useCallback(async () => {
    setCustomModelsLoading(true)
    try {
      setCustomModels(await listCustomModels())
    } catch {
      // The library remains usable even if the optional custom-model API is unavailable.
    } finally {
      setCustomModelsLoading(false)
    }
  }, [])

  useEffect(() => {
    void refreshCustomModels()
  }, [refreshCustomModels])

  useEffect(() => {
    const requestId = ++inferenceRequest.current
    setInferring(true)
    setRunResult(null)
    const timer = window.setTimeout(() => {
      const graph = JSON.parse(inferenceKey) as Pick<GraphPayload, 'nodes' | 'edges'>
      inferGraph({ version: 1, name: modelName, ...graph })
        .then((result) => {
          if (requestId !== inferenceRequest.current) return
          setInference(result)
          setApiError(null)
          setNodes((currentNodes) =>
            currentNodes.map((node) => ({
              ...node,
              data: { ...node.data, inference: result.nodes[node.id] },
            })),
          )
          setEdges((currentEdges) =>
            currentEdges.map((edge) => {
              const edgeInference = result.edges[edge.id]
              return {
                ...edge,
                data: { ...edge.data, inference: edgeInference },
                style:
                  edgeInference?.valid === false
                    ? { stroke: '#ef4444', strokeWidth: 2.5 }
                    : { stroke: '#64748b', strokeWidth: 2 },
              }
            }),
          )
        })
        .catch((error: Error) => {
          if (requestId !== inferenceRequest.current) return
          setApiError(error.message)
          setInference(EMPTY_INFERENCE)
        })
        .finally(() => {
          if (requestId === inferenceRequest.current) setInferring(false)
        })
    }, 320)
    return () => window.clearTimeout(timer)
  }, [inferenceKey, modelName, setEdges, setNodes])

  const selectedNode = nodes.find((node) => node.id === selectedNodeId) ?? null
  const selectedEdge = edges.find((edge) => edge.id === selectedEdgeId) ?? null
  const selectedDefinition = selectedNode ? MODULE_BY_TYPE[selectedNode.data.moduleType] : null
  const inputNode = nodes.find((node) => node.data.moduleType === 'input') ?? null
  const expectedInputShape = parseShapeText(inputNode?.data.params.shape)
  const dataMode: 'tabular' | 'image' = nodes.some((node) => node.data.moduleType === 'conv2d')
    ? 'image'
    : 'tabular'
  const datasetCompatible = dataset && expectedInputShape
    ? sameShape(dataset.sampleShape, expectedInputShape)
    : !dataset

  const addModuleAt = useCallback(
    (type: ModuleType, position?: { x: number; y: number }) => {
      if (nodes.length >= 64) {
        notify('最多支持 64 个节点，请先清理画布。', 'error')
        return
      }
      const definition = MODULE_BY_TYPE[type]
      const id = `node-${crypto.randomUUID()}`
      const newNode: StudioNode = {
        id,
        type: 'module',
        position: position ?? {
          x: 220 + (nodes.length % 4) * 70,
          y: 130 + (nodes.length % 5) * 70,
        },
        data: {
          moduleType: type,
          label: definition.label,
          params: defaultParams(type),
        },
      }
      setNodes((current) => [
        ...current.map((node) => ({ ...node, selected: false })),
        { ...newNode, selected: true },
      ])
      setSelectedNodeId(id)
      setSelectedEdgeId(null)
      notify(`已添加 ${definition.label}`, 'success')
    },
    [nodes.length, notify, setNodes],
  )

  const onDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault()
      const type = event.dataTransfer.getData('application/visual-dl-module') as ModuleType
      if (!type || !(type in MODULE_BY_TYPE)) return
      const position = screenToFlowPosition({ x: event.clientX, y: event.clientY })
      addModuleAt(type, { x: position.x - 105, y: position.y - 55 })
    },
    [addModuleAt, screenToFlowPosition],
  )

  const onConnect = useCallback(
    (connection: Connection) => {
      if (!connection.source || !connection.target) return
      setEdges((current) => {
        const withoutPrevious = current.filter(
          (edge) =>
            !(
              edge.target === connection.target &&
              edge.targetHandle === connection.targetHandle
            ),
        )
        return addEdge(
          {
            ...connection,
            id: `edge-${crypto.randomUUID()}`,
            type: 'smoothstep',
            markerEnd: { type: MarkerType.ArrowClosed },
            style: { stroke: '#64748b', strokeWidth: 2 },
          },
          withoutPrevious,
        )
      })
    },
    [setEdges],
  )

  const onNodeClick: NodeMouseHandler<StudioNode> = useCallback((_, node) => {
    setSelectedNodeId(node.id)
    setSelectedEdgeId(null)
  }, [])

  const onEdgeClick: EdgeMouseHandler<StudioEdge> = useCallback((_, edge) => {
    setSelectedEdgeId(edge.id)
    setSelectedNodeId(null)
  }, [])

  const deleteSelection = useCallback(() => {
    if (selectedNodeId) {
      setNodes((current) => current.filter((node) => node.id !== selectedNodeId))
      setEdges((current) =>
        current.filter((edge) => edge.source !== selectedNodeId && edge.target !== selectedNodeId),
      )
      setSelectedNodeId(null)
      notify('节点已删除', 'info')
    } else if (selectedEdgeId) {
      setEdges((current) => current.filter((edge) => edge.id !== selectedEdgeId))
      setSelectedEdgeId(null)
      notify('连线已删除', 'info')
    }
  }, [notify, selectedEdgeId, selectedNodeId, setEdges, setNodes])

  useEffect(() => {
    const onDeleteKey = (event: KeyboardEvent) => {
      if (event.key !== 'Delete' && event.key !== 'Backspace') return
      const target = event.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return
      }
      if (!selectedNodeId && !selectedEdgeId) return
      event.preventDefault()
      deleteSelection()
    }
    window.addEventListener('keydown', onDeleteKey)
    return () => window.removeEventListener('keydown', onDeleteKey)
  }, [deleteSelection, selectedEdgeId, selectedNodeId])

  const changeParam = useCallback(
    (name: string, value: string | number) => {
      if (!selectedNodeId) return
      setNodes((current) =>
        current.map((node) =>
          node.id === selectedNodeId
            ? { ...node, data: { ...node.data, params: { ...node.data.params, [name]: value } } }
            : node,
        ),
      )
    },
    [selectedNodeId, setNodes],
  )

  const handleUploadData = useCallback(
    async (file: File, labelColumn: 'auto' | 'none' | 'last', sampleLabel?: string) => {
      if (!expectedInputShape) {
        setDataError('Input 节点形状无效，无法上传数据。')
        return
      }
      setUploadingData(true)
      setDataError(null)
      try {
        const uploaded = await uploadData(file, expectedInputShape, labelColumn, sampleLabel)
        if (dataset) {
          void deleteData(dataset.dataId).catch(() => undefined)
        }
        setDataset(uploaded)
        setRunResult(null)
        notify(`已导入 ${uploaded.filename}，形状 [${uploaded.dataShape.join(', ')}]。`, 'success')
      } catch (error) {
        const message = error instanceof Error ? error.message : '数据上传失败。'
        setDataError(message)
        notify(message, 'error')
      } finally {
        setUploadingData(false)
      }
    },
    [dataset, expectedInputShape, notify],
  )

  const handleLoadSampleData = useCallback(async (sample: SampleDefinition) => {
    try {
      const response = await fetch(sample.url)
      if (!response.ok) throw new Error(`示例数据下载失败（HTTP ${response.status}）。`)
      const blob = await response.blob()
      const file = new File([blob], sample.filename, {
        type: sample.filename.endsWith('.png') ? 'image/png' : 'text/csv',
      })
      setSampleDefinition(sample)
      await handleUploadData(file, sample.labelColumn, sample.sampleLabel)
    } catch (error) {
      const message = error instanceof Error ? error.message : '示例数据加载失败。'
      setDataError(message)
      notify(message, 'error')
    }
  }, [handleUploadData, notify])

  const clearDataset = useCallback(() => {
    if (dataset) {
      void deleteData(dataset.dataId).catch(() => undefined)
    }
    setDataset(null)
    setDataError(null)
    setRunResult(null)
    notify('已移除导入数据，Run 将使用随机示例 Tensor。', 'info')
  }, [dataset, notify])

  const handleRun = async () => {
    if (!inference.valid) {
      notify('计算图还有错误，请先根据右侧诊断修复。', 'error')
      return
    }
    if (dataset && !datasetCompatible) {
      notify('上传数据形状与 Input 节点不匹配，请重新上传或修改模型。', 'error')
      return
    }
    if (visualizeRequested) {
      if (!dataset || dataset.labelCount < 2) {
        notify('实时可视化需要至少 2 条带标签数据，请先在左侧数据库上传带标签 CSV。', 'error')
        return
      }
      const selectedCompute = computeDevices.find((device) => device.id === computeDevice)
      onOpenVisualization({
        sourceTabId: tabId,
        modelName: modelName || '未命名模型',
        graph: payload,
        dataId: dataset.dataId,
        dataFilename: dataset.filename,
        dataShape: dataset.dataShape,
        labelCount: dataset.labelCount,
        taskHint: dataset.labelCount > 1 ? 'classification' : 'unknown',
        epochs: visualizationEpochs,
        learningRate: 0.05,
        computeDevice,
        computeLabel: selectedCompute?.label ?? computeDevice,
      })
      notify('已新建可视化标签页，正在启动真实训练。', 'success')
      return
    }
    setIsRunning(true)
    setRunResult(null)
    setApiError(null)
    try {
      const result = await runGraph(
        payload,
        dataset && datasetCompatible ? dataset.dataId : null,
        computeDevice,
      )
      setRunResult(result)
      if (result.success) {
        notify('真实 PyTorch 前向传播执行成功。', 'success')
      } else {
        notify(result.error ?? '模型运行失败。', 'error')
      }
    } catch (error) {
      setApiError(error instanceof Error ? error.message : '模型运行失败。')
      notify(error instanceof Error ? error.message : '模型运行失败。', 'error')
    } finally {
      setIsRunning(false)
    }
  }

  const handleSave = async (name: string) => {
    await saveModel(name, payload)
    setSaveOpen(false)
    notify(`模型“${name}”已保存到服务端。`, 'success')
  }

  const handleEncapsulate = async (name: string, description: string) => {
    await saveCustomModel(name, description, payload)
    await refreshCustomModels()
    setEncapsulateOpen(false)
    notify(`模型“${name}”已封装，可从左侧“我的封装”一键复用。`, 'success')
  }

  const handleReuseCustomModel = async (model: CustomModelSummary) => {
    try {
      const saved = await loadCustomModel(model.id)
      onReuseCustomModel(saved)
    } catch (error) {
      notify(error instanceof Error ? error.message : '打开封装模型失败。', 'error')
    }
  }

  const handleLoad = async (id: string) => {
    const saved = await loadModel(id)
    const loaded = graphPayloadToStudio(saved.graph)
    const loadedNodes = loaded.nodes
    const loadedEdges = loaded.edges
    if (dataset) void deleteData(dataset.dataId).catch(() => undefined)
    setDataset(null)
    setSampleDefinition(null)
    setDataError(null)
    setNodes(loadedNodes)
    setEdges(loadedEdges)
    setModelName(saved.name)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setRunResult(null)
    setLoadOpen(false)
    notify(`已打开模型“${saved.name}”。`, 'success')
    window.setTimeout(() => void fitView({ padding: 0.2, duration: 400 }), 100)
  }

  const handleExport = async () => {
    if (!inference.valid) {
      notify('计算图无效，无法导出代码。请先修复右侧诊断。', 'error')
      return
    }
    try {
      const exported = await exportCode(payload)
      setExportData(exported)
      notify(`代码已生成：${exported.relativePath}`, 'success')
    } catch (error) {
      notify(error instanceof Error ? error.message : '代码导出失败。', 'error')
    }
  }

  const applyTemplate = (templateId: string) => {
    const template = GRAPH_TEMPLATES.find((item) => item.id === templateId)
    if (!template) return
    if (nodes.length > 0 && !window.confirm('加载示例会替换当前画布内容。未保存的修改将丢失，确定继续吗？')) {
      return
    }
    if (dataset) void deleteData(dataset.dataId).catch(() => undefined)
    const cloned = cloneTemplate(template)
    setDataset(null)
    setSampleDefinition(template.sample ?? null)
    setDataError(null)
    setNodes(cloned.nodes)
    setEdges(decoratedEdges(cloned.edges))
    setModelName(template.name)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setRunResult(null)
    notify(`已加载示例：${template.name}`, 'info')
    window.setTimeout(() => void fitView({ padding: 0.2, duration: 400 }), 100)
  }

  const clearCanvas = () => {
    if (!window.confirm('确定清空画布吗？未保存的节点和连线会丢失。')) return
    if (dataset) void deleteData(dataset.dataId).catch(() => undefined)
    setNodes([])
    setEdges([])
    setDataset(null)
    setSampleDefinition(null)
    setDataError(null)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setRunResult(null)
    setModelName('未命名模型')
  }

  return (
    <div className="model-workspace">
      <div className="workspace-toolbar">
        <div className="workspace-toolbar-left">
          <label className="model-name-field">
            <span>模型</span>
            <input
              value={modelName}
              maxLength={100}
              onChange={(event) => setModelName(event.target.value)}
              aria-label="模型名称"
            />
          </label>
          <select
            className="template-select"
            value=""
            onChange={(event) => {
              applyTemplate(event.target.value)
              event.currentTarget.value = ''
            }}
            aria-label="加载示例"
          >
            <option value="">加载示例…</option>
            {GRAPH_TEMPLATES.map((template) => (
              <option key={template.id} value={template.id}>{template.name}</option>
            ))}
          </select>
          <div className="center-view-switch">
            <button className={centerView === 'model' ? 'active' : ''} onClick={() => setCenterView('model')}>
              模型
            </button>
            <button className={centerView === 'data' ? 'active' : ''} onClick={() => setCenterView('data')}>
              数据
            </button>
          </div>
        </div>

        <div className="toolbar">
          <button className="ghost-button" onClick={clearCanvas} title="清空画布">清空</button>
          <button className="secondary-button" onClick={() => setLoadOpen(true)}>打开</button>
          <button className="secondary-button" onClick={() => setSaveOpen(true)}>保存</button>
          <button className="secondary-button" onClick={() => setEncapsulateOpen(true)}>封装模型</button>
          <button className="secondary-button" onClick={() => void handleExport()}>导出代码</button>
          <button
            className="run-button"
            onClick={() => void handleRun()}
            disabled={isRunning || inferring || !inference.valid || Boolean(dataset && !datasetCompatible)}
            title={
              !inference.valid
                ? '请先修复计算图错误'
                : dataset && !datasetCompatible
                  ? '导入数据与 Input 形状不匹配'
                  : visualizeRequested
                    ? '使用导入数据训练并打开实时可视化标签页'
                    : dataset
                      ? '使用导入数据执行真实 PyTorch 前向传播'
                      : '使用随机示例 Tensor 执行真实 PyTorch 前向传播'
            }
          >
            {isRunning ? <span className="spinner small" /> : <span className="play-icon">▶</span>}
            {isRunning ? '运行中' : visualizeRequested ? '训练并可视化' : 'Run'}
          </button>
        </div>
      </div>

      <div className="workspace">
        <UnifiedSidebar
          expectedInputShape={expectedInputShape}
          dataMode={dataMode}
          dataset={dataset}
          uploading={uploadingData}
          dataError={dataError}
          onAddModule={addModuleAt}
          onUploadData={handleUploadData}
          onLoadSample={handleLoadSampleData}
          onClearData={clearDataset}
          onShowData={() => setCenterView('data')}
          customModels={customModels}
          customModelsLoading={customModelsLoading}
          onReuseCustomModel={handleReuseCustomModel}
        />

        <main className="canvas-wrap">
          {centerView === 'model' ? (
          <ReactFlow<StudioNode, StudioEdge>
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={onNodeClick}
            onEdgeClick={onEdgeClick}
            onPaneClick={() => {
              setSelectedNodeId(null)
              setSelectedEdgeId(null)
            }}
            onNodesDelete={() => setSelectedNodeId(null)}
            onEdgesDelete={() => setSelectedEdgeId(null)}
            deleteKeyCode={['Backspace', 'Delete']}
            fitView
            fitViewOptions={{ padding: 0.18 }}
            minZoom={0.2}
            maxZoom={1.8}
            snapToGrid
            snapGrid={[16, 16]}
            defaultEdgeOptions={{
              type: 'smoothstep',
              markerEnd: { type: MarkerType.ArrowClosed },
              style: { stroke: '#64748b', strokeWidth: 2 },
            }}
            colorMode="dark"
            proOptions={{ hideAttribution: false }}
          >
            <Background variant={BackgroundVariant.Dots} gap={22} size={1.3} color="#2a3852" />
            <Controls position="bottom-right" showInteractive={false} />
            <MiniMap
              position="bottom-left"
              pannable
              zoomable
              nodeColor={(node) => MODULE_BY_TYPE[(node as StudioNode).data.moduleType]?.color ?? '#64748b'}
              maskColor="rgba(5, 10, 20, 0.72)"
            />
            <Panel position="top-left" className="canvas-status-panel">
              <div className={`canvas-status ${inferring ? 'checking' : inference.valid ? 'ok' : 'bad'}`}>
                <span className="status-light" />
                {inferring
                  ? '正在推断 Tensor 形状…'
                  : inference.valid
                    ? `计算图合法 · 参数量 ${inference.parameterCount.toLocaleString()}`
                    : `需要修复 ${inference.errors.length} 个问题`}
              </div>
              {inference.warnings.length > 0 && (
                <div className="canvas-warning">{inference.warnings.length} 条非阻塞提醒</div>
              )}
            </Panel>
          </ReactFlow>
          ) : (
            <DataWorkspace
              dataset={dataset}
              expectedInputShape={expectedInputShape}
              dataMode={dataMode}
              sample={sampleDefinition}
              uploading={uploadingData}
              error={dataError}
              onLoadSample={() => sampleDefinition ? handleLoadSampleData(sampleDefinition) : Promise.resolve()}
              onClear={clearDataset}
            />
          )}
        </main>

        <aside className={`right-rail ${selectedNode || selectedEdge ? 'with-inspector' : ''}`}>
          {(selectedNode || selectedEdge) && (
            <Inspector
              node={selectedNode}
              edge={selectedEdge}
              definition={selectedDefinition}
              onChangeParam={changeParam}
              onDelete={deleteSelection}
            />
          )}
          <RunPanel
            inference={inference}
            runResult={runResult}
            isRunning={isRunning}
            apiError={apiError}
            dataset={dataset}
            visualize={visualizeRequested}
            onVisualizeChange={setVisualizeRequested}
            epochs={visualizationEpochs}
            onEpochsChange={setVisualizationEpochs}
            computeDevices={computeDevices}
            computeDevice={computeDevice}
            onComputeDeviceChange={setComputeDevice}
          />
        </aside>
      </div>

      <footer className="statusbar">
        <span>{nodes.length} 个节点</span>
        <span>{edges.length} 条连线</span>
        <span className={inference.valid ? 'text-ok' : 'text-warn'}>
          {inference.valid ? '图校验通过' : '图尚未通过校验'}
        </span>
        <span className={dataset && datasetCompatible ? 'text-ok' : ''}>
          数据：{dataset ? `${dataset.filename} [${dataset.dataShape.join(', ')}]` : '随机示例'}
        </span>
        <span className="statusbar-spacer" />
        <span className={`backend-indicator ${health}`}>
          <span className="status-light" />
          {health === 'ok'
            ? `后端在线 · PyTorch ${torchVersion ?? '已连接'}`
            : health === 'down'
              ? '后端离线'
              : '正在连接后端…'}
        </span>
      </footer>

      <SaveModelModal
        open={saveOpen}
        defaultName={modelName}
        onClose={() => setSaveOpen(false)}
        onSave={handleSave}
      />
      <LoadModelModal
        open={loadOpen}
        onClose={() => setLoadOpen(false)}
        onLoad={handleLoad}
      />
      <ExportCodeModal data={exportData} onClose={() => setExportData(null)} />
      <EncapsulateModelModal
        open={encapsulateOpen}
        defaultName={modelName}
        onClose={() => setEncapsulateOpen(false)}
        onSave={handleEncapsulate}
      />

      <div className="toast-stack">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.kind}`}>
            {toast.message}
          </div>
        ))}
      </div>
    </div>
  )
}


export default function ModelWorkspace(props: ModelWorkspaceProps) {
  return (
    <ReactFlowProvider>
      <ModelWorkspaceInner {...props} />
    </ReactFlowProvider>
  )
}
