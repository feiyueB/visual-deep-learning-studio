import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  Panel,
  ReactFlow,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type EdgeMouseHandler,
  type NodeMouseHandler,
} from '@xyflow/react'
import { Sidebar } from './components/Sidebar'
import { ModuleNode } from './components/ModuleNode'
import { Inspector } from './components/Inspector'
import { RunPanel } from './components/RunPanel'
import { ExportCodeModal, LoadModelModal, SaveModelModal } from './components/Modals'
import {
  buildGraphPayload,
  exportCode,
  healthCheck,
  inferGraph,
  loadModel,
  runGraph,
  saveModel,
} from './lib/api'
import { MODULE_BY_TYPE, defaultParams } from './lib/modules'
import { GRAPH_TEMPLATES, cloneTemplate } from './lib/templates'
import type {
  ExportResponse,
  GraphPayload,
  InferenceResponse,
  ModuleType,
  RunResponse,
  StudioEdge,
  StudioNode,
  ToastMessage,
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

export default function App() {
  const initial = useMemo(() => cloneTemplate(GRAPH_TEMPLATES[0]), [])
  const [nodes, setNodes, onNodesChange] = useNodesState<StudioNode>(initial.nodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState<StudioEdge>(decoratedEdges(initial.edges))
  const [modelName, setModelName] = useState(GRAPH_TEMPLATES[0].name)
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
  const [health, setHealth] = useState<'checking' | 'ok' | 'down'>('checking')
  const [torchVersion, setTorchVersion] = useState<string | null>(null)
  const [toasts, setToasts] = useState<ToastMessage[]>([])
  const inferenceRequest = useRef(0)
  const toastCounter = useRef(0)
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

  const handleRun = async () => {
    if (!inference.valid) {
      notify('计算图还有错误，请先根据右侧诊断修复。', 'error')
      return
    }
    setIsRunning(true)
    setRunResult(null)
    setApiError(null)
    try {
      const result = await runGraph(payload)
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

  const handleLoad = async (id: string) => {
    const saved = await loadModel(id)
    const loadedNodes: StudioNode[] = saved.graph.nodes.map((savedNode) => ({
      id: savedNode.id,
      type: 'module',
      position: savedNode.position,
      data: {
        moduleType: savedNode.type,
        label: savedNode.data.label ?? MODULE_BY_TYPE[savedNode.type].label,
        params: savedNode.data.params,
      },
    }))
    const loadedEdges = decoratedEdges(
      saved.graph.edges.map((savedEdge) => ({
        ...savedEdge,
        id: savedEdge.id,
        type: 'smoothstep',
      })),
    )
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
    const cloned = cloneTemplate(template)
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
    setNodes([])
    setEdges([])
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setRunResult(null)
    setModelName('未命名模型')
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">VD</div>
          <div>
            <strong>Visual Deep Learning Studio</strong>
            <span>拖拽搭建 · 形状推断 · 真实 PyTorch</span>
          </div>
        </div>

        <div className="topbar-center">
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
        </div>

        <div className="toolbar">
          <button className="ghost-button" onClick={clearCanvas} title="清空画布">清空</button>
          <button className="secondary-button" onClick={() => setLoadOpen(true)}>打开</button>
          <button className="secondary-button" onClick={() => setSaveOpen(true)}>保存</button>
          <button className="secondary-button" onClick={() => void handleExport()}>导出代码</button>
          <button
            className="run-button"
            onClick={() => void handleRun()}
            disabled={isRunning || inferring || !inference.valid}
            title={!inference.valid ? '请先修复计算图错误' : '执行真实 PyTorch 前向传播'}
          >
            {isRunning ? <span className="spinner small" /> : <span className="play-icon">▶</span>}
            {isRunning ? '运行中' : 'Run'}
          </button>
        </div>
      </header>

      <div className="workspace">
        <Sidebar onAddModule={addModuleAt} />

        <main className="canvas-wrap" onDrop={onDrop} onDragOver={(event) => event.preventDefault()}>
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
        </main>

        <aside className="right-rail">
          <Inspector
            node={selectedNode}
            edge={selectedEdge}
            definition={selectedDefinition}
            onChangeParam={changeParam}
            onDelete={deleteSelection}
          />
          <RunPanel
            inference={inference}
            runResult={runResult}
            isRunning={isRunning}
            apiError={apiError}
          />
        </aside>
      </div>

      <footer className="statusbar">
        <span>{nodes.length} 个节点</span>
        <span>{edges.length} 条连线</span>
        <span className={inference.valid ? 'text-ok' : 'text-warn'}>
          {inference.valid ? '图校验通过' : '图尚未通过校验'}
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
