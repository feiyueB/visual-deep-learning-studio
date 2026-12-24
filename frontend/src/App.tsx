import { ChartNoAxesCombined, Keyboard, Plus, Workflow, X } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import ModelWorkspace from './ModelWorkspace'
import { getComputeInfo } from './lib/api'
import { GRAPH_TEMPLATES } from './lib/templates'
import type { ComputeInfo, GraphPayload, SavedCustomModel, VisualizationLaunchPayload } from './types'

const VisualizationWorkspace = lazy(() => import('./components/VisualizationWorkspace').then((module) => ({
  default: module.VisualizationWorkspace,
})))

type ModelTab = {
  id: string
  kind: 'model'
  title: string
  initialTemplateId?: string
  initialGraph?: GraphPayload
  initialTitle?: string
}

type VisualizationTab = {
  id: string
  kind: 'visualization'
  title: string
  payload: VisualizationLaunchPayload
}

type WorkspaceTab = ModelTab | VisualizationTab

function createModelTab(index: number): ModelTab {
  return {
    id: `model-${crypto.randomUUID()}`,
    kind: 'model',
    title: `模型 ${index}`,
    initialTemplateId: GRAPH_TEMPLATES[0].id,
  }
}

export default function App() {
  const help = useRef<HTMLDialogElement>(null)
  const initialTab = useRef(createModelTab(1)).current
  const [tabs, setTabs] = useState<WorkspaceTab[]>([initialTab])
  const [activeTabId, setActiveTabId] = useState(initialTab.id)
  const [computeInfo, setComputeInfo] = useState<ComputeInfo | null>()

  // 标签页共享探测结果，设备选择仍由各个工作区独立保存。
  useEffect(() => {
    getComputeInfo().then(setComputeInfo).catch(() => setComputeInfo(null))
  }, [])

  const addModelTab = useCallback(() => {
    setTabs((current) => {
      const tab = createModelTab(current.length + 1)
      setActiveTabId(tab.id)
      return [...current, tab]
    })
  }, [])

  const openCustomModel = useCallback((model: SavedCustomModel) => {
    const tab: ModelTab = {
      id: `model-${crypto.randomUUID()}`,
      kind: 'model',
      title: model.name,
      initialGraph: model.graph,
      initialTitle: model.name,
    }
    setTabs((current) => [...current, tab])
    setActiveTabId(tab.id)
  }, [])

  const openVisualization = useCallback((payload: VisualizationLaunchPayload) => {
    const tab: VisualizationTab = {
      id: `viz-${crypto.randomUUID()}`,
      kind: 'visualization',
      title: `可视化 · ${payload.modelName}`,
      payload,
    }
    setTabs((current) => [...current, tab])
    setActiveTabId(tab.id)
  }, [])

  const updateTabTitle = useCallback((tabId: string, title: string) => {
    setTabs((current) =>
      current.map((tab) => (tab.id === tabId && tab.kind === 'model' ? { ...tab, title } : tab)),
    )
  }, [])

  const closeTab = useCallback((tabId: string) => {
    setTabs((current) => {
      if (current.length <= 1) return current
      const index = current.findIndex((tab) => tab.id === tabId)
      const next = current.filter((tab) => tab.id !== tabId)
      setActiveTabId((active) => {
        if (active !== tabId) return active
        return next[Math.max(0, Math.min(index, next.length - 1))].id
      })
      return next
    })
  }, [])

  useEffect(() => {
    document.querySelector('.workspace-tab.active')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [activeTabId])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 't') {
        event.preventDefault()
        addModelTab()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [addModelTab])

  return (
    <div className="app-shell">
      <header className="app-topbar">
        <div className="brand compact-brand">
          <div className="brand-mark" aria-hidden="true">DL</div>
          <div>
            <strong>Visual Deep Learning Studio</strong>
          </div>
        </div>

        <div className="workspace-tabs" role="tablist" aria-label="工作区标签页">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              role="tab"
              aria-selected={tab.id === activeTabId}
              className={`workspace-tab ${tab.id === activeTabId ? 'active' : ''} ${tab.kind}`}
              onClick={() => setActiveTabId(tab.id)}
              title={tab.title}
            >
              <span className={`tab-kind-icon ${tab.kind}`}>{tab.kind === 'model' ? <Workflow /> : <ChartNoAxesCombined />}</span>
              <span className="tab-title">{tab.title}</span>
              {tabs.length > 1 && (
                <span
                  className="tab-close"
                  role="button"
                  aria-label={`关闭 ${tab.title}`}
                  onClick={(event) => {
                    event.stopPropagation()
                    closeTab(tab.id)
                  }}
                >
                  <X />
                </span>
              )}
            </button>
          ))}
          <button aria-label="+ 新建模型" className="new-tab-button" onClick={addModelTab} title="新建模型标签页 (Ctrl/Cmd+T)">
            <Plus />
          </button>
        </div>
        <button className="key-help" title="键盘快捷键" onClick={() => help.current?.showModal()}><Keyboard /> 快捷键</button>
        <dialog ref={help} className="shortcut-dialog">
          <header>键盘快捷键<button onClick={() => help.current?.close()} aria-label="关闭"><X /></button></header>
          {[['运行当前模型', 'Ctrl + Enter'], ['保存模型', 'Ctrl + S'], ['打开模型', 'Ctrl + O'], ['查找资源', 'Ctrl + K'], ['显示或隐藏资源库', 'Alt + 1'], ['显示或隐藏运行窗口', 'Alt + 4'], ['删除所选节点或连线', 'Delete']].map(([action, keys]) => (
            <div key={action}>{action}<kbd>{keys}</kbd></div>
          ))}
        </dialog>
      </header>

      <div className="tab-panels">
        {tabs.map((tab) => (
          <div
            key={tab.id}
            className={`tab-panel ${tab.id === activeTabId ? 'active' : ''}`}
            role="tabpanel"
            aria-hidden={tab.id !== activeTabId}
          >
            {tab.kind === 'model' ? (
              <ModelWorkspace
                active={tab.id === activeTabId}
                tabId={tab.id}
                computeInfo={computeInfo}
                initialTemplateId={tab.initialTemplateId}
                initialGraph={tab.initialGraph}
                initialTitle={tab.initialTitle}
                onTitleChange={(title) => updateTabTitle(tab.id, title)}
                onOpenVisualization={openVisualization}
                onReuseCustomModel={openCustomModel}
              />
            ) : (
              <Suspense fallback={<div className="running-state">正在打开训练窗口…</div>}>
                <VisualizationWorkspace payload={tab.payload} />
              </Suspense>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
