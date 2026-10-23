import { useCallback, useEffect, useRef, useState } from 'react'
import ModelWorkspace from './ModelWorkspace'
import { VisualizationWorkspace } from './components/VisualizationWorkspace'
import { GRAPH_TEMPLATES } from './lib/templates'
import type { GraphPayload, SavedCustomModel, VisualizationLaunchPayload } from './types'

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
  const initialTab = useRef(createModelTab(1)).current
  const [tabs, setTabs] = useState<WorkspaceTab[]>([initialTab])
  const [activeTabId, setActiveTabId] = useState(initialTab.id)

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
          <div className="brand-mark">VD</div>
          <div>
            <strong>Visual Deep Learning Studio</strong>
            <span>模型 · 数据 · 可视化</span>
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
              <span className={`tab-kind-icon ${tab.kind}`}>{tab.kind === 'model' ? 'M' : 'V'}</span>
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
                  ×
                </span>
              )}
            </button>
          ))}
          <button className="new-tab-button" onClick={addModelTab} title="新建模型标签页 (Ctrl/Cmd+T)">
            + 新建模型
          </button>
        </div>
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
                tabId={tab.id}
                initialTemplateId={tab.initialTemplateId}
                initialGraph={tab.initialGraph}
                initialTitle={tab.initialTitle}
                onTitleChange={(title) => updateTabTitle(tab.id, title)}
                onOpenVisualization={openVisualization}
                onReuseCustomModel={openCustomModel}
              />
            ) : (
              <VisualizationWorkspace payload={tab.payload} />
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
