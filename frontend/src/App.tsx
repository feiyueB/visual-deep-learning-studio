import { ChartNoAxesCombined, Keyboard, Plus, Settings, Workflow, X } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { LanguageContext, useLanguage, type Language } from './lib/i18n'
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
  const { language, setLanguage, t, failed } = useLanguage()
  const settings = useRef<HTMLDialogElement>(null)
  const help = useRef<HTMLDialogElement>(null)
  const [initialTab] = useState(() => createModelTab(1))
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
      title: payload.modelName,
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
      if (document.querySelector('dialog[open]')) return
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 't') {
        event.preventDefault()
        addModelTab()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [addModelTab])

  function tabTitle(tab: WorkspaceTab) {
    if (tab.kind === 'model') return tab.title
    const name = tab.payload.defaultName ? t(tab.payload.defaultName) : tab.title
    return `${t('可视化')} · ${name}`
  }

  return (
    <LanguageContext.Provider value={t}>
      <div className="app-shell">
        <header className="app-topbar">
          <div className="brand compact-brand">
            <div className="brand-mark" aria-hidden="true">DL</div>
            <div>
              <strong>Visual Deep Learning Studio</strong>
            </div>
          </div>

          <div className="workspace-tabs" role="tablist" aria-label={t('工作区标签页')}>
            {tabs.map((tab) => (
              <button
                key={tab.id}
                role="tab"
                aria-selected={tab.id === activeTabId}
                className={`workspace-tab ${tab.id === activeTabId ? 'active' : ''} ${tab.kind}`}
                onClick={() => setActiveTabId(tab.id)}
                title={tabTitle(tab)}
              >
                <span className={`tab-kind-icon ${tab.kind}`}>{tab.kind === 'model' ? <Workflow /> : <ChartNoAxesCombined />}</span>
                <span className="tab-title">{tabTitle(tab)}</span>
                {tabs.length > 1 && (
                  <span
                    className="tab-close"
                    role="button"
                    aria-label={`${t('关闭')} ${tabTitle(tab)}`}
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
            <button aria-label={t('+ 新建模型')} className="new-tab-button" onClick={addModelTab} title={t('新建模型标签页 (Ctrl/Cmd+T)')}>
              <Plus />
            </button>
          </div>
          <button className="key-help" title={t('键盘快捷键')} onClick={() => help.current?.showModal()}><Keyboard /> {t('快捷键')}</button>
          <button className="settings-button" title={t('设置')} aria-label={t('设置')} onClick={() => settings.current?.showModal()}>
            <Settings /><span>{t('设置')}</span>
          </button>
          <dialog ref={settings} aria-labelledby="settings-title" className="shortcut-dialog settings-dialog"
            onClick={(event) => { if (event.target === event.currentTarget) settings.current?.close() }}>
            <header id="settings-title">{t('设置')}<button aria-label={t('关闭')} onClick={() => settings.current?.close()}><X /></button></header>
            <label>
              {t('界面语言')} {language === 'zh-CN' && ' / Language'}
              <select value={language} onChange={(event) => setLanguage(event.target.value as Language)}>
                <option value="zh-CN" lang="zh-CN">简体中文</option>
                <option value="en" lang="en">English</option>
              </select>
            </label>
            {failed ? <p role="alert">语言包加载失败，请刷新后重试。 / Reload to retry.</p> : <p>{t('语言选择会保存在此浏览器中。')}</p>}
            <footer><button className="primary-button" onClick={() => settings.current?.close()}>{t('完成')}</button></footer>
          </dialog>
          <dialog ref={help} className="shortcut-dialog">
            <header>{t('键盘快捷键')}<button onClick={() => help.current?.close()} aria-label={t('关闭')}><X /></button></header>
            {[[t('运行当前模型'), 'Ctrl + Enter'], [t('保存模型'), 'Ctrl + S'], [t('打开模型'), 'Ctrl + O'], [t('查找资源'), 'Ctrl + K'], [t('显示或隐藏资源库'), 'Alt + 1'], [t('显示或隐藏运行窗口'), 'Alt + 4'], [t('删除所选节点或连线'), 'Delete']].map(([action, keys]) => (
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
                <Suspense fallback={<div className="running-state">{t('正在打开训练窗口…')}</div>}>
                  <VisualizationWorkspace payload={tab.payload} />
                </Suspense>
              )}
            </div>
          ))}
        </div>
      </div>
    </LanguageContext.Provider>
  )
}
