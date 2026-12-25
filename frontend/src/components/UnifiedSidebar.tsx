import { useText } from '../lib/i18n'
import { Blocks, Database, Search, X, FileSpreadsheet, FileImage, Box, Upload } from 'lucide-react'
import { ModuleGlyph } from './ModuleGlyph'
import { useEffect, useRef, useState } from 'react'
import { CATEGORIES, MODULE_DEFINITIONS } from '../lib/modules'
import { DATA_LIBRARY, type DataLibraryItem, type SampleDefinition } from '../lib/templates'
import type { CustomModelSummary, DatasetInfo, ModuleType } from '../types'

type LabelColumn = 'auto' | 'none' | 'last'
type LibraryDragPayload =
  | { kind: 'module'; type: ModuleType; category: string }
  | { kind: 'data'; id: string; category: string }

interface UnifiedSidebarProps {
  hasTransformer: boolean
  expectedInputShape: number[] | null
  dataMode: 'tabular' | 'image'
  dataset: DatasetInfo | null
  uploading: boolean
  dataError: string | null
  onAddModule: (type: ModuleType) => void
  onUploadData: (file: File, labelColumn: LabelColumn, sampleLabel?: string) => Promise<void>
  onLoadSample: (sample: SampleDefinition) => Promise<void>
  onClearData: () => void
  onShowData: () => void
  customModels: CustomModelSummary[]
  customModelsLoading: boolean
  onReuseCustomModel: (model: CustomModelSummary) => Promise<void>
}

const MODULE_CATEGORIES = CATEGORIES
const DATA_CATEGORIES: DataLibraryItem['category'][] = ['分类任务', '回归任务', '图像任务', '序列任务', '语言模型']

const LIBRARY_LAYOUT_KEY = 'vdl.library-layout.v1'

function initialModuleLayout(): Record<string, ModuleType[]> {
  const base: Record<string, ModuleType[]> = Object.fromEntries(
    CATEGORIES.map((category) => [
      category,
      MODULE_DEFINITIONS.filter((module) => module.category === category).map((module) => module.type),
    ]),
  )
  try {
    const saved = JSON.parse(localStorage.getItem(LIBRARY_LAYOUT_KEY) ?? 'null') as
      | { moduleLayout?: Record<string, ModuleType[]>; libraryOrder?: string[] }
      | null
    if (saved?.moduleLayout) {
      for (const category of CATEGORIES) {
        const valid = (saved.moduleLayout[category] ?? []).filter((type) =>
          base[category]?.includes(type),
        )
        base[category] = [...valid, ...(base[category] ?? []).filter((type) => !valid.includes(type))]
      }
    }
  } catch {
    // Corrupt localStorage must not break the library.
  }
  return base
}

function initialDataLayout(): Record<string, DataLibraryItem[]> {
  const base: Record<string, DataLibraryItem[]> = Object.fromEntries(
    DATA_CATEGORIES.map((category) => [
      category,
      DATA_LIBRARY.filter((item) => item.category === category),
    ]),
  )
  try {
    const saved = JSON.parse(localStorage.getItem(LIBRARY_LAYOUT_KEY) ?? 'null') as
      | { dataOrder?: Record<string, string[]> }
      | null
    if (saved?.dataOrder) {
      for (const category of DATA_CATEGORIES) {
        const byId = new Map(base[category]?.map((item) => [item.id, item]))
        const ordered = (saved.dataOrder[category] ?? [])
          .map((id) => byId.get(id))
          .filter((item): item is DataLibraryItem => Boolean(item))
        const missing = (base[category] ?? []).filter((item) => !ordered.some((entry) => entry.id === item.id))
        base[category] = [...ordered, ...missing]
      }
    }
  } catch {
    // Ignore stale layouts.
  }
  return base
}

function initialLibraryOrder(): Array<'modules' | 'data'> {
  try {
    const saved = JSON.parse(localStorage.getItem(LIBRARY_LAYOUT_KEY) ?? 'null') as
      | { libraryOrder?: string[] }
      | null
    const order = (saved?.libraryOrder ?? []).filter(
      (item): item is 'modules' | 'data' => item === 'modules' || item === 'data',
    )
    if (order.length === 2 && order[0] !== order[1]) return order
  } catch {
    // Ignore.
  }
  return ['modules', 'data']
}

export function UnifiedSidebar({
  hasTransformer,
  expectedInputShape,
  dataMode,
  dataset,
  uploading,
  dataError,
  onAddModule,
  onUploadData,
  onLoadSample,
  onClearData,
  onShowData,
  customModels,
  customModelsLoading,
  onReuseCustomModel,
}: UnifiedSidebarProps) {
  const t = useText()
  const [query, setQuery] = useState('')
  const term = query.trim().toLowerCase()
  const matches = (value: string) => value.toLowerCase().includes(term)
  const csvInputRef = useRef<HTMLInputElement>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)
  const [modulesOpen, setModulesOpen] = useState(true)
  const [dataOpen, setDataOpen] = useState(true)
  const [openModuleCategories, setOpenModuleCategories] = useState<Record<string, boolean>>({
    基础: true,
    视觉: true,
    激活: true,
    训练配置: false,
    组合: true,
    Transformer: false,
    '我的封装': true,
  })
  const [openDataCategories, setOpenDataCategories] = useState<Record<string, boolean>>({
    '分类任务': true,
    '回归任务': true,
    '图像任务': true,
    '序列任务': true,
    '语言模型': true,
    本地上传: true,
    当前数据: true,
  })
  const [labelColumn, setLabelColumn] = useState<LabelColumn>('auto')
  const [imageLabel, setImageLabel] = useState('')
  const [moduleLayout, setModuleLayout] = useState<Record<string, ModuleType[]>>(initialModuleLayout)
  const [dataLayout, setDataLayout] = useState<Record<string, DataLibraryItem[]>>(initialDataLayout)
  const [libraryOrder, setLibraryOrder] = useState<Array<'modules' | 'data'>>(initialLibraryOrder)
  const [draggedRoot, setDraggedRoot] = useState<'modules' | 'data' | null>(null)
  const draggedRootRef = useRef<'modules' | 'data' | null>(null)

  useEffect(() => {
    localStorage.setItem(
      LIBRARY_LAYOUT_KEY,
      JSON.stringify({
        moduleLayout,
        dataOrder: Object.fromEntries(
          Object.entries(dataLayout).map(([category, items]) => [category, items.map((item) => item.id)]),
        ),
        libraryOrder,
      }),
    )
  }, [moduleLayout, dataLayout, libraryOrder])

  useEffect(() => {
    if (hasTransformer) setOpenModuleCategories((state) => ({ ...state, Transformer: true }))
  }, [hasTransformer])

  const toggleModuleCategory = (category: string) => {
    setOpenModuleCategories((current) => ({ ...current, [category]: !current[category] }))
  }
  const toggleDataCategory = (category: string) => {
    setOpenDataCategories((current) => ({ ...current, [category]: !current[category] }))
  }

  const readLibraryDrag = (event: React.DragEvent): LibraryDragPayload | null => {
    const raw = event.dataTransfer.getData('application/visual-dl-library-item')
    if (!raw) return null
    try {
      return JSON.parse(raw) as LibraryDragPayload
    } catch {
      return null
    }
  }

  const startLibraryDrag = (
    event: React.DragEvent,
    payload: LibraryDragPayload,
  ) => {
    event.dataTransfer.setData('application/visual-dl-library-item', JSON.stringify(payload))
    event.dataTransfer.effectAllowed = 'move'
  }

  const moveModule = (
    source: Extract<LibraryDragPayload, { kind: 'module' }>,
    targetCategory: string,
    targetType?: ModuleType,
  ) => {
    if (source.category === targetCategory && source.type === targetType) return
    setModuleLayout((current) => {
      const sourceItems = [...(current[source.category] ?? [])].filter((type) => type !== source.type)
      const targetItems = source.category === targetCategory
        ? sourceItems
        : [...(current[targetCategory] ?? [])]
      const targetIndex = targetType ? targetItems.indexOf(targetType) : targetItems.length
      targetItems.splice(targetIndex < 0 ? targetItems.length : targetIndex, 0, source.type)
      return { ...current, [source.category]: sourceItems, [targetCategory]: targetItems }
    })
  }

  const moveData = (
    source: Extract<LibraryDragPayload, { kind: 'data' }>,
    targetCategory: string,
    targetId?: string,
  ) => {
    if (source.category === targetCategory && source.id === targetId) return
    setDataLayout((current) => {
      const sourceItems = [...(current[source.category] ?? [])].filter((item) => item.id !== source.id)
      const moved = (current[source.category] ?? []).find((item) => item.id === source.id)
      if (!moved) return current
      const targetItems = source.category === targetCategory
        ? sourceItems
        : [...(current[targetCategory] ?? [])]
      const targetIndex = targetId ? targetItems.findIndex((item) => item.id === targetId) : targetItems.length
      targetItems.splice(targetIndex < 0 ? targetItems.length : targetIndex, 0, moved)
      return { ...current, [source.category]: sourceItems, [targetCategory]: targetItems }
    })
  }

  const handleItemDrop = (
    event: React.DragEvent,
    targetKind: 'module' | 'data',
    targetCategory: string,
    targetId?: string,
  ) => {
    event.preventDefault()
    event.stopPropagation()
    const source = readLibraryDrag(event)
    if (!source || source.kind !== targetKind) return
    if (source.kind === 'module') {
      moveModule(source, targetCategory, targetId as ModuleType | undefined)
    } else {
      moveData(source, targetCategory, targetId)
    }
  }

  const handleFolderDrop = (
    event: React.DragEvent,
    targetKind: 'module' | 'data',
    targetCategory: string,
  ) => {
    event.preventDefault()
    const source = readLibraryDrag(event)
    if (!source || source.kind !== targetKind) return
    if (source.kind === 'module') moveModule(source, targetCategory)
    else moveData(source, targetCategory)
  }

  const uploadFile = async (file: File | undefined, image: boolean) => {
    if (!file) return
    await onUploadData(file, image ? 'none' : labelColumn, image ? imageLabel : undefined)
    if (imageInputRef.current) imageInputRef.current.value = ''
    if (csvInputRef.current) csvInputRef.current.value = ''
  }

  return (
    <aside className="sidebar unified-sidebar" aria-label={t('资源库')}>
      <label className="resource-search">
        <Search />
        <input type="search" aria-label={t('查找资源')} value={query} placeholder={t('查找模块或数据')}
          onKeyDown={(event) => { if (event.key === 'Escape') setQuery('') }}
          onChange={(event) => { setQuery(event.target.value); setDataOpen(true); setModulesOpen(true) }} />
        {query ? <button onClick={() => setQuery('')} aria-label={t('清除搜索')}><X /></button> : <kbd>Ctrl K</kbd>}
      </label>

      <div
        className="library-scroll"
        onDragOverCapture={(event) => {
          const types = Array.from(event.dataTransfer.types)
          if (
            types.includes('application/visual-dl-library-root') ||
            types.includes('application/visual-dl-library-item')
          ) {
            event.preventDefault()
          }
        }}
        onDropCapture={(event) => {
          const rootSource = (event.dataTransfer.getData('application/visual-dl-library-root') || draggedRootRef.current) as
            | 'modules'
            | 'data'
            | ''
          if (rootSource === 'modules' || rootSource === 'data') {
            event.preventDefault()
            const targetElement = (event.target as HTMLElement).closest('[data-library]') as HTMLElement | null
            const target = targetElement?.dataset.library
            if ((target === 'modules' || target === 'data') && target !== rootSource) {
              setLibraryOrder(rootSource === 'modules' ? ['data', 'modules'] : ['modules', 'data'])
            }
            draggedRootRef.current = null
            setDraggedRoot(null)
            return
          }

          const source = readLibraryDrag(event)
          if (!source) return
          const targetElement = (event.target as HTMLElement).closest('[data-drop-kind]') as HTMLElement | null
          const targetKind = targetElement?.dataset.dropKind as 'module' | 'data' | undefined
          const targetCategory = targetElement?.dataset.dropCategory
          if (!targetKind || targetKind !== source.kind || !targetCategory) return
          event.preventDefault()
          event.stopPropagation()
          if (source.kind === 'module') {
            moveModule(source, targetCategory, targetElement?.dataset.dropId as ModuleType | undefined)
          } else {
            moveData(source, targetCategory, targetElement?.dataset.dropId)
          }
        }}
      >
        <section
          className={`library-root ${modulesOpen ? 'open' : ''}`}
          data-library="modules"
          style={{ order: libraryOrder.indexOf('modules') }}
          onDragOver={(event) => event.preventDefault()}

        >
          <div className="library-root-header" role="button" tabIndex={0} onKeyDown={(event) => { if (event.target === event.currentTarget && event.key === 'Enter') event.currentTarget.click() }} onClick={() => setModulesOpen((value) => !value)}>
            <span
              className="library-drag-grip"
              draggable
              title={t('拖动调整库顺序')}
              onClick={(event) => event.stopPropagation()}
              onDragStart={(event) => {
                event.stopPropagation()
                setDraggedRoot('modules')
                draggedRootRef.current = 'modules'
                event.dataTransfer.setData('application/visual-dl-library-root', 'modules')
                event.dataTransfer.effectAllowed = 'move'
              }}
              onDragEnd={() => { setDraggedRoot(null); draggedRootRef.current = null }}
            >⠿</span>
            <Blocks className="library-root-icon" />
            <span>
              <strong>{t('模块库')}</strong>
              <small>{MODULE_DEFINITIONS.length} {t('个模块')}</small>
            </span>
            <span className="tree-chevron">{modulesOpen ? '▾' : '▸'}</span>
          </div>
          {modulesOpen && (
            <div className="library-tree">
              {MODULE_CATEGORIES.map((category) => {
                const modules = (moduleLayout[category] ?? [])
                  .map((type) => MODULE_DEFINITIONS.find((item) => item.type === type))
                  .filter((item): item is NonNullable<typeof item> => Boolean(item))
                  .filter((m) => matches([m.label, m.displayName, t(m.displayName), t(category), category].join(' ')))
                if (!modules.length) return null
                const isOpen = Boolean(term) || openModuleCategories[category] !== false
                return (
                  <div className="tree-folder" key={category}>
                    <button
                      className="tree-folder-header"
                      data-drop-kind="module"
                      data-drop-category={category}
                      onClick={() => toggleModuleCategory(category)}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={(event) => handleFolderDrop(event, 'module', category)}
                    >
                      <span className="tree-chevron">{isOpen ? '▾' : '▸'}</span>
                      <span>{t(category)}</span>
                      <small>{modules.length}</small>
                    </button>
                    {isOpen && (
                      <div className="tree-children">
                        {modules.map((definition) => (
                          <button
                            key={definition.type}
                            className="palette-item compact"
                            data-drop-kind="module"
                            data-drop-category={category}
                            data-drop-id={definition.type}
                            draggable
                            onDragStart={(event) => {
                              event.dataTransfer.setData('application/visual-dl-module', definition.type)
                              startLibraryDrag(event, { kind: 'module', type: definition.type, category })
                            }}
                            onDragOver={(event) => event.preventDefault()}
                            onDrop={(event) => handleItemDrop(event, 'module', category, definition.type)}
                            onClick={() => onAddModule(definition.type)}
                            title={t(definition.description)}
                          >
                            <ModuleGlyph type={definition.type} />
                            <span className="palette-text">
                              <strong>{definition.label}</strong>
                              <small>{t(definition.displayName)}</small>
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}

              <div className="tree-folder" hidden={Boolean(term) && !customModels.some((m) => matches(m.name))}>
                <button className="tree-folder-header" onClick={() => toggleModuleCategory('我的封装')}>
                  <span className="tree-chevron">{openModuleCategories['我的封装'] !== false ? '▾' : '▸'}</span>
                  <span>{t('我的封装')}</span>
                  <small>{customModels.length}</small>
                </button>
                {(term || openModuleCategories['我的封装'] !== false) && (
                  <div className="tree-children">
                    {customModelsLoading && <div className="library-hint">{t('加载封装模型…')}</div>}
                    {!customModelsLoading && customModels.length === 0 && (
                      <div className="library-hint">{t('点击顶部“封装模型”保存第一张可复用模型图。')}</div>
                    )}
                    {customModels.filter((m) => matches(m.name)).map((model) => (
                      <button
                        className="custom-model-item"
                        key={model.id}
                        onClick={() => void onReuseCustomModel(model)}
                        title={model.description || model.name}
                      >
                        <Box />
                        <span>
                          <strong>{model.name}</strong>
                          <small>
                            {model.nodeCount} {t('节点')} · {model.parameterCount.toLocaleString()} {t('参数')}
                          </small>
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

        <section
          className={`library-root ${dataOpen ? 'open' : ''}`}
          data-library="data"
          style={{ order: libraryOrder.indexOf('data') }}
          onDragOver={(event) => event.preventDefault()}

        >
          <div className="library-root-header" role="button" tabIndex={0} onKeyDown={(event) => { if (event.target === event.currentTarget && event.key === 'Enter') event.currentTarget.click() }} onClick={() => setDataOpen((value) => !value)}>
            <span
              className="library-drag-grip"
              draggable
              title={t('拖动调整库顺序')}
              onClick={(event) => event.stopPropagation()}
              onDragStart={(event) => {
                event.stopPropagation()
                setDraggedRoot('data')
                draggedRootRef.current = 'data'
                event.dataTransfer.setData('application/visual-dl-library-root', 'data')
                event.dataTransfer.effectAllowed = 'move'
              }}
              onDragEnd={() => { setDraggedRoot(null); draggedRootRef.current = null }}
            >⠿</span>
            <Database className="library-root-icon" />
            <span>
              <strong>{t('数据库')}</strong>
              <small>{DATA_LIBRARY.length} {t('个示例')}</small>
            </span>
            <button className="quick-upload" title={t('上传本地数据')} aria-label={t('上传本地数据')} disabled={uploading || !expectedInputShape}
              onClick={(event) => {
                event.stopPropagation()
                setDataOpen(true)
                setOpenDataCategories((current) => ({ ...current, 本地上传: true }))
                requestAnimationFrame(() => (dataMode === 'image' ? imageInputRef : csvInputRef).current?.click())
              }}><Upload /></button>
            <span className="tree-chevron">{dataOpen ? '▾' : '▸'}</span>
          </div>

          {dataOpen && (
            <div className="library-tree">
              {DATA_CATEGORIES.map((category) => {
                const items = (dataLayout[category] ?? []).filter((item) => matches([item.name, t(item.name), item.sample.filename, t(category), category].join(' ')))
                if (term && !items.length) return null
                const isOpen = Boolean(term) || openDataCategories[category] !== false
                return (
                  <div className="tree-folder" key={category}>
                    <button
                      className="tree-folder-header"
                      data-drop-kind="data"
                      data-drop-category={category}
                      onClick={() => toggleDataCategory(category)}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={(event) => handleFolderDrop(event, 'data', category)}
                    >
                      <span className="tree-chevron">{isOpen ? '▾' : '▸'}</span>
                      <span>{t(category)}</span>
                      <small>{items.length}</small>
                    </button>
                    {isOpen && (
                      <div className="tree-children">
                        {items.map((item) => (
                          <button
                            className="data-library-item"
                            key={item.id}
                            data-drop-kind="data"
                            data-drop-category={category}
                            data-drop-id={item.id}
                            draggable
                            disabled={uploading}
                            onDragStart={(event) => startLibraryDrag(event, { kind: 'data', id: item.id, category })}
                            onDragOver={(event) => event.preventDefault()}
                            onDrop={(event) => handleItemDrop(event, 'data', category, item.id)}
                            onClick={() => void onLoadSample(item.sample)}
                            title={t(item.description)}
                          >
                            {item.category === '图像任务' ? <FileImage /> : <FileSpreadsheet />}
                            <span>
                              <strong>{t(item.name)}</strong>
                              <small>{t(item.description)}</small>
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}

              <div className="tree-folder" hidden={Boolean(term)}>
                <button className="tree-folder-header" onClick={() => toggleDataCategory('本地上传')}>
                  <span className="tree-chevron">{openDataCategories['本地上传'] !== false ? '▾' : '▸'}</span>
                  <span>{t('本地上传')}</span>
                  <small>{dataMode === 'image' ? t('图片') : 'CSV/NPY'}</small>
                </button>
                {openDataCategories['本地上传'] !== false && (
                  <div className="tree-children upload-children">
                    <div className="library-hint">
                      {t('模型期望')} <code>{expectedInputShape ? `[batch, ${expectedInputShape.join(', ')}]` : t('未配置')}</code>
                    </div>
                    {dataMode === 'tabular' ? (
                      <>
                        <label className="compact-field library-field">
                          <span>{t('标签列')}</span>
                          <select value={labelColumn} onChange={(event) => setLabelColumn(event.target.value as LabelColumn)}>
                            <option value="auto">{t('自动识别')}</option>
                            <option value="none">{t('无标签')}</option>
                            <option value="last">{t('最后一列')}</option>
                          </select>
                        </label>
                        <button
                          className="library-upload-button"
                          disabled={uploading || !expectedInputShape}
                          onClick={() => csvInputRef.current?.click()}
                        >
                          {uploading ? t('上传中…') : t('↑ 上传 CSV / NPY')}
                        </button>
                      </>
                    ) : (
                      <>
                        <label className="compact-field library-field">
                          <span>{t('图片标签')}</span>
                          <input value={imageLabel} onChange={(event) => setImageLabel(event.target.value)} placeholder={t('可选')} />
                        </label>
                        <button
                          className="library-upload-button"
                          disabled={uploading || !expectedInputShape}
                          onClick={() => imageInputRef.current?.click()}
                        >
                          {uploading ? t('上传中…') : t('↑ 上传图片')}
                        </button>
                      </>
                    )}
                    <input
                      ref={csvInputRef}
                      className="hidden-file-input"
                      type="file"
                      accept=".csv,.npy"
                      onChange={(event) => void uploadFile(event.target.files?.[0], false)}
                    />
                    <input
                      ref={imageInputRef}
                      className="hidden-file-input"
                      type="file"
                      accept=".png,.jpg,.jpeg,.webp,.bmp,image/png,image/jpeg,image/webp"
                      onChange={(event) => void uploadFile(event.target.files?.[0], true)}
                    />
                    {dataError && <div className="library-error">{t(dataError)}</div>}
                  </div>
                )}
              </div>

              <div className="tree-folder" hidden={Boolean(term)}>
                <button className="tree-folder-header" onClick={() => toggleDataCategory('当前数据')}>
                  <span className="tree-chevron">{openDataCategories['当前数据'] !== false ? '▾' : '▸'}</span>
                  <span>{t('当前数据')}</span>
                  <small>{dataset ? t('已加载') : t('空')}</small>
                </button>
                {openDataCategories['当前数据'] !== false && (
                  <div className="tree-children">
                    {dataset ? (
                      <div className="current-data-item">
                        <div>
                          <strong>{dataset.filename}</strong>
                          <span>[{dataset.dataShape.join(', ')}] · {dataset.batchSize} {t('条')}</span>
                        </div>
                        <div className="current-data-actions">
                          <button className="text-button" onClick={onShowData}>{t('查看')}</button>
                          <button className="text-button danger" onClick={onClearData}>{t('移除')}</button>
                        </div>
                      </div>
                    ) : (
                      <div className="library-hint">{t('数据库为空。选择示例或上传文件。')}</div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>

      {term && <div className="search-empty">{t('没有匹配的资源')}</div>}
    </aside>
  )
}
