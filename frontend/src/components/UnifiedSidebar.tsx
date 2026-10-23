import { useRef, useState } from 'react'
import { MODULE_DEFINITIONS } from '../lib/modules'
import { DATA_LIBRARY, type DataLibraryItem, type SampleDefinition } from '../lib/templates'
import type { DatasetInfo, ModuleType } from '../types'

type LabelColumn = 'auto' | 'none' | 'last'

interface UnifiedSidebarProps {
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
}

const MODULE_CATEGORIES = ['基础', '视觉', '组合']
const DATA_CATEGORIES: DataLibraryItem['category'][] = ['分类任务', '回归任务', '图像任务']

export function UnifiedSidebar({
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
}: UnifiedSidebarProps) {
  const csvInputRef = useRef<HTMLInputElement>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)
  const [modulesOpen, setModulesOpen] = useState(true)
  const [dataOpen, setDataOpen] = useState(true)
  const [openModuleCategories, setOpenModuleCategories] = useState<Record<string, boolean>>({
    基础: true,
    视觉: true,
    组合: true,
  })
  const [openDataCategories, setOpenDataCategories] = useState<Record<string, boolean>>({
    '分类任务': true,
    '回归任务': true,
    '图像任务': true,
    本地上传: true,
    当前数据: true,
  })
  const [labelColumn, setLabelColumn] = useState<LabelColumn>('auto')
  const [imageLabel, setImageLabel] = useState('')

  const toggleModuleCategory = (category: string) => {
    setOpenModuleCategories((current) => ({ ...current, [category]: !current[category] }))
  }
  const toggleDataCategory = (category: string) => {
    setOpenDataCategories((current) => ({ ...current, [category]: !current[category] }))
  }

  const uploadFile = async (file: File | undefined, image: boolean) => {
    if (!file) return
    await onUploadData(file, image ? 'none' : labelColumn, image ? imageLabel : undefined)
    if (imageInputRef.current) imageInputRef.current.value = ''
    if (csvInputRef.current) csvInputRef.current.value = ''
  }

  return (
    <aside className="sidebar unified-sidebar">
      <div className="sidebar-heading">
        <span className="eyebrow">WORKSPACE LIBRARIES</span>
        <h2>资源库</h2>
        <p>模块和真实数据放在同一列</p>
      </div>

      <div className="library-scroll">
        <section className={`library-root ${modulesOpen ? 'open' : ''}`}>
          <button className="library-root-header" onClick={() => setModulesOpen((value) => !value)}>
            <span className="library-root-icon modules">M</span>
            <span>
              <strong>模块库</strong>
              <small>{MODULE_DEFINITIONS.length} 个模块</small>
            </span>
            <span className="tree-chevron">{modulesOpen ? '▾' : '▸'}</span>
          </button>
          {modulesOpen && (
            <div className="library-tree">
              {MODULE_CATEGORIES.map((category) => {
                const modules = MODULE_DEFINITIONS.filter((item) => item.category === category)
                if (!modules.length) return null
                const isOpen = openModuleCategories[category] !== false
                return (
                  <div className="tree-folder" key={category}>
                    <button className="tree-folder-header" onClick={() => toggleModuleCategory(category)}>
                      <span className="tree-chevron">{isOpen ? '▾' : '▸'}</span>
                      <span>{category}</span>
                      <small>{modules.length}</small>
                    </button>
                    {isOpen && (
                      <div className="tree-children">
                        {modules.map((definition) => (
                          <button
                            key={definition.type}
                            className="palette-item compact"
                            draggable
                            onDragStart={(event) => {
                              event.dataTransfer.setData('application/visual-dl-module', definition.type)
                              event.dataTransfer.effectAllowed = 'move'
                            }}
                            onClick={() => onAddModule(definition.type)}
                            title={definition.description}
                          >
                            <span
                              className="palette-icon"
                              style={{ backgroundColor: `${definition.color}22`, color: definition.color }}
                            >
                              {definition.icon}
                            </span>
                            <span className="palette-text">
                              <strong>{definition.label}</strong>
                              <small>{definition.displayName}</small>
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </section>

        <section className={`library-root ${dataOpen ? 'open' : ''}`}>
          <button className="library-root-header" onClick={() => setDataOpen((value) => !value)}>
            <span className="library-root-icon data">D</span>
            <span>
              <strong>数据库</strong>
              <small>示例与上传数据</small>
            </span>
            <span className="tree-chevron">{dataOpen ? '▾' : '▸'}</span>
          </button>

          {dataOpen && (
            <div className="library-tree">
              {DATA_CATEGORIES.map((category) => {
                const items = DATA_LIBRARY.filter((item) => item.category === category)
                const isOpen = openDataCategories[category] !== false
                return (
                  <div className="tree-folder" key={category}>
                    <button className="tree-folder-header" onClick={() => toggleDataCategory(category)}>
                      <span className="tree-chevron">{isOpen ? '▾' : '▸'}</span>
                      <span>{category}</span>
                      <small>{items.length}</small>
                    </button>
                    {isOpen && (
                      <div className="tree-children">
                        {items.map((item) => (
                          <button
                            className="data-library-item"
                            key={item.id}
                            disabled={uploading}
                            onClick={() => void onLoadSample(item.sample)}
                            title={item.description}
                          >
                            <span className={`data-file-icon ${item.category === '图像任务' ? 'image' : 'table'}`}>
                              {item.category === '图像任务' ? 'IMG' : 'CSV'}
                            </span>
                            <span>
                              <strong>{item.name}</strong>
                              <small>{item.description}</small>
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}

              <div className="tree-folder">
                <button className="tree-folder-header" onClick={() => toggleDataCategory('本地上传')}>
                  <span className="tree-chevron">{openDataCategories['本地上传'] !== false ? '▾' : '▸'}</span>
                  <span>本地上传</span>
                  <small>{dataMode === 'image' ? '图片' : 'CSV/NPY'}</small>
                </button>
                {openDataCategories['本地上传'] !== false && (
                  <div className="tree-children upload-children">
                    <div className="library-hint">
                      模型期望 <code>{expectedInputShape ? `[batch, ${expectedInputShape.join(', ')}]` : '未配置'}</code>
                    </div>
                    {dataMode === 'tabular' ? (
                      <>
                        <label className="compact-field library-field">
                          <span>标签列</span>
                          <select value={labelColumn} onChange={(event) => setLabelColumn(event.target.value as LabelColumn)}>
                            <option value="auto">自动识别</option>
                            <option value="none">无标签</option>
                            <option value="last">最后一列</option>
                          </select>
                        </label>
                        <button
                          className="library-upload-button"
                          disabled={uploading || !expectedInputShape}
                          onClick={() => csvInputRef.current?.click()}
                        >
                          {uploading ? '上传中…' : '↑ 上传 CSV / NPY'}
                        </button>
                      </>
                    ) : (
                      <>
                        <label className="compact-field library-field">
                          <span>图片标签</span>
                          <input value={imageLabel} onChange={(event) => setImageLabel(event.target.value)} placeholder="可选" />
                        </label>
                        <button
                          className="library-upload-button"
                          disabled={uploading || !expectedInputShape}
                          onClick={() => imageInputRef.current?.click()}
                        >
                          {uploading ? '上传中…' : '↑ 上传图片'}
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
                    {dataError && <div className="library-error">{dataError}</div>}
                  </div>
                )}
              </div>

              <div className="tree-folder">
                <button className="tree-folder-header" onClick={() => toggleDataCategory('当前数据')}>
                  <span className="tree-chevron">{openDataCategories['当前数据'] !== false ? '▾' : '▸'}</span>
                  <span>当前数据</span>
                  <small>{dataset ? '已加载' : '空'}</small>
                </button>
                {openDataCategories['当前数据'] !== false && (
                  <div className="tree-children">
                    {dataset ? (
                      <div className="current-data-item">
                        <div>
                          <strong>{dataset.filename}</strong>
                          <span>[{dataset.dataShape.join(', ')}] · {dataset.batchSize} 条</span>
                        </div>
                        <div className="current-data-actions">
                          <button className="text-button" onClick={onShowData}>查看</button>
                          <button className="text-button danger" onClick={onClearData}>移除</button>
                        </div>
                      </div>
                    ) : (
                      <div className="library-hint">数据库为空。选择示例或上传文件。</div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>

      <div className="sidebar-footnote">
        <strong>操作提示</strong>
        <span>拖拽模块到画布 · 点击数据加载到当前标签页 · 每个标签页独立保存状态</span>
      </div>
    </aside>
  )
}
