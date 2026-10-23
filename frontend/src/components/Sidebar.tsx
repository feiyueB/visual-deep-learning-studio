import { CATEGORIES, MODULE_DEFINITIONS } from '../lib/modules'
import type { ModuleType } from '../types'

interface SidebarProps {
  onAddModule: (type: ModuleType) => void
}

export function Sidebar({ onAddModule }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-heading">
        <span className="eyebrow">MODULE LIBRARY</span>
        <h2>模块库</h2>
        <p>拖入画布，或点一下快速添加</p>
      </div>

      <div className="module-list">
        {CATEGORIES.map((category) => {
          const modules = MODULE_DEFINITIONS.filter((item) => item.category === category)
          if (!modules.length) return null
          return (
            <section key={category} className="module-group">
              <h3>{category}</h3>
              {modules.map((definition) => (
                <button
                  key={definition.type}
                  className="palette-item"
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
                  <span className="palette-grip">⠿</span>
                </button>
              ))}
            </section>
          )
        })}
      </div>

      <div className="sidebar-footnote">
        <strong>操作提示</strong>
        <span>拖拽节点 · 拖动端口连线 · Delete 删除选中项</span>
      </div>
    </aside>
  )
}
