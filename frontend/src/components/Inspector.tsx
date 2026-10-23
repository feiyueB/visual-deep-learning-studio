import type { ModuleDefinition, ParamSpec, StudioEdge, StudioNode } from '../types'
import { formatShape } from '../lib/modules'

interface InspectorProps {
  node: StudioNode | null
  edge: StudioEdge | null
  definition: ModuleDefinition | null
  onChangeParam: (name: string, value: string | number) => void
  onDelete: () => void
}

export function Inspector({ node, edge, definition, onChangeParam, onDelete }: InspectorProps) {
  if (edge) {
    return (
      <section className="inspector panel">
        <div className="panel-heading">
          <span className="eyebrow">CONNECTION</span>
          <h2>连线详情</h2>
        </div>
        <div className="inspector-body">
          <div className="edge-route">
            <code>{edge.source}</code>
            <span>→</span>
            <code>{edge.target}</code>
          </div>
          <div className="detail-row">
            <span>目标端口</span>
            <code>{edge.targetHandle ?? 'in'}</code>
          </div>
          <div className={`inline-message ${edge.data?.inference?.valid === false ? 'error' : 'success'}`}>
            {edge.data?.inference?.valid === false
              ? edge.data.inference.error
              : '这条连线当前合法。'}
          </div>
          <button className="danger-button full-width" onClick={onDelete}>
            删除这条连线
          </button>
        </div>
      </section>
    )
  }

  if (!node || !definition) {
    return (
      <section className="inspector panel inspector-empty">
        <div className="empty-orbit">⌁</div>
        <h2>选择一个节点</h2>
        <p>点击画布中的节点查看参数、Tensor 形状和校验结果。</p>
        <div className="mini-tip">
          <strong>新手建议</strong>
          <span>从 “Linear 分类网络” 示例开始，再点击 Run。</span>
        </div>
      </section>
    )
  }

  const inference = node.data.inference
  return (
    <section className="inspector panel">
      <div className="panel-heading inspector-title">
        <div>
          <span className="eyebrow">NODE CONFIG</span>
          <h2>{definition.label} 参数</h2>
        </div>
        <span className={`status-pill ${inference?.status ?? 'unknown'}`}>
          {inference?.status === 'ok' ? '合法' : inference?.status === 'error' ? '有错误' : '待校验'}
        </span>
      </div>

      <div className="inspector-body">
        <p className="module-description">{definition.description}</p>

        {definition.params.length === 0 ? (
          <div className="no-params">这个模块没有可配置参数。</div>
        ) : (
          <div className="param-form">
            {definition.params.map((param) => (
              <ParamField
                key={param.name}
                param={param}
                value={node.data.params[param.name]}
                onChange={(value) => onChangeParam(param.name, value)}
              />
            ))}
          </div>
        )}

        <div className="shape-card">
          <div className="shape-card-title">Tensor 形状</div>
          {inference?.inputShapes?.length ? (
            inference.inputShapes.map((shape, index) => (
              <div className="detail-row" key={`${shape.join('-')}-${index}`}>
                <span>{definition.type === 'add' ? `输入 ${String.fromCharCode(97 + index)}` : '输入'}</span>
                <code>{formatShape(shape)}</code>
              </div>
            ))
          ) : (
            <div className="detail-row">
              <span>输入</span>
              <code>{definition.type === 'input' ? '运行时 batch=1' : '—'}</code>
            </div>
          )}
          <div className="detail-row highlight-row">
            <span>输出</span>
            <code>{formatShape(inference?.outputShape)}</code>
          </div>
          {inference?.parameterCount ? (
            <div className="detail-row">
              <span>本层参数量</span>
              <code>{inference.parameterCount.toLocaleString()}</code>
            </div>
          ) : null}
        </div>

        {inference?.error ? (
          <div className="inline-message error">
            <strong>校验错误</strong>
            <span>{inference.error}</span>
          </div>
        ) : inference?.valid ? (
          <div className="inline-message success">形状推断通过，可以接入计算图。</div>
        ) : null}

        <button className="danger-button full-width" onClick={onDelete}>
          删除这个节点
        </button>
      </div>
    </section>
  )
}

function ParamField({
  param,
  value,
  onChange,
}: {
  param: ParamSpec
  value: string | number | undefined
  onChange: (value: string | number) => void
}) {
  return (
    <label className="param-field">
      <span className="param-label">
        {param.label}
        <code>{param.name}</code>
      </span>
      {param.type === 'select' ? (
        <select
          value={String(value ?? param.default)}
          onChange={(event) => onChange(event.target.value)}
        >
          {param.options?.map((option) => (
            <option key={option.value} value={option.value}>{option.label}</option>
          ))}
        </select>
      ) : param.type === 'string' ? (
        <input
          type="text"
          value={value ?? ''}
          placeholder={param.placeholder}
          onChange={(event) => onChange(event.target.value)}
        />
      ) : (
        <input
          type="number"
          value={value ?? ''}
          min={param.min}
          max={param.max}
          step="any"
          onChange={(event) => {
            const raw = event.target.value
            onChange(raw === '' ? '' : Number(raw))
          }}
        />
      )}
      {param.help && <small>{param.help}</small>}
    </label>
  )
}
