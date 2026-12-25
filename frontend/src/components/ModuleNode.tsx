import { useText } from '../lib/i18n'
import { ModuleGlyph } from './ModuleGlyph'
import type { CSSProperties } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { MODULE_BY_TYPE, formatShape, paramSummary } from '../lib/modules'
import type { StudioNode } from '../types'

export function ModuleNode({ data, selected }: NodeProps<StudioNode>) {
  const t = useText()
  const definition = MODULE_BY_TYPE[data.moduleType]
  const inference = data.inference
  const status = inference?.status ?? 'unknown'
  const style = { '--module-color': definition.color } as CSSProperties
  const isAdd = data.moduleType === 'add'
  const isDecoder = data.moduleType === 'decoder'
  const isConfig = data.moduleType === 'loss' || data.moduleType === 'optimizer'
  const hasInput = !isConfig && data.moduleType !== 'input'
  const hasOutput = !isConfig && data.moduleType !== 'output'

  return (
    <div
      className={`module-node ${selected ? 'is-selected' : ''} status-${status}`}
      style={style}
    >
      {hasInput && !isAdd && !isDecoder && (
        <Handle type="target" position={Position.Left} id="in" className="node-handle target-handle" />
      )}
      {isDecoder && (
        <>
          <Handle type="target" position={Position.Left} id="tgt" className="node-handle target-handle" style={{ top: '38%' }} />
          <Handle type="target" position={Position.Left} id="memory" className="node-handle target-handle" style={{ top: '70%' }} />
          <span className="port-chip port-a">tgt</span>
          <span className="port-chip port-b">mem</span>
        </>
      )}
      {isAdd && (
        <>
          <Handle
            type="target"
            position={Position.Left}
            id="a"
            className="node-handle target-handle"
            style={{ top: '38%' }}
          />
          <Handle
            type="target"
            position={Position.Left}
            id="b"
            className="node-handle target-handle"
            style={{ top: '70%' }}
          />
          <span className="port-chip port-a">a</span>
          <span className="port-chip port-b">b</span>
        </>
      )}
      {hasOutput && (
        <Handle type="source" position={Position.Right} id="out" className="node-handle source-handle" />
      )}

      <div className="module-node-header">
        <ModuleGlyph type={data.moduleType} />
        <strong>{data.label || definition.label}</strong>
        <span className={`node-status-dot ${status}`} title={t(statusLabel(status))} />
      </div>
      <div className="module-node-body">
        <div className="node-summary">{t(paramSummary(data.moduleType, data.params))}</div>
        <div className="shape-row">
          {isConfig ? t('训练配置') : <>
            <span>{hasOutput ? t('输出') : t('输入')}</span>
            <code>{formatShape(hasOutput ? inference?.outputShape : inference?.inputShapes?.[0])}</code>
          </>}
        </div>
        {inference?.error && <div className="node-error">{t(inference.error)}</div>}
      </div>
    </div>
  )
}

function statusLabel(status: string): string {
  if (status === 'ok') return '形状校验通过'
  if (status === 'error') return '节点有错误'
  return '等待校验'
}
