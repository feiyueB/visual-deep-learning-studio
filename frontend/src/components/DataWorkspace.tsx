import type { DatasetInfo } from '../types'
import type { SampleDefinition } from '../lib/templates'

interface DataWorkspaceProps {
  dataset: DatasetInfo | null
  expectedInputShape: number[] | null
  dataMode: 'tabular' | 'image'
  sample: SampleDefinition | null
  uploading: boolean
  error: string | null
  onLoadSample: () => Promise<void>
  onClear: () => void
}

export function DataWorkspace({
  dataset,
  expectedInputShape,
  dataMode,
  sample,
  uploading,
  error,
  onLoadSample,
  onClear,
}: DataWorkspaceProps) {
  if (!dataset) {
    return (
      <div className="data-workspace empty">
        <div className="data-empty-illustration">⌁</div>
        <h2>当前标签页还没有数据</h2>
        <p>
          在左侧“数据库”中上传 {dataMode === 'image' ? '图片' : 'CSV/NPY'}，或选择一个真实示例数据集。
          数据会绑定到当前标签页，不影响其他标签页的模型。
        </p>
        {sample && (
          <button className="primary-button" disabled={uploading} onClick={() => void onLoadSample()}>
            {uploading ? '加载中…' : '加载当前模型示例数据'}
          </button>
        )}
        {error && <div className="inline-message error">{error}</div>}
      </div>
    )
  }

  const compatible = expectedInputShape
    ? dataset.sampleShape.length === expectedInputShape.length &&
      dataset.sampleShape.every((value, index) => value === expectedInputShape[index])
    : false

  return (
    <div className="data-workspace">
      <div className="data-workspace-header">
        <div>
          <span className="eyebrow">DATA PREVIEW</span>
          <h2>{dataset.filename}</h2>
          <p>{dataset.sourceType.toUpperCase()} · {dataset.dtype} · 与模型 {compatible ? '形状兼容' : '形状不兼容'}</p>
        </div>
        <div className="data-workspace-actions">
          <span className={`data-state-badge ${compatible ? 'imported' : 'bad'}`}>
            {compatible ? '可用于 Run' : '请检查 Input 形状'}
          </span>
          <button className="secondary-button small" onClick={onClear}>移除数据</button>
        </div>
      </div>

      <div className="data-stat-grid">
        <DataStat label="数据形状" value={`[${dataset.dataShape.join(', ')}]`} />
        <DataStat label="单样本形状" value={`[${dataset.sampleShape.join(', ')}]`} />
        <DataStat label="样本数量 / Batch" value={String(dataset.batchSize)} />
        <DataStat label="标签数量" value={dataset.labelCount ? `${dataset.labelCount} 个` : '无标签'} />
      </div>

      {dataset.imagePreviewDataUrl ? (
        <div className="data-image-view">
          <div className="large-image-frame">
            <img src={dataset.imagePreviewDataUrl} alt="数据图片预览" />
          </div>
          <div className="data-image-meta">
            <h3>图像输入</h3>
            <p>
              Conv2D 会使用 Input 节点期望的通道数、高度和宽度。图片已归一化到 0–1，
              当前模型期望输入形状：
              <code>{expectedInputShape ? `[batch, ${expectedInputShape.join(', ')}]` : '未配置'}</code>
            </p>
            {dataset.labelsPreview.length > 0 && (
              <div className="label-preview">
                <span>真实标签</span>
                {dataset.labelsPreview.map((label, index) => (
                  <code key={`${label}-${index}`}>{String(label)}</code>
                ))}
              </div>
            )}
            <div className="data-mini-stats">
              min <code>{dataset.stats?.min}</code>
              max <code>{dataset.stats?.max}</code>
              mean <code>{dataset.stats?.mean}</code>
            </div>
          </div>
        </div>
      ) : (
        <div className="data-table-panel">
          <div className="data-table-toolbar">
            <div>
              <h3>数据表格</h3>
              <span>显示前 10 行；完整 batch 会参与真实 PyTorch 运算。</span>
            </div>
            {dataset.labelName && <span className="label-chip">标签列：{dataset.labelName}</span>}
          </div>
          <div className="data-table-scroll">
            <table className="data-preview-table large">
              <thead>
                <tr>
                  <th>#</th>
                  {dataset.columns.map((column) => <th key={column}>{column}</th>)}
                  {dataset.labelName && <th>{dataset.labelName}</th>}
                </tr>
              </thead>
              <tbody>
                {dataset.previewRows.map((row, rowIndex) => (
                  <tr key={rowIndex}>
                    <td>{rowIndex + 1}</td>
                    {row.map((value, valueIndex) => <td key={valueIndex}>{value}</td>)}
                    {dataset.labelName && <td>{dataset.labelsPreview[rowIndex] ?? '—'}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {dataset.labelsPreview.length > 0 && (
            <div className="label-preview">
              <span>标签预览</span>
              {dataset.labelsPreview.map((label, index) => (
                <code key={`${label}-${index}`}>{String(label)}</code>
              ))}
            </div>
          )}
          <div className="data-mini-stats">
            min <code>{dataset.stats?.min}</code>
            max <code>{dataset.stats?.max}</code>
            mean <code>{dataset.stats?.mean}</code>
          </div>
        </div>
      )}

      {!compatible && (
        <div className="inline-message error">
          当前数据单样本形状为 [{dataset.sampleShape.join(', ')}]，模型期望为{' '}
          [{expectedInputShape?.join(', ') ?? '—'}]。请重新上传匹配数据，或修改 Input 节点。
        </div>
      )}
      {error && <div className="inline-message error">{error}</div>}
    </div>
  )
}

function DataStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="data-stat">
      <span>{label}</span>
      <code>{value}</code>
    </div>
  )
}
