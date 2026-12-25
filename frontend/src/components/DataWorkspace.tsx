import { useText } from '../lib/i18n'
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
  const t = useText()
  if (!dataset) {
    return (
      <div className="data-workspace empty">
        <div className="data-empty-illustration">⌁</div>
        <h2>{t('当前标签页还没有数据')}</h2>
        <p>
          {t('在左侧数据库上传文件或加载示例，数据仅用于当前标签页。', 'Upload a file or choose a sample in Datasets. Only this tab will use it.')}
        </p>
        {sample && (
          <button className="primary-button" disabled={uploading} onClick={() => void onLoadSample()}>
            {uploading ? t('加载中…') : t('加载当前模型示例数据')}
          </button>
        )}
        {error && <div className="inline-message error">{t(error)}</div>}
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
          <p>{dataset.sourceType.toUpperCase()} · {dataset.dtype} · {compatible ? t('形状兼容') : t('形状不兼容')}</p>
        </div>
        <div className="data-workspace-actions">
          <span className={`data-state-badge ${compatible ? 'imported' : 'bad'}`}>
            {compatible ? t('可用于 Run') : t('请检查 Input 形状')}
          </span>
          <button className="secondary-button small" onClick={onClear}>{t('移除数据')}</button>
        </div>
      </div>

      <div className="data-stat-grid">
        <DataStat label={t('数据形状')} value={`[${dataset.dataShape.join(', ')}]`} />
        <DataStat label={t('单样本形状')} value={`[${dataset.sampleShape.join(', ')}]`} />
        <DataStat label={t('样本数量 / Batch')} value={String(dataset.batchSize)} />
        <DataStat label={t('标签数量')} value={dataset.labelCount ? String(dataset.labelCount) : t('无标签')} />
      </div>

      {dataset.imagePreviewDataUrl ? (
        <div className="data-image-view">
          <div className="large-image-frame">
            <img src={dataset.imagePreviewDataUrl} alt={t('数据图片预览')} />
          </div>
          <div className="data-image-meta">
            <h3>{t('图像输入')}</h3>
            <p>
              {t('图片已归一化到 0–1，模型期望输入形状为', 'Image values are scaled to 0–1. Expected input shape')}{' '}
              <code>{expectedInputShape ? `[batch, ${expectedInputShape.join(', ')}]` : t('未配置')}</code>
            </p>
            {dataset.labelsPreview.length > 0 && (
              <div className="label-preview">
                <span>{t('真实标签')}</span>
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
              <h3>{t('数据表格')}</h3>
              <span>{t('显示前 10 行；完整 batch 会参与真实 PyTorch 运算。')}</span>
            </div>
            {dataset.labelName && <span className="label-chip">{t('标签列')} · {dataset.labelName}</span>}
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
              <span>{t('标签预览')}</span>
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
          {t('单样本形状')} [{dataset.sampleShape.join(', ')}] · {t('模型期望')} [{expectedInputShape?.join(', ') ?? '—'}] · {t('请检查 Input 形状')}
        </div>
      )}
      {error && <div className="inline-message error">{t(error)}</div>}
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
