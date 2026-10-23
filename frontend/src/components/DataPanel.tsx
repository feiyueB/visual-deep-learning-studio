import { useEffect, useRef, useState } from 'react'
import type { DatasetInfo } from '../types'
import type { SampleDefinition } from '../lib/templates'

type LabelColumn = 'auto' | 'none' | 'last'

interface DataPanelProps {
  expectedInputShape: number[] | null
  dataMode: 'tabular' | 'image'
  dataset: DatasetInfo | null
  sample: SampleDefinition | null
  uploading: boolean
  error: string | null
  compatible: boolean
  onUpload: (file: File, labelColumn: LabelColumn, sampleLabel?: string) => Promise<void>
  onLoadSample: () => Promise<void>
  onClear: () => void
}

export function DataPanel({
  expectedInputShape,
  dataMode,
  dataset,
  sample,
  uploading,
  error,
  compatible,
  onUpload,
  onLoadSample,
  onClear,
}: DataPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [labelColumn, setLabelColumn] = useState<LabelColumn>('auto')
  const [imageLabel, setImageLabel] = useState('')

  useEffect(() => {
    if (sample?.sampleLabel) setImageLabel(sample.sampleLabel)
  }, [sample])

  const chooseFile = async (file: File | undefined) => {
    if (!file) return
    await onUpload(file, labelColumn, dataMode === 'image' ? imageLabel : undefined)
    if (inputRef.current) inputRef.current.value = ''
  }

  const accept = dataMode === 'image'
    ? '.png,.jpg,.jpeg,.webp,.bmp,image/png,image/jpeg,image/webp'
    : '.csv,.npy'

  return (
    <section className="data-panel panel">
      <div className="panel-heading data-heading">
        <div>
          <span className="eyebrow">INPUT DATA</span>
          <h2>数据</h2>
        </div>
        <span className={`data-state-badge ${dataset ? (compatible ? 'imported' : 'bad') : 'random'}`}>
          {dataset ? (compatible ? '导入数据' : '形状不匹配') : '随机示例'}
        </span>
      </div>

      <div className="data-panel-body">
        <div className="data-mode-line">
          <span className={`mode-chip ${dataMode}`}>{dataMode === 'image' ? '图像输入' : '表格 / 数组输入'}</span>
          <span>
            模型期望：<code>{expectedInputShape ? `[batch, ${expectedInputShape.join(', ')}]` : '未配置'}</code>
          </span>
        </div>

        {dataMode === 'tabular' && (
          <label className="compact-field">
            <span>CSV 标签列</span>
            <select value={labelColumn} onChange={(event) => setLabelColumn(event.target.value as LabelColumn)}>
              <option value="auto">自动识别</option>
              <option value="none">无标签，全部是特征</option>
              <option value="last">最后一列是标签</option>
            </select>
          </label>
        )}

        {dataMode === 'image' && (
          <label className="compact-field">
            <span>真实标签（可选）</span>
            <input
              value={imageLabel}
              onChange={(event) => setImageLabel(event.target.value)}
              placeholder="例如：7"
            />
          </label>
        )}

        <div className="data-buttons">
          <button
            className="primary-button data-upload-button"
            disabled={uploading || !expectedInputShape}
            onClick={() => inputRef.current?.click()}
          >
            {uploading ? <span className="spinner small" /> : <span className="upload-icon">↑</span>}
            {dataMode === 'image' ? '上传图片' : '上传 .csv / .npy'}
          </button>
          {sample && (
            <button className="secondary-button" disabled={uploading} onClick={() => void onLoadSample()}>
              加载示例数据
            </button>
          )}
          <input
            ref={inputRef}
            className="hidden-file-input"
            type="file"
            accept={accept}
            onChange={(event) => void chooseFile(event.target.files?.[0])}
          />
        </div>

        {sample && !dataset && (
          <div className="sample-hint">
            <strong>{sample.description}</strong>
            <span>{sample.filename}</span>
          </div>
        )}

        {error && <div className="inline-message error">{error}</div>}
        {dataset && !compatible && (
          <div className="inline-message error">
            上传数据的单样本形状是 {JSON.stringify(dataset.sampleShape)}，与当前模型期望的{' '}
            {JSON.stringify(expectedInputShape)} 不一致。请重新上传或修改 Input 节点。
          </div>
        )}

        {dataset ? (
          <div className="dataset-card">
            <div className="dataset-card-head">
              <div>
                <strong>{dataset.filename}</strong>
                <span>{dataset.sourceType.toUpperCase()} · {dataset.dtype}</span>
              </div>
              <button className="text-button" onClick={onClear}>移除</button>
            </div>

            <div className="dataset-shapes">
              <div>
                <span>数据形状</span>
                <code>[{dataset.dataShape.join(', ')}]</code>
              </div>
              <div>
                <span>单样本</span>
                <code>[{dataset.sampleShape.join(', ')}]</code>
              </div>
              <div>
                <span>Batch</span>
                <code>{dataset.batchSize}</code>
              </div>
              <div>
                <span>标签</span>
                <code>{dataset.labelCount ? `${dataset.labelCount} 个` : '无'}</code>
              </div>
            </div>

            {dataset.imagePreviewDataUrl ? (
              <div className="image-preview-wrap">
                <img src={dataset.imagePreviewDataUrl} alt="上传图片预览" />
                <div>
                  <strong>图像预览</strong>
                  <span>模型输入会按 Input 节点形状缩放和归一化。</span>
                </div>
              </div>
            ) : (
              <div className="data-table-wrap">
                <div className="data-table-title">
                  <span>数值预览</span>
                  <small>前 {Math.min(dataset.previewRows.length, 3)} 行 · 最多 8 列</small>
                </div>
                <table className="data-preview-table">
                  <thead>
                    <tr>
                      {dataset.columns.slice(0, 8).map((column) => <th key={column}>{column}</th>)}
                      {dataset.labelName && <th>{dataset.labelName}</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.previewRows.slice(0, 3).map((row, rowIndex) => (
                      <tr key={rowIndex}>
                        {row.map((value, valueIndex) => <td key={valueIndex}>{value}</td>)}
                        {dataset.labelName && (
                          <td>{dataset.labelsPreview[rowIndex] ?? '—'}</td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {dataset.labelsPreview.length > 0 && (
              <div className="label-preview">
                <span>标签预览</span>
                {dataset.labelsPreview.slice(0, 5).map((label, index) => (
                  <code key={`${label}-${index}`}>{String(label)}</code>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="data-empty">
            <div className="data-empty-icon">⌁</div>
            <strong>尚未导入数据</strong>
            <span>
              {dataMode === 'image'
                ? '上传一张图片后，Run 会使用真实图像而不是随机 Tensor。'
                : '上传 CSV/NPY 后，Run 会使用真实样本和 batch。'}
            </span>
          </div>
        )}
      </div>
    </section>
  )
}
