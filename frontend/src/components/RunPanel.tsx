import { useText } from '../lib/i18n'
import { ChevronDown, ChevronUp, CircleAlert, CircleCheck, Cpu, Database, FileSpreadsheet, SquareTerminal } from 'lucide-react'
import type { ComputeInfo, DatasetInfo, GraphError, InferenceResponse, RunResponse } from '../types'
import { formatShape } from '../lib/modules'

interface RunPanelProps {
  open: boolean
  onToggle: () => void
  sampleName?: string
  uploading: boolean
  onLoadSample: () => void
  onData: () => void
  onIssue: (issue: GraphError) => void
  inference: InferenceResponse
  runResult: RunResponse | null
  isRunning: boolean
  apiError: string | null
  dataset: DatasetInfo | null
  visualize: boolean
  onVisualizeChange: (value: boolean) => void
  epochs: number
  onEpochsChange: (value: number) => void
  computeInfo?: ComputeInfo | null
  computeDevice: string
  onComputeDeviceChange: (value: string) => void
}

export function RunPanel({
  open, onToggle, sampleName, uploading, onLoadSample, onData, onIssue,
  inference,
  runResult,
  isRunning,
  apiError,
  dataset,
  visualize,
  onVisualizeChange,
  epochs,
  onEpochsChange,
  computeInfo,
  computeDevice,
  onComputeDeviceChange,
}: RunPanelProps) {
  const t = useText()
  const automatic = computeDevice === 'auto'
  const target = automatic ? computeInfo?.autoDevice : computeDevice
  const device = computeInfo?.devices.find((item) => item.id === target)
  const unavailable = computeInfo?.devices.find((item) => !item.available)
  const detail = automatic && target === 'cpu'
    ? unavailable?.detail
    : device?.detail ?? unavailable?.detail

  return (
    <section className="run-panel panel">
      <button className="run-heading" onClick={onToggle} aria-expanded={open} title={t('展开或收起运行窗口 (Alt+4)')}>
        <SquareTerminal /> {t('运行')}
        {inference.errors.length > 0 && <span className="error-count">{inference.errors.length} {t('个问题', inference.errors.length === 1 ? 'issue' : 'issues')}</span>}
        {inference.warnings.length > 0 && <span className="warning-count">{inference.warnings.length} {t('条提醒')}</span>}
        <span className="statusbar-spacer" />
        {isRunning && t('正在推理…')}
        {open ? <ChevronDown /> : <ChevronUp />}
      </button>
      {open && <div className="run-panel-body">
        <div className="run-options-card">
          <label className="compute-selector">
            <span><Cpu /> {t('计算设备')}</span>
            <select value={computeDevice} disabled={isRunning} onChange={(event) => onComputeDeviceChange(event.target.value)}>
              <option value="auto">{t('自动')}{computeInfo?.autoDevice ? ' · ' + computeInfo.autoDevice : t('（优先 CUDA）')}</option>
              {!computeInfo && <option value="cpu">CPU</option>}
              {computeInfo?.devices.map((device) => (
                <option key={device.id} value={device.id} disabled={!device.available} title={t(device.detail)}>
                  {t(device.label)}{device.available ? '' : t('（不可用）')}
                </option>
              ))}
            </select>
          </label>
          <div className="compute-detail" role="status">
            {computeInfo === undefined ? t('正在检测后端设备…')
              : computeInfo === null ? t('设备列表获取失败，运行时会按所选模式检查设备。')
              : <>
                  {device?.id.startsWith('cuda:') && <strong>{t(device.label)}</strong>}
                  {detail && t(detail)}
                </>}
          </div>
          <div className="mode-row">
            <label className="visualize-toggle-row">
              <input type="checkbox" checked={visualize} onChange={(event) => onVisualizeChange(event.target.checked)} />
              <span>{t('训练并可视化')}</span>
            </label>
            {visualize && <label className="visualization-options">
              Epochs <input type="number" min={2} max={100} value={epochs}
                onChange={(event) => onEpochsChange(Math.max(2, Math.min(100, Number(event.target.value) || 2)))} />
            </label>}
          </div>
        </div>
        <div className="run-console" aria-live="polite">
        {isRunning && (
          <div className="running-state">
            <span className="spinner" />
            <div>
              <strong>{t('正在执行真实 PyTorch 前向传播…')}</strong>
              <span>
                {dataset
                  ? `${dataset.filename} · ${dataset.batchSize} ${t('条样本', 'samples')}`
                  : t('当前没有导入数据，将使用随机示例 Tensor。')}
              </span>
            </div>
          </div>
        )}

        {apiError && <div className="inline-message error">{t(apiError ?? '')}</div>}

        {!isRunning && inference.errors.length > 0 && (
          <div className="diagnostic-list">
            {inference.errors.map((error, index) => (
              <button className="diagnostic-item error" onClick={() => onIssue(error)} key={`${error.message}-${index}`}>
                <span className="diagnostic-index">!</span>
                <span>{t(error.message ?? '')}</span>
              </button>
            ))}
          </div>
        )}

        {!isRunning && inference.valid && !runResult && (
          <div className="ready-state">
            <div className="ready-line">
              {visualize && (!dataset || dataset.labelCount < 2)
                ? <><CircleAlert /> {t('训练需要至少两条带标签的数据')}</>
                : <><CircleCheck /> {visualize ? t('可以开始训练') : t('准备就绪')}</>}
            </div>
            <div className="source-line">
              <Database /> {t('输入数据')}
              <span>{dataset ? `${dataset.filename} · ${dataset.batchSize} ${t('条样本', 'samples')}` : t('随机张量')}</span>
            </div>
            {dataset
              ? <button className="text-button" onClick={onData}><FileSpreadsheet /> {t('查看数据')}</button>
              : sampleName && <button className="text-button" disabled={uploading} onClick={onLoadSample}>
                <FileSpreadsheet /> {uploading ? t('加载中…') : `${t('加载示例数据', 'Load sample')}  ${sampleName}`}
              </button>}
          </div>
        )}
        {inference.warnings.map((warning, index) => (
          <button className="diagnostic-item warning" key={index} onClick={() => onIssue(warning)}>{t(warning.message ?? '')}</button>
        ))}

        {runResult && !isRunning && (
          <div className={`run-result ${runResult.success ? 'success' : 'error'}`}>
            <div className="run-result-header">
              <span className={`status-pill ${runResult.success ? 'ok' : 'error'}`}>
                {runResult.success ? t('运行成功') : t('运行失败')}
              </span>
              {runResult.success && <span className="device-badge">{runResult.device}</span>}
            </div>
            {runResult.deviceNotice && <div className="inline-message warning">{t(runResult.deviceNotice ?? '')}</div>}
            {runResult.dataNotice && (
              <div className={`data-source-banner ${runResult.inputSource ?? 'random'}`}>
                <span className="data-source-icon">{runResult.inputSource === 'imported' ? 'DATA' : 'RAND'}</span>
                <span>{t(runResult.dataNotice ?? '')}</span>
              </div>
            )}
            {runResult.success ? (
              <>
                <div className="result-grid result-grid-three">
                  <ResultMetric label={t('输入形状')} value={formatShape(runResult.inputSummary?.shape)} />
                  <ResultMetric label={t('输出形状')} value={formatShape(runResult.outputShape)} />
                  <ResultMetric label="Batch" value={String(runResult.batchSize ?? 1)} />
                  <ResultMetric label={t('参数量')} value={runResult.parameterCount.toLocaleString()} />
                  <ResultMetric label={t('前向耗时')} value={`${runResult.elapsedMs.toFixed(2)} ms`} />
                  <ResultMetric label={t('任务')} value={runResult.task?.name ? t(runResult.task.name) : (runResult.inputSource === 'imported' ? t('真实数据') : t('随机输入'))} />
                </div>
                {runResult.outputSummary && (
                  <div className="tensor-summary">
                    <div className="tensor-summary-title">
                      <span>{t('输出摘要')}</span>
                      <small>{runResult.outputSummary.elements} {t('个元素')}</small>
                    </div>
                    <div className="tensor-stats">
                      <span>min <code>{runResult.outputSummary.min}</code></span>
                      <span>max <code>{runResult.outputSummary.max}</code></span>
                      <span>mean <code>{runResult.outputSummary.mean}</code></span>
                    </div>
                    <code className="tensor-preview">
                      [{runResult.outputSummary.preview.join(', ')}
                      {runResult.outputSummary.elements > runResult.outputSummary.preview.length ? ', …' : ''}]
                    </code>
                  </div>
                )}
                {runResult.task && (
                  <div className="task-preview-card">
                    <div className="task-preview-title">
                      <span>{runResult.task.type === 'language_model' ? t('下一 Token 预测') : runResult.task.type === 'classification' ? t('分类预测预览') : t('回归输出预览')}</span>
                      <small>{runResult.inputSource === 'imported' ? t('真实上传数据') : t('随机输入')}</small>
                    </div>
                    {runResult.task.type === 'language_model' ? (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item, index) => (
                          <div className="prediction-row" key={`${item.sampleIndex}-${item.sequencePosition}-${index}`}>
                            <span>{t('样本')} {item.sampleIndex + 1} · t{item.sequencePosition}</span>
                            <code>{item.predictedClass?.match(/^类别 \d+$/) ? t(item.predictedClass) : item.predictedClass}</code>
                            <small>{typeof item.confidence === 'number' ? `${(item.confidence * 100).toFixed(1)}%` : ''}</small>
                          </div>
                        ))}
                      </div>
                    ) : runResult.task.type === 'classification' ? (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item) => (
                          <div className="prediction-row" key={item.sampleIndex}>
                            <span>{t('样本')} {item.sampleIndex + 1}</span>
                            <code>{item.predictedClass?.match(/^类别 \d+$/) ? t(item.predictedClass) : item.predictedClass}</code>
                            <small>
                              {typeof item.confidence === 'number' ? `${(item.confidence * 100).toFixed(1)}%` : ''}
                              {item.actualLabel !== undefined ?  ` · ${t('真实', 'Actual')} ${String(item.actualLabel)}` : ''}
                            </small>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item) => (
                          <div className="prediction-row" key={item.sampleIndex}>
                            <span>{t('样本')} {item.sampleIndex + 1}</span>
                            <code>{item.prediction}</code>
                            <small>{item.actualLabel !== undefined ? `${t('真实', 'Actual')} ${String(item.actualLabel)}` : t('预测值')}</small>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {runResult.warnings.length > 0 && (
                  <details className="warnings-details">
                    <summary>{runResult.warnings.length} {t('条提醒')}</summary>
                    {runResult.warnings.map((warning, index) => (
                      <p key={`${warning.message}-${index}`}>{t(warning.message ?? '')}</p>
                    ))}
                  </details>
                )}
              </>
            ) : (
              <div className="run-error-text">{t(runResult.error ?? '')}</div>
            )}
          </div>
        )}
        </div>
      </div>}
    </section>
  )
}

function ResultMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="result-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}
