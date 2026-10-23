import type { ComputeDevice, DatasetInfo, InferenceResponse, RunResponse } from '../types'
import { formatShape } from '../lib/modules'

interface RunPanelProps {
  inference: InferenceResponse
  runResult: RunResponse | null
  isRunning: boolean
  apiError: string | null
  dataset: DatasetInfo | null
  visualize: boolean
  onVisualizeChange: (value: boolean) => void
  epochs: number
  onEpochsChange: (value: number) => void
  computeDevices: ComputeDevice[]
  computeDevice: string
  onComputeDeviceChange: (value: string) => void
}

export function RunPanel({
  inference,
  runResult,
  isRunning,
  apiError,
  dataset,
  visualize,
  onVisualizeChange,
  epochs,
  onEpochsChange,
  computeDevices,
  computeDevice,
  onComputeDeviceChange,
}: RunPanelProps) {
  return (
    <section className="run-panel panel">
      <div className="panel-heading run-heading">
        <div>
          <span className="eyebrow">EXECUTION</span>
          <h2>运行与诊断</h2>
        </div>
        <span className={`validation-badge ${inference.valid ? 'ok' : 'bad'}`}>
          {inference.valid ? '图合法' : `${inference.errors.length} 个问题`}
        </span>
      </div>

      <div className="run-panel-body">
        <div className="run-options-card">
          <label className="visualize-toggle-row">
            <input
              type="checkbox"
              checked={visualize}
              onChange={(event) => onVisualizeChange(event.target.checked)}
            />
            <span className="toggle-copy">
              <strong>运行后打开实时可视化标签页</strong>
              <small>真实训练并查看 Loss、Accuracy/R² 和权重梯度热力图</small>
            </span>
          </label>
          {visualize && (
            <div className="visualization-options">
              <label>
                <span>训练 Epochs</span>
                <input
                  type="number"
                  min={2}
                  max={100}
                  value={epochs}
                  onChange={(event) => onEpochsChange(Math.max(2, Math.min(100, Number(event.target.value) || 2)))}
                />
              </label>
              <span className="learning-rate-note">Adam · lr 0.05</span>
            </div>
          )}
          <label className="compute-selector">
            <span>计算设备</span>
            <select value={computeDevice} onChange={(event) => onComputeDeviceChange(event.target.value)}>
              {computeDevices.map((device) => (
                <option key={device.id} value={device.id} disabled={!device.available}>
                  {device.label}{device.available ? '' : '（不可用）'}
                </option>
              ))}
            </select>
          </label>
          {visualize && (!dataset || dataset.labelCount < 2) && (
            <div className="inline-message warning">
              实时训练可视化需要至少 2 条带标签数据。请在左侧数据库上传带标签的 CSV。
            </div>
          )}
          {visualize && (
            <div className="training-config-note">
              Loss / Optimizer 由模型图中的训练配置节点决定；未放置时自动使用 CrossEntropy/MSE 和 Adam。
            </div>
          )}
        </div>

        {isRunning && (
          <div className="running-state">
            <span className="spinner" />
            <div>
              <strong>正在执行真实 PyTorch 前向传播…</strong>
              <span>
                {dataset
                  ? `使用 ${dataset.filename} 的 ${dataset.batchSize} 条真实样本。`
                  : '当前没有导入数据，将使用随机示例 Tensor。'}
              </span>
            </div>
          </div>
        )}

        {apiError && <div className="inline-message error">{apiError}</div>}

        {!isRunning && inference.errors.length > 0 && (
          <div className="diagnostic-list">
            {inference.errors.slice(0, 5).map((error, index) => (
              <div className="diagnostic-item error" key={`${error.message}-${index}`}>
                <span className="diagnostic-index">!</span>
                <span>{error.message}</span>
              </div>
            ))}
            {inference.errors.length > 5 && (
              <small>还有 {inference.errors.length - 5} 个问题，请查看各节点上的红色提示。</small>
            )}
          </div>
        )}

        {!isRunning && inference.valid && !runResult && (
          <div className="ready-state">
            <div className="ready-icon">▶</div>
            <div>
              <strong>计算图已通过校验</strong>
              <span>
                {dataset
                  ? `已选择导入数据 ${dataset.filename}（${dataset.batchSize} 条）。点击 Run 使用真实样本推理。`
                  : '当前没有导入数据，点击 Run 将使用随机示例 Tensor。参数量约 ' + inference.parameterCount.toLocaleString() + '。'}
              </span>
            </div>
          </div>
        )}

        {runResult && !isRunning && (
          <div className={`run-result ${runResult.success ? 'success' : 'error'}`}>
            <div className="run-result-header">
              <span className={`status-pill ${runResult.success ? 'ok' : 'error'}`}>
                {runResult.success ? '运行成功' : '运行失败'}
              </span>
              {runResult.success && <span className="device-badge">{runResult.device}</span>}
            </div>
            {runResult.dataNotice && (
              <div className={`data-source-banner ${runResult.inputSource ?? 'random'}`}>
                <span className="data-source-icon">{runResult.inputSource === 'imported' ? 'DATA' : 'RAND'}</span>
                <span>{runResult.dataNotice}</span>
              </div>
            )}
            {runResult.success ? (
              <>
                <div className="result-grid result-grid-three">
                  <ResultMetric label="输入形状" value={formatShape(runResult.inputSummary?.shape)} />
                  <ResultMetric label="输出形状" value={formatShape(runResult.outputShape)} />
                  <ResultMetric label="Batch" value={String(runResult.batchSize ?? 1)} />
                  <ResultMetric label="参数量" value={runResult.parameterCount.toLocaleString()} />
                  <ResultMetric label="前向耗时" value={`${runResult.elapsedMs.toFixed(2)} ms`} />
                  <ResultMetric label="任务" value={runResult.task?.name ?? (runResult.inputSource === 'imported' ? '真实数据' : '随机输入')} />
                </div>
                {runResult.outputSummary && (
                  <div className="tensor-summary">
                    <div className="tensor-summary-title">
                      <span>输出摘要</span>
                      <small>{runResult.outputSummary.elements} 个元素</small>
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
                      <span>{runResult.task.type === 'language_model' ? '下一 Token 预测' : runResult.task.type === 'classification' ? '分类预测预览' : '回归输出预览'}</span>
                      <small>{runResult.inputSource === 'imported' ? '真实上传数据' : '随机输入'}</small>
                    </div>
                    {runResult.task.type === 'language_model' ? (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item, index) => (
                          <div className="prediction-row" key={`${item.sampleIndex}-${item.sequencePosition}-${index}`}>
                            <span>样本 {item.sampleIndex + 1} · t{item.sequencePosition}</span>
                            <code>{item.predictedClass}</code>
                            <small>{typeof item.confidence === 'number' ? `${(item.confidence * 100).toFixed(1)}%` : ''}</small>
                          </div>
                        ))}
                      </div>
                    ) : runResult.task.type === 'classification' ? (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item) => (
                          <div className="prediction-row" key={item.sampleIndex}>
                            <span>样本 {item.sampleIndex + 1}</span>
                            <code>{item.predictedClass}</code>
                            <small>
                              {typeof item.confidence === 'number' ? `${(item.confidence * 100).toFixed(1)}%` : ''}
                              {item.actualLabel !== undefined ? ` · 真实 ${String(item.actualLabel)}` : ''}
                            </small>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="prediction-list">
                        {runResult.task.preview.map((item) => (
                          <div className="prediction-row" key={item.sampleIndex}>
                            <span>样本 {item.sampleIndex + 1}</span>
                            <code>{item.prediction}</code>
                            <small>{item.actualLabel !== undefined ? `真实 ${String(item.actualLabel)}` : '预测值'}</small>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {runResult.warnings.length > 0 && (
                  <details className="warnings-details">
                    <summary>{runResult.warnings.length} 条提醒</summary>
                    {runResult.warnings.map((warning, index) => (
                      <p key={`${warning.message}-${index}`}>{warning.message}</p>
                    ))}
                  </details>
                )}
              </>
            ) : (
              <div className="run-error-text">{runResult.error}</div>
            )}
          </div>
        )}
      </div>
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
