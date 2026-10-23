import type { InferenceResponse, RunResponse } from '../types'
import { formatShape } from '../lib/modules'

interface RunPanelProps {
  inference: InferenceResponse
  runResult: RunResponse | null
  isRunning: boolean
  apiError: string | null
}

export function RunPanel({ inference, runResult, isRunning, apiError }: RunPanelProps) {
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
        {isRunning && (
          <div className="running-state">
            <span className="spinner" />
            <div>
              <strong>正在执行真实 PyTorch 前向传播…</strong>
              <span>后端在独立进程中构建模型并运行，请稍候。</span>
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
              <span>点击顶部 Run 执行真实模型。参数量约 {inference.parameterCount.toLocaleString()}。</span>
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
            {runResult.success ? (
              <>
                <div className="result-grid">
                  <ResultMetric label="输出形状" value={formatShape(runResult.outputShape)} />
                  <ResultMetric label="参数量" value={runResult.parameterCount.toLocaleString()} />
                  <ResultMetric label="前向耗时" value={`${runResult.elapsedMs.toFixed(2)} ms`} />
                  <ResultMetric label="输出类型" value={runResult.outputDtype ?? '—'} />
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
