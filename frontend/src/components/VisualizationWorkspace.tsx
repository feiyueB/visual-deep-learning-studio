import { useText } from '../lib/i18n'
import { useEffect, useMemo, useRef, useState } from 'react'
import { streamTraining } from '../lib/api'
import type {
  GradientSnapshot,
  TrainingEvent,
  TrainingMetric,
  VisualizationLaunchPayload,
} from '../types'

interface TrainingStart {
  taskType: 'classification' | 'regression' | 'language_model'
  classNames: string[]
  batchSize: number
  inputShape: number[]
  parameterCount: number
  epochs: number
  learningRate: number
  lossName: string
  optimizerName: string
  device: string
  deviceNotice?: string
  threads: number
  dataFilename: string
  dataShape: number[]
}

interface GradientHistoryItem {
  epoch: number
  gradients: GradientSnapshot[]
}

type RunStatus = 'connecting' | 'running' | 'completed' | 'error' | 'cancelled'

export function VisualizationWorkspace({ payload }: { payload: VisualizationLaunchPayload }) {
  const t = useText()
  const [status, setStatus] = useState<RunStatus>('connecting')
  const [startInfo, setStartInfo] = useState<TrainingStart | null>(null)
  const [metrics, setMetrics] = useState<TrainingMetric[]>([])
  const [gradientHistory, setGradientHistory] = useState<GradientHistoryItem[]>([])
  const latestGradients = gradientHistory.at(-1)?.gradients ?? []
  const [error, setError] = useState<string | null>(null)
  const [elapsedMs, setElapsedMs] = useState(0)
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    controllerRef.current = controller
    let active = true

    const handleEvent = (event: TrainingEvent) => {
      if (!active) return
      if (event.type === 'start') {
        setStartInfo({
          taskType: event.taskType ?? 'classification',
          classNames: event.classNames ?? [],
          batchSize: event.batchSize ?? payload.dataShape[0] ?? 1,
          inputShape: event.inputShape ?? payload.dataShape,
          parameterCount: event.parameterCount ?? 0,
          epochs: event.epochs ?? payload.epochs,
          learningRate: event.learningRate ?? payload.learningRate,
          lossName: event.lossName ?? 'AutoLoss',
          optimizerName: event.optimizerName ?? 'Adam',
          device: event.device ?? payload.computeDevice,
          deviceNotice: event.deviceNotice,
          threads: event.threads ?? 1,
          dataFilename: event.dataFilename ?? payload.dataFilename,
          dataShape: event.dataShape ?? payload.dataShape,
        })
        setStatus('running')
      } else if (event.type === 'epoch' && event.metrics && event.epoch) {
        const metric: TrainingMetric = {
          epoch: event.epoch,
          loss: event.metrics.loss,
          accuracy: event.metrics.accuracy,
          r2: event.metrics.r2,
          mae: event.metrics.mae,
        }
        setMetrics((current) => [...current, metric])
        setGradientHistory((current) => [
          ...current.slice(-7),
          { epoch: event.epoch!, gradients: event.gradients ?? [] },
        ])
        setElapsedMs(event.elapsedMs ?? 0)
      } else if (event.type === 'done') {
        setStatus('completed')
        setElapsedMs(event.elapsedMs ?? 0)
        controllerRef.current = null
      } else if (event.type === 'error') {
        setError(event.error ?? '训练可视化失败。')
        setStatus('error')
        controllerRef.current = null
      }
    }

    streamTraining(
      payload.graph,
      payload.dataId,
      payload.epochs,
      payload.learningRate,
      payload.computeDevice,
      handleEvent,
      controller.signal,
    ).catch((streamError: Error) => {
      if (!active || controller.signal.aborted) return
      setError(streamError.message)
      setStatus('error')
    })

    return () => {
      active = false
      controller.abort()
    }
  }, [payload])

  const latestMetric = metrics.at(-1)
  const taskType = startInfo?.taskType ?? (payload.taskHint === 'regression' ? 'regression' : 'classification')
  const lossPoints = useMemo(() => metrics.map((metric) => ({ x: metric.epoch, y: metric.loss })), [metrics])
  const scorePoints = useMemo(
    () => metrics.map((metric) => ({
      x: metric.epoch,
      y: taskType !== 'regression' ? (metric.accuracy ?? 0) : (metric.r2 ?? 0),
    })),
    [metrics, taskType],
  )
  const totalEpochs = startInfo?.epochs ?? payload.epochs
  const currentEpoch = metrics.at(-1)?.epoch ?? 0
  const progress = totalEpochs > 0 ? Math.min(100, (currentEpoch / totalEpochs) * 100) : 0

  const cancel = () => {
    controllerRef.current?.abort()
    controllerRef.current = null
    setStatus('cancelled')
  }

  return (
    <div className="visualization-workspace">
      <header className="visualization-header">
        <div>
          <h1>{t('训练可视化', 'Training')} · {payload.defaultName ? t(payload.defaultName) : payload.modelName}</h1>
          <p>
            {payload.dataFilename} · {startInfo?.device ?? t(payload.computeLabel)} · {startInfo?.optimizerName ?? t('正在初始化')}
          </p>
        </div>
        <div className="visualization-status-wrap">
          <span className={`visualization-status ${status}`}>
            {status === 'connecting'
              ? t('正在启动训练进程…')
              : status === 'running'
                ? t('训练中')
                : status === 'completed'
                  ? t('训练完成')
                  : status === 'cancelled'
                    ? t('已停止')
                    : t('训练失败')}
          </span>
          {(status === 'running' || status === 'connecting') && (
            <button className="secondary-button small" onClick={cancel}>{t('停止')}</button>
          )}
        </div>
      </header>

      <div className="visualization-scroll">
        {startInfo?.deviceNotice && <div className="inline-message warning">{t(startInfo.deviceNotice)}</div>}
        {error && <div className="inline-message error"><strong>{t('可视化训练错误')}</strong><span>{t(error)}</span></div>}

        <div className="viz-progress-card">
          <div className="viz-progress-top">
            <span>Epoch {currentEpoch} / {totalEpochs}</span>
            <span>{progress.toFixed(0)}% · {elapsedMs.toFixed(0)} ms</span>
          </div>
          <div className="progress-track"><span style={{ width: `${progress}%` }} /></div>
          <div className="viz-start-grid">
            <VizStartStat label={t('数据')} value={startInfo?.dataFilename ?? payload.dataFilename} />
            <VizStartStat label={t('输入形状')} value={startInfo ? `[${startInfo.inputShape.join(', ')}]` : `[${payload.dataShape.join(', ')}]`} />
            <VizStartStat label="Batch" value={String(startInfo?.batchSize ?? payload.dataShape[0] ?? '—')} />
            <VizStartStat label={t('设备')} value={startInfo?.device === 'cpu' ? `CPU · ${startInfo.threads} ${t('线程', 'threads')}` : startInfo?.device ?? t(payload.computeLabel)} />
            <VizStartStat label={t('参数量')} value={(startInfo?.parameterCount ?? 0).toLocaleString()} />
            <VizStartStat label={t('学习率')} value={String(startInfo?.learningRate ?? payload.learningRate)} />
            <VizStartStat label="Loss" value={startInfo?.lossName ?? '—'} />
            <VizStartStat label="Optimizer" value={startInfo?.optimizerName ?? '—'} />
          </div>
        </div>

        <div className="viz-metric-cards">
          <MetricCard label={t('当前 Loss')} value={latestMetric?.loss?.toFixed(6) ?? '—'} tone="loss" />
          {taskType !== 'regression' ? (
            <MetricCard label={taskType === 'language_model' ? 'Token Accuracy' : t('当前 Accuracy')} value={latestMetric?.accuracy !== undefined ? `${(latestMetric.accuracy * 100).toFixed(2)}%` : '—'} tone="score" />
          ) : (
            <MetricCard label={t('当前 R²')} value={latestMetric?.r2?.toFixed(4) ?? '—'} tone="score" />
          )}
          <MetricCard label={t('当前 Epoch')} value={`${currentEpoch} / ${totalEpochs}`} tone="epoch" />
          <MetricCard
            label={taskType !== 'regression' ? t('类别') : 'MAE'}
            value={taskType !== 'regression'
              ? String(startInfo?.classNames.length ?? '—')
              : latestMetric?.mae?.toFixed(4) ?? '—'}
            tone="neutral"
          />
        </div>

        <div className="viz-chart-grid">
          <MetricChart
            title={t('Loss 随时间变化')}
            subtitle={t('每个 epoch 的训练损失')}
            points={lossPoints}
            color="#e5a560"
            formatValue={(value) => value.toFixed(5)}
          />
          <MetricChart
            title={`${taskType !== 'regression' ? 'Accuracy' : 'R²'} ${t('随时间变化', 'by epoch')}`}
            subtitle={taskType === 'language_model' ? t('下一 Token 预测准确率') : taskType === 'classification' ? t('当前数据上的分类准确率') : t('当前数据上的回归 R²')}
            points={scorePoints}
            color="#62c994"
            domain={taskType === 'classification' ? [0, 1] : undefined}
            formatValue={(value) => taskType !== 'regression' ? `${(value * 100).toFixed(1)}%` : value.toFixed(4)}
          />
        </div>

        <section className="gradient-panel">
          <div className="gradient-heading">
            <div>
              <h2>{t('实时梯度图像')}</h2>
              <p>{t('来自每一轮反向传播后的真实权重梯度绝对值热力图；颜色越亮表示梯度幅值越大。')}</p>
            </div>
            <span className="gradient-epoch-badge">Epoch {currentEpoch || '—'}</span>
          </div>
          {latestGradients.length > 0 ? (
            <div className="gradient-grid">
              {latestGradients.map((gradient) => (
                <div className="gradient-card" key={gradient.parameter} title={gradient.parameter}>
                  <img src={gradient.image} alt={`${gradient.layer} ${t('梯度热力图', 'gradient heatmap')}`} />
                  <div>
                    <strong>{gradient.layer}</strong>
                    <span>{t('权重形状')} [{gradient.shape.join(', ')}]</span>
                    <code>‖grad‖₂ = {gradient.norm}</code>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="gradient-waiting">
              {status === 'running' || status === 'connecting'
                ? t('等待第一个 epoch 的梯度…')
                : t('还没有生成梯度图像。')}
            </div>
          )}

          {gradientHistory.length > 0 && (
            <div className="gradient-history">
              <div className="gradient-history-title">{t('梯度快照历史（最近 8 个 epoch）')}</div>
              <div className="gradient-history-row">
                {gradientHistory.map((item) => (
                  <div className="gradient-history-item" key={item.epoch}>
                    <div className="history-thumbs">
                      {item.gradients.map((gradient) => (
                        <img key={gradient.parameter} src={gradient.image} alt={`Epoch ${item.epoch} ${gradient.layer}`} />
                      ))}
                    </div>
                    <span>E{item.epoch}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {(status === 'completed' || status === 'cancelled') && (
          <div className="viz-finish-note">
            {status === 'completed'
              ? t(`训练完成，共 ${totalEpochs} 个 epoch。本次训练权重不会写回模型。`, `Completed ${totalEpochs} epochs. Trained weights stay in this tab.`)
              : t('训练已由用户停止，已生成的曲线和梯度图保留在此标签页。')}
          </div>
        )}
      </div>
    </div>
  )
}

function VizStartStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="viz-start-stat">
      <span>{label}</span>
      <code>{value}</code>
    </div>
  )
}

function MetricCard({ label, value, tone }: { label: string; value: string; tone: string }) {
  return (
    <div className={`viz-metric-card ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function MetricChart({
  title,
  subtitle,
  points,
  color,
  domain,
  formatValue,
}: {
  title: string
  subtitle: string
  points: { x: number; y: number }[]
  color: string
  domain?: [number, number]
  formatValue: (value: number) => string
}) {
  const width = 520
  const height = 190
  const padding = { left: 52, right: 18, top: 18, bottom: 28 }
  const maxX = Math.max(1, ...points.map((point) => point.x))
  const values = points.map((point) => point.y)
  let minY = domain ? domain[0] : Math.min(...values)
  let maxY = domain ? domain[1] : Math.max(...values)
  if (!points.length) {
    minY = domain ? domain[0] : 0
    maxY = domain ? domain[1] : 1
  }
  if (minY === maxY) {
    minY -= 1
    maxY += 1
  }
  const spanY = maxY - minY || 1
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom
  const xFor = (x: number) => padding.left + ((x - 1) / Math.max(1, maxX - 1)) * plotWidth
  const yFor = (y: number) => padding.top + (1 - (y - minY) / spanY) * plotHeight
  const path = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${xFor(point.x)} ${yFor(point.y)}`).join(' ')
  const gridValues = [minY, minY + spanY / 2, maxY]

  return (
    <div className="metric-chart-card">
      <div className="metric-chart-heading">
        <div>
          <strong>{title}</strong>
          <p>{subtitle}</p>
        </div>
        <code>{points.length ? formatValue(points.at(-1)!.y) : '—'}</code>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="metric-chart-svg" role="img" aria-label={title}>
        {gridValues.map((gridValue) => (
          <g key={gridValue}>
            <line
              x1={padding.left}
              x2={width - padding.right}
              y1={yFor(gridValue)}
              y2={yFor(gridValue)}
              stroke="rgba(148,163,184,0.12)"
              strokeWidth="1"
            />
            <text x={padding.left - 8} y={yFor(gridValue) + 3} textAnchor="end" fill="#64748b" fontSize="9">
              {formatValue(gridValue)}
            </text>
          </g>
        ))}
        <line
          x1={padding.left}
          x2={width - padding.right}
          y1={height - padding.bottom}
          y2={height - padding.bottom}
          stroke="rgba(148,163,184,0.2)"
        />
        <text x={padding.left} y={height - 8} fill="#64748b" fontSize="9">E1</text>
        <text x={width - padding.right} y={height - 8} textAnchor="end" fill="#64748b" fontSize="9">E{maxX}</text>
        {path && <path d={path} fill="none" stroke={color} strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />}
        {points.map((point) => (
          <circle key={point.x} cx={xFor(point.x)} cy={yFor(point.y)} r="2.7" fill={color} />
        ))}
      </svg>
    </div>
  )
}
