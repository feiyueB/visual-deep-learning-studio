import { useText } from '../lib/i18n'
import { useEffect, useState } from 'react'
import { listModels } from '../lib/api'
import type { ExportResponse, ModelSummary } from '../types'

export function Modal({
  open,
  title,
  subtitle,
  children,
  onClose,
  wide = false,
}: {
  open: boolean
  title: string
  subtitle?: string
  children: React.ReactNode
  onClose: () => void
  wide?: boolean
}) {
  const t = useText()
  useEffect(() => {
    if (!open) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="modal-overlay" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div className={`modal-card ${wide ? 'modal-wide' : ''}`} role="dialog" aria-modal="true">
        <div className="modal-heading">
          <div>
            <h2>{title}</h2>
            {subtitle && <p>{subtitle}</p>}
          </div>
          <button className="icon-button" onClick={onClose} aria-label={t('关闭')}>
            ×
          </button>
        </div>
        <div className="modal-body">{children}</div>
      </div>
    </div>
  )
}

export function SaveModelModal({
  open,
  defaultName,
  onClose,
  onSave,
}: {
  open: boolean
  defaultName: string
  onClose: () => void
  onSave: (name: string) => Promise<void>
}) {
  const t = useText()
  const [name, setName] = useState(defaultName)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setName(defaultName)
      setError(null)
      setSaving(false)
    }
  }, [open, defaultName])

  const submit = async () => {
    if (!name.trim()) {
      setError(t('请输入模型名称。'))
      return
    }
    setSaving(true)
    setError(null)
    try {
      await onSave(name.trim())
    } catch (err) {
      setError(err instanceof Error ? err.message : t('保存失败。'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Modal open={open} title={t('保存模型结构')} subtitle={t('结构会保存到服务端 data/models 目录，下次可重新打开。')} onClose={onClose}>
      <label className="modal-field">
        <span>{t('模型名称')}</span>
        <input
          autoFocus
          value={name}
          maxLength={100}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') void submit()
          }}
          placeholder={t('例如：我的线性分类器')}
        />
      </label>
      {error && <div className="inline-message error">{t(error)}</div>}
      <div className="modal-actions">
        <button className="secondary-button" onClick={onClose}>{t('取消')}</button>
        <button className="primary-button" onClick={() => void submit()} disabled={saving}>
          {saving ? t('保存中…') : t('保存模型')}
        </button>
      </div>
    </Modal>
  )
}

export function LoadModelModal({
  open,
  onClose,
  onLoad,
}: {
  open: boolean
  onClose: () => void
  onLoad: (id: string) => Promise<void>
}) {
  const t = useText()
  const [models, setModels] = useState<ModelSummary[]>([])
  const [loading, setLoading] = useState(false)
  const [openingId, setOpeningId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) return
    let active = true
    setLoading(true)
    setError(null)
    listModels()
      .then((items) => {
        if (active) setModels(items)
      })
      .catch((err: Error) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [open])

  const openModel = async (id: string) => {
    setOpeningId(id)
    setError(null)
    try {
      await onLoad(id)
    } catch (err) {
      setError(err instanceof Error ? err.message : t('打开模型失败。'))
    } finally {
      setOpeningId(null)
    }
  }

  return (
    <Modal open={open} title={t('打开已保存模型')} subtitle={t('从服务端选择之前保存的计算图。')} onClose={onClose}>
      {loading && (
        <div className="running-state compact">
          <span className="spinner" />
          <span>{t('加载模型列表…')}</span>
        </div>
      )}
      {error && <div className="inline-message error">{t(error)}</div>}
      {!loading && !error && models.length === 0 && (
        <div className="empty-list">
          <strong>{t('还没有保存的模型')}</strong>
          <span>{t('先点击顶部“保存”，再回到这里打开。')}</span>
        </div>
      )}
      <div className="model-list">
        {models.map((model) => (
          <div className="model-list-item" key={model.id}>
            <div>
              <strong>{model.name}</strong>
              <small>
                {model.nodeCount} {t('节点')} · {model.edgeCount} {t('连线')} · {t(formatDate(model.savedAt))}
              </small>
            </div>
            <button
              className="secondary-button small"
              onClick={() => void openModel(model.id)}
              disabled={openingId !== null}
            >
              {openingId === model.id ? t('打开中…') : t('打开')}
            </button>
          </div>
        ))}
      </div>
    </Modal>
  )
}

export function ExportCodeModal({
  data,
  onClose,
}: {
  data: ExportResponse | null
  onClose: () => void
}) {
  const t = useText()
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    setCopied(false)
  }, [data])

  const copyCode = async () => {
    if (!data) return
    try {
      await navigator.clipboard.writeText(data.code)
      setCopied(true)
    } catch {
      setCopied(false)
    }
  }

  const download = () => {
    if (!data) return
    const blob = new Blob([data.code], { type: 'text/x-python;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = data.filename
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <Modal
      open={Boolean(data)}
      title={t('导出的 PyTorch 代码')}
      subtitle={data ? `${t('已写入', 'Saved to')} ${data.relativePath}` : undefined}
      onClose={onClose}
      wide
    >
      {data && (
        <>
          <div className="code-toolbar">
            <span className="file-chip">{data.filename}</span>
            <div>
              <button className="secondary-button small" onClick={() => void copyCode()}>
                {copied ? t('已复制') : t('复制代码')}
              </button>
              <button className="primary-button small" onClick={download}>{t('下载 .py')}</button>
            </div>
          </div>
          <pre className="code-view"><code>{data.code}</code></pre>
        </>
      )}
    </Modal>
  )
}

function formatDate(value: string): string {
  if (!value) return '未知时间'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString(document.documentElement.lang, { hour12: false })
}

export function EncapsulateModelModal({
  open,
  defaultName,
  onClose,
  onSave,
}: {
  open: boolean
  defaultName: string
  onClose: () => void
  onSave: (name: string, description: string) => Promise<void>
}) {
  const t = useText()
  const [name, setName] = useState(defaultName)
  const [description, setDescription] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setName(defaultName)
      setDescription('')
      setSaving(false)
      setError(null)
    }
  }, [open, defaultName])

  const submit = async () => {
    if (!name.trim()) {
      setError(t('请输入封装模型名称。'))
      return
    }
    setSaving(true)
    setError(null)
    try {
      await onSave(name.trim(), description.trim())
    } catch (err) {
      setError(err instanceof Error ? err.message : t('封装模型失败。'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Modal
      open={open}
      title={t('封装为可复用模型')}
      subtitle={t('保存整张已验证模型图；它会出现在左侧“模块库 → 我的封装”中，点击即可在新标签页打开。')}
      onClose={onClose}
    >
      <label className="modal-field">
        <span>{t('模型名称')}</span>
        <input autoFocus value={name} maxLength={80} onChange={(event) => setName(event.target.value)} />
      </label>
      <label className="modal-field" style={{ marginTop: 12 }}>
        <span>{t('用途说明（可选）')}</span>
        <textarea
          value={description}
          maxLength={300}
          rows={3}
          onChange={(event) => setDescription(event.target.value)}
          placeholder={t('例如：Iris 分类基线模型')}
        />
      </label>
      {error && <div className="inline-message error">{t(error)}</div>}
      <div className="modal-actions">
        <button className="secondary-button" onClick={onClose}>{t('取消')}</button>
        <button className="primary-button" onClick={() => void submit()} disabled={saving}>
          {saving ? t('封装中…') : t('封装模型')}
        </button>
      </div>
    </Modal>
  )
}
