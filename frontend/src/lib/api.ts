import type {
  DatasetInfo,
  ExportResponse,
  GraphPayload,
  InferenceResponse,
  ModelSummary,
  RunResponse,
  SavedModel,
  StudioEdge,
  StudioNode,
} from '../types'

const API_BASE = import.meta.env.VITE_API_BASE ?? ''

export class ApiError extends Error {
  status: number

  constructor(message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch {
    throw new ApiError('无法连接后端服务，请确认 FastAPI 已在 8000 端口启动。')
  }
  const text = await response.text()
  let payload: unknown = null
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = { detail: text }
    }
  }
  if (!response.ok) {
    const detail =
      payload && typeof payload === 'object' && 'detail' in payload
        ? String((payload as { detail: unknown }).detail)
        : `请求失败（HTTP ${response.status}）`
    throw new ApiError(detail, response.status)
  }
  return payload as T
}

export function buildGraphPayload(
  name: string,
  nodes: StudioNode[],
  edges: StudioEdge[],
): GraphPayload {
  return {
    version: 1,
    name: name.trim() || '未命名模型',
    nodes: nodes.map((node) => ({
      id: node.id,
      type: node.data.moduleType,
      position: { x: node.position.x, y: node.position.y },
      data: {
        params: node.data.params,
        label: node.data.label,
      },
    })),
    edges: edges.map((edge) => ({
      id: edge.id,
      source: edge.source,
      target: edge.target,
      sourceHandle: edge.sourceHandle,
      targetHandle: edge.targetHandle,
    })),
  }
}

export function inferGraph(graph: GraphPayload): Promise<InferenceResponse> {
  return request<InferenceResponse>('/api/infer', {
    method: 'POST',
    body: JSON.stringify(graph),
  })
}

export function runGraph(graph: GraphPayload, dataId?: string | null): Promise<RunResponse> {
  return request<RunResponse>('/api/run', {
    method: 'POST',
    body: JSON.stringify({ ...graph, data_id: dataId ?? null }),
  })
}

export async function uploadData(
  file: File,
  expectedShape: number[],
  labelColumn: 'auto' | 'none' | 'last' = 'auto',
  sampleLabel?: string,
): Promise<DatasetInfo> {
  const form = new FormData()
  form.append('file', file)
  form.append('expected_shape', JSON.stringify(expectedShape))
  form.append('label_column', labelColumn)
  if (sampleLabel) form.append('sample_label', sampleLabel)
  let response: Response
  try {
    response = await fetch(`${API_BASE}/api/data/upload`, { method: 'POST', body: form })
  } catch {
    throw new ApiError('无法连接后端服务，请确认 FastAPI 已在 8000 端口启动。')
  }
  const text = await response.text()
  let payload: unknown = null
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = { detail: text }
    }
  }
  if (!response.ok) {
    const detail =
      payload && typeof payload === 'object' && 'detail' in payload
        ? String((payload as { detail: unknown }).detail)
        : `上传失败（HTTP ${response.status}）`
    throw new ApiError(detail, response.status)
  }
  return payload as DatasetInfo
}

export async function deleteData(dataId: string): Promise<void> {
  await request(`/api/data/${encodeURIComponent(dataId)}`, { method: 'DELETE' })
}

export function exportCode(graph: GraphPayload): Promise<ExportResponse> {
  return request<ExportResponse>('/api/export/code', {
    method: 'POST',
    body: JSON.stringify(graph),
  })
}

export function saveModel(name: string, graph: GraphPayload): Promise<ModelSummary> {
  return request<ModelSummary>('/api/models', {
    method: 'POST',
    body: JSON.stringify({ name, graph }),
  })
}

export function listModels(): Promise<ModelSummary[]> {
  return request<ModelSummary[]>('/api/models')
}

export function loadModel(id: string): Promise<SavedModel> {
  return request<SavedModel>(`/api/models/${encodeURIComponent(id)}`)
}

export function healthCheck(): Promise<{
  status: string
  torch: string | null
  python: string
}> {
  return request('/api/health')
}
