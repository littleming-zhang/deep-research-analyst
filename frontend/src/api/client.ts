import type {
  DeleteFileResult,
  FileItem,
  FileReferenceSummary,
  LibraryFileItem,
  ResumeBody,
  Run,
  RunListItem,
  RunMetrics,
  RunOptions,
} from './contracts'

export class ApiError extends Error {
  status: number
  code?: string
  requires_force?: boolean
  run_count?: number
  active_run_count?: number
  runs?: FileReferenceSummary[]

  constructor(
    message: string,
    status: number,
    extra?: {
      code?: string
      requires_force?: boolean
      run_count?: number
      active_run_count?: number
      runs?: FileReferenceSummary[]
    },
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = extra?.code
    this.requires_force = extra?.requires_force
    this.run_count = extra?.run_count
    this.active_run_count = extra?.active_run_count
    this.runs = extra?.runs
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options)
  if (!response.ok) {
    let message = `请求失败（${response.status}）`
    let extra:
      | {
          code?: string
          requires_force?: boolean
          run_count?: number
          active_run_count?: number
          runs?: FileReferenceSummary[]
        }
      | undefined
    try {
      const error = await response.json()
      message = typeof error.detail === 'string' ? error.detail : message
      extra = {
        code: typeof error.code === 'string' ? error.code : undefined,
        requires_force:
          typeof error.requires_force === 'boolean' ? error.requires_force : undefined,
        run_count: typeof error.run_count === 'number' ? error.run_count : undefined,
        active_run_count:
          typeof error.active_run_count === 'number' ? error.active_run_count : undefined,
        runs: Array.isArray(error.runs) ? (error.runs as FileReferenceSummary[]) : undefined,
      }
    } catch {
      /* Non-JSON error. */
    }
    throw new ApiError(message, response.status, extra)
  }
  return response.status === 204 ? (undefined as T) : (response.json() as Promise<T>)
}

function json(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }
}

export const api = {
  listRuns: () => request<RunListItem[]>('/runs'),
  getRun: (id: string) => request<Run>(`/runs/${id}`),
  createRun: (query: string, options?: RunOptions) =>
    request<Run>('/runs', json(options ? { query, options } : { query })),
  updateRun: (id: string, query: string, options?: RunOptions) =>
    request<Run>(`/runs/${id}`, {
      ...json(options ? { query, options } : { query }),
      method: 'PATCH',
    }),
  deleteRun: (id: string) => request<void>(`/runs/${id}`, { method: 'DELETE' }),
  cancelRun: (id: string) => request<Run>(`/runs/${id}/cancel`, { method: 'POST' }),
  retryRun: (id: string, autoStart = true) =>
    request<Run>(`/runs/${id}/retry`, json({ auto_start: autoStart })),
  startRun: (id: string) => request(`/runs/${id}/start`, { method: 'POST' }),
  resumeRun: (id: string, body: ResumeBody) => request(`/runs/${id}/resume`, json(body)),
  getReport: (id: string) => request<{ markdown: string }>(`/runs/${id}/report`),
  getMetrics: (id: string) => request<RunMetrics>(`/runs/${id}/metrics`),
  upload: (id: string, file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<FileItem>(`/runs/${id}/files`, { method: 'POST', body })
  },
  attachFiles: (id: string, fileIds: string[]) =>
    request<FileItem[]>(`/runs/${id}/files/attach`, json({ file_ids: fileIds })),
  detachFile: (id: string, fileId: string) =>
    request<void>(`/runs/${id}/files/${encodeURIComponent(fileId)}`, { method: 'DELETE' }),
  listFiles: () => request<LibraryFileItem[]>('/files'),
  uploadLibraryFile: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<LibraryFileItem>('/files', { method: 'POST', body })
  },
  deleteLibraryFile: (fileId: string, force = false) =>
    request<DeleteFileResult>(
      `/files/${encodeURIComponent(fileId)}${force ? '?force=true' : ''}`,
      { method: 'DELETE' },
    ),
  exportUrl: (id: string, format: 'pdf' | 'markdown') => `/api/runs/${id}/export/${format}`,
}
