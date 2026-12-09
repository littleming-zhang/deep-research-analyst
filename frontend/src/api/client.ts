import type {
  ApplyPatchesResponse,
  DataAuditReport,
  DeleteFileResult,
  DemoPackResponse,
  FileItem,
  FileReferenceSummary,
  LibraryFileItem,
  MetricDictionary,
  PptDeckPreview,
  PptSkill,
  PptTemplateMeta,
  ResumeBody,
  Run,
  RunListItem,
  RunMetrics,
  RunOptions,
  SectionDrilldownResponse,
  SelectionAnchor,
  SelectionChatResponse,
  SurgicalPatch,
  WhatIfResponse,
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
  exportUrl: (id: string, format: 'pdf' | 'markdown' | 'docx' | 'excel' | 'pptx') =>
    `/api/runs/${id}/export/${format}`,
  listPptSkills: () =>
    request<{ skills: PptSkill[]; templates: PptTemplateMeta[] }>('/ppt/skills'),
  uploadPptTemplate: (file: File, name = '') => {
    const body = new FormData()
    body.append('file', file)
    if (name.trim()) body.append('name', name.trim())
    return request<PptTemplateMeta>('/ppt/templates', { method: 'POST', body })
  },
  deletePptTemplate: (templateId: string) =>
    request<{ deleted: boolean; template_id: string }>(
      `/ppt/templates/${encodeURIComponent(templateId)}`,
      { method: 'DELETE' },
    ),
  previewPpt: (
    runId: string,
    payload: {
      skill_id: string
      custom_prompt?: string
      slide_count?: number | null
    },
  ) => request<PptDeckPreview>(`/runs/${runId}/ppt/preview`, json(payload)),
  exportPptx: async (
    runId: string,
    payload: {
      skill_id: string
      custom_prompt?: string
      template_id?: string | null
      slide_count?: number | null
      deck_override?: PptDeckPreview | null
    },
  ): Promise<Blob> => {
    const response = await fetch(`/api/runs/${runId}/export/pptx`, json(payload))
    if (!response.ok) {
      let msg = `导出 PPT 失败（${response.status}）`
      try {
        const err = await response.json()
        if (typeof err.detail === 'string') msg = err.detail
      } catch {
        /* ignore */
      }
      throw new ApiError(msg, response.status)
    }
    return response.blob()
  },
  selectionChat: (
    runId: string,
    payload: {
      selections: SelectionAnchor[]
      instruction: string
      mode?: 'auto' | 'ask' | 'edit'
      offline_note?: string
      allow_web_search?: boolean
      history?: { role: 'user' | 'assistant'; content: string }[]
    },
  ) => request<SelectionChatResponse>(`/runs/${runId}/selection-chat`, json(payload)),
  applyPatches: (runId: string, patches: SurgicalPatch[]) =>
    request<ApplyPatchesResponse>(
      `/runs/${runId}/apply-patches`,
      json({
        patches: patches.map((p) => ({
          patch_id: p.patch_id,
          selection_id: p.selection_id,
          section_title: p.section_title,
          original_text: p.original_text,
          replacement_text: p.replacement_text,
          context_before: p.context_before,
          context_after: p.context_after,
        })),
      }),
    ),
  undoReport: (runId: string) =>
    request<{ updated_report_markdown: string; undo_depth: number }>(
      `/runs/${runId}/undo-report`,
      { method: 'POST' },
    ),
  getMetricDictionary: (domainId = 'saas_ops') =>
    request<MetricDictionary>(`/domain/metrics?domain_id=${encodeURIComponent(domainId)}`),
  loadDemoPack: (sourceMode: 'sqlite' | 'csv' = 'sqlite', domainId = 'saas_ops') =>
    request<DemoPackResponse>(
      '/domain/load-demo-pack',
      json({ domain_id: domainId, source_mode: sourceMode, include_docs: true }),
    ),
  auditPreview: (fileIds: string[], domainId = 'saas_ops') =>
    request<DataAuditReport>(
      '/domain/audit-preview',
      json({ domain_id: domainId, file_ids: fileIds }),
    ),
  simulateWhatIf: (
    runId: string,
    params: {
      outsource_region: string
      target_outsource_ratio: number
      retain_ka_count: number
      discount_region: string
      target_discount_rate: number
    },
  ) => request<WhatIfResponse>(`/runs/${runId}/what-if`, json(params)),
  sectionDrilldown: (
    runId: string,
    payload: {
      section_title: string
      section_content: string
      question: string
      offline_note?: string
      rewrite_section?: boolean
    },
  ) => request<SectionDrilldownResponse>(`/runs/${runId}/drilldown`, json(payload)),
}
