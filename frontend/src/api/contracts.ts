export type FileType = 'pdf' | 'markdown' | 'text' | 'csv' | 'excel'

export type FileItem = {
  file_id: string
  filename: string
  file_type: FileType
  size: number
  deduplicated?: boolean
}

export type LibraryFileItem = {
  file_id: string
  content_hash: string
  filename: string
  file_type: FileType
  size: number
  created_at: string
  run_count: number
  active_run_count: number
  indexed: boolean
  deduplicated?: boolean
}

export type FileReferenceSummary = {
  run_id: string
  query: string
  status: RunStatus
}

export type DeleteFileResult = {
  file_id: string
  deleted_chunks: number
  detached_runs: number
}

export type PlanTask = {
  task_id: string
  section_title: string
  query: string
  agent_type: 'web' | 'rag' | 'data_analysis'
  target_file_ids: string[]
}

export type ClarificationInterrupt = {
  type: 'clarification'
  message: string
  questions: string[]
}

export type PlanInterrupt = {
  type: 'plan_approval'
  message: string
  report_outline: string[]
  plan_tasks: PlanTask[]
}

export type RunStatus =
  | 'draft'
  | 'queued'
  | 'running'
  | 'waiting_clarification'
  | 'waiting_plan'
  | 'completed'
  | 'failed'
  | 'cancelled'

export type RunOptions = {
  enable_clarifier?: boolean | null
  enable_plan_approval?: boolean | null
  max_revisions?: number | null
  report_language?: 'zh-CN' | 'en-US' | null
}

export type GroundedClaim = {
  claim: string
  evidence_text: string
  derived_reasoning?: string
  file_id?: string
  chunk_id?: string
  section_path?: string
  page_number?: number | null
  url?: string
  title?: string
  published_date?: string
  credibility_tier?: string
  source_query?: string
  relevance_score?: number | null
}

export type EvidenceNote = {
  source_id: string
  task_id: string
  agent_type: 'web' | 'rag' | 'data_analysis'
  source_ref: string
  key_findings: string
  raw_quotes: string[]
  grounded_claims: GroundedClaim[]
  chart_paths: string[]
  generated_code?: string
  status: 'found' | 'partial' | 'not_found' | 'error'
}

export type ModelMetric = {
  calls: number
  errors: number
  input_tokens: number
  output_tokens: number
  cache_hit_tokens: number
  cache_miss_tokens: number
  total_tokens: number
  latency_ms: number
  cost: number
}

export type NodeMetric = {
  calls: number
  errors: number
  duration_ms: number
  llm_calls: number
  input_tokens: number
  output_tokens: number
  cache_hit_tokens: number
  total_tokens: number
  cost: number
}

export type ToolMetric = {
  calls: number
  errors: number
  units: number
  duration_ms: number
  cost: number
}

export type FallbackEvent = {
  service: string
  from_provider: string
  to_provider: string
  reason: string
  timestamp: string
}

export type RunMetrics = {
  run_id: string
  currency: string
  segments: number
  total_duration_ms: number
  total_cost: number
  llm_cost: number
  tools_cost: number
  tool_calls_total: number
  cache_hit_rate: number
  llm: ModelMetric & { by_model: Record<string, ModelMetric> }
  nodes: Record<string, NodeMetric>
  tools: Record<string, ToolMetric>
  fallbacks: FallbackEvent[]
  updated_at: string
}

export type Run = {
  id: string
  query: string
  status: RunStatus
  created_at: string
  updated_at: string
  error: string | null
  files: FileItem[]
  interrupt: ClarificationInterrupt | PlanInterrupt | null
  report_outline: string[]
  plan_tasks: PlanTask[]
  research_notes?: EvidenceNote[]
  report: string
  citation_errors: string[]
  options?: RunOptions
  metrics?: RunMetrics | null
}

export type RunListItem = Pick<
  Run,
  'id' | 'query' | 'status' | 'created_at' | 'updated_at' | 'error'
>

export type RunEvent = {
  seq: number
  event: string
  payload: Record<string, unknown>
}

export type ResumeBody =
  | {
      kind: 'clarification'
      answers: { question: string; answer: string; selected: boolean }[]
      additional_notes: string
    }
  | {
      kind: 'plan_approval'
      approved: boolean
      feedback?: string
      report_outline?: string[]
      plan_tasks?: PlanTask[]
    }
