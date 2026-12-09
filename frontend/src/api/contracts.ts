export type FileType = 'pdf' | 'markdown' | 'text' | 'csv' | 'excel' | 'sqlite'
export type WorkflowMode = 'general' | 'biz_ops'
export type BizPlaybook = 'mbr_qbr' | 'anomaly_diagnosis'
export type TrafficLight = 'green' | 'yellow' | 'red'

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

export type OutlineSection = {
  section_id: string
  title: string
  key_points: string[]
  writing_requirements: string
  locked?: boolean
}

export type PlanTask = {
  task_id: string
  section_title: string
  query: string
  agent_type: 'web' | 'rag' | 'data_analysis'
  target_file_ids: string[]
}

export type SentenceVerificationItem = {
  sentence_id: string
  sentence: string
  cited_ids: string[]
  verdict: 'supported' | 'exaggerated_or_contradicted' | 'unsupported' | 'uncited_fact'
  severity: 'ok' | 'warning' | 'error'
  reason: string
  suggested_fix: string
}

export type PptPalette = {
  bg: string
  cover_bg: string
  surface: string
  primary: string
  accent: string
  text: string
  muted: string
  cover_text: string
  border: string
  positive: string
  warning: string
  danger: string
}

export type PptSkill = {
  skill_id: string
  name: string
  tagline: string
  description: string
  best_for: string[]
  default_slide_count: number
  palette: PptPalette
  layout_highlights: string[]
}

export type PptTemplateMeta = {
  template_id: string
  name: string
  filename: string
  slide_width_in: number
  slide_height_in: number
  layouts: string[]
  created_at: string
}

export type PptSlidePreview = {
  slide_type: string
  title: string
  subtitle?: string
  bullets?: string[]
  kpi_items?: { label: string; value: string; delta?: string; status?: string }[]
  chart_key?: string
  callout?: string
  source_footer?: string
}

export type PptDeckPreview = {
  deck_title: string
  deck_subtitle: string
  style_notes: string
  slides: PptSlidePreview[]
}

export type SelectionAnchor = {
  id: string
  selected_text: string
  prefix: string
  suffix: string
  section_title: string
}

export type SurgicalPatch = {
  patch_id: string
  selection_id: string
  section_title: string
  original_text: string
  replacement_text: string
  context_before: string
  context_after: string
  change_reason: string
  verification_status: 'passed' | 'warning' | 'failed'
  verification_notes: string[]
}

export type WebSourceSnippet = {
  title: string
  url: string
  snippet: string
}

export type SelectionChatResponse = {
  intent: 'ask' | 'edit'
  answer_markdown: string
  drilldown_category: string
  supporting_rows: Record<string, unknown>[]
  rag_snippets: Record<string, unknown>[]
  web_sources: WebSourceSnippet[]
  patches: SurgicalPatch[]
  undo_depth: number
}

export type ApplyPatchesResponse = {
  applied_count: number
  updated_report_markdown: string
  undo_depth: number
}

export type AuditCheckItem = {
  check_id: string
  category: 'schema' | 'completeness' | 'reconciliation' | 'coverage'
  title: string
  status: 'passed' | 'warning' | 'failed'
  detail: string
  discrepancy: number
}

export type DataAuditReport = {
  source_kind: string
  source_label: string
  overall_status: 'passed' | 'warning' | 'failed'
  tables_loaded: number
  tables_expected: number
  total_rows: number
  latest_actual_quarter: string
  available_quarters: string[]
  has_yoy_baseline: boolean
  has_qoq_baseline: boolean
  has_budget_targets: boolean
  has_upcoming_renewals: boolean
  checks: AuditCheckItem[]
}

export type KpiCard = {
  metric_id: string
  name: string
  layer: string
  unit: string
  actual: number
  budget: number | null
  forecast: number | null
  prev_quarter: number | null
  prev_year: number | null
  attainment: number | null
  vs_budget: number | null
  qoq_change: number | null
  yoy_change: number | null
  traffic_light: TrafficLight
  formula: string
  source_tables: string[]
  anti_confusion: string
}

export type RegionSnapshot = {
  region: string
  revenue_wan: number
  budget_revenue_wan: number
  revenue_gap_wan: number
  budget_attainment_rev: number
  revenue_light: TrafficLight
  gross_profit_wan: number
  gross_margin: number
  budget_gross_margin: number
  gross_margin_vs_budget_pct: number
  gross_margin_light: TrafficLight
  outsource_cost_wan: number
  outsource_cost_ratio: number
  outsource_cost_qoq: number | null
  outsource_light: TrafficLight
  sales_expense_wan: number
  sales_expense_ratio: number
  operating_profit_wan: number
  cash_collection_ratio: number
  dso_days: number
  overdue_ar_60d_ratio: number
  delivery_manday_overrun_ratio: number
  revenue_per_hc_wan: number
  ndr: number
  ndr_light: TrafficLight
  grr: number
  new_customers: number
  new_acv_wan: number
  avg_discount_rate: number
  discount_light: TrafficLight
}

export type AnomalyBrief = {
  anomaly_id: string
  category: string
  severity: 'critical' | 'high' | 'medium'
  region: string
  product_line: string
  metric_id: string
  headline: string
  quantified_impact: string
  drilldown_evidence: Record<string, unknown>[]
  suggested_rag_queries: string[]
  requires_verification_if_unexplained: boolean
}

export type AtRiskKACard = {
  customer_id: string
  customer_name: string
  industry: string
  region: string
  product_line: string
  arr_wan: number
  renewal_date: string
  health_score: number
  p1_tickets_90d: number
  competitor_involved: string
  account_owner: string
  avg_seat_util_q3: number | null
  avg_resolve_hours_q3: number | null
}

export type WhatIfResult = {
  scenario_id: string
  title: string
  assumptions: Record<string, unknown>
  incremental_gp_wan: number
  incremental_arr_wan: number
  new_region_gm: number | null
  new_company_gm: number | null
  company_gm_uplift_pct: number
  summary: string
}

export type WhatIfResponse = {
  run_id: string
  scenarios: WhatIfResult[]
  combined: {
    total_incremental_gp_wan: number
    total_incremental_arr_wan: number
    baseline_company_gm: number
    projected_company_gm: number
    projected_gm_uplift_pct: number
  }
}

export type OpsAnalysisSnapshot = {
  company: string
  analysis_quarter: string
  source_label: string
  audit: DataAuditReport
  executive_kpis: KpiCard[]
  regions: RegionSnapshot[]
  anomalies: AnomalyBrief[]
  q4_at_risk_kas: AtRiskKACard[]
  q4_at_risk_ka_total_arr_wan: number
  default_what_if: WhatIfResult[]
  chart_paths?: Record<string, string>
}

export type MetricDefinition = {
  id: string
  name: string
  layer: string
  formula: string
  source_tables: string[]
  aggregation: string
  unit: string
  direction: string
  thresholds: {
    basis: string
    yellow: number
    red: number
    operator: 'lt' | 'gt'
  }
  anti_confusion: string
}

export type MetricDictionary = {
  domain_id: string
  domain_name: string
  company_default: string
  version: string
  currency: string
  default_analysis_quarter: string
  metrics: MetricDefinition[]
}

export type DemoPackResponse = {
  domain_id: string
  company: string
  default_quarter: string
  source_mode: 'sqlite' | 'csv'
  file_ids: string[]
  files: LibraryFileItem[]
  audit: DataAuditReport
}

export type SectionDrilldownResponse = {
  section_title: string
  question: string
  drilldown_category: string
  answer_markdown: string
  supporting_rows: Record<string, unknown>[]
  rag_snippets: Record<string, unknown>[]
  revised_section_markdown: string | null
  updated_report_markdown: string | null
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
  outline_sections?: OutlineSection[]
  plan_tasks: PlanTask[]
  ops_anomalies?: AnomalyBrief[]
  data_audit?: DataAuditReport | null
  bp_offline_notes?: string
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
  workflow_mode?: WorkflowMode | null
  biz_playbook?: BizPlaybook | null
  domain_id?: string | null
  analysis_quarter?: string | null
}

export type GroundedClaim = {
  claim_id?: string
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
  outline_sections?: OutlineSection[]
  plan_tasks: PlanTask[]
  research_notes?: EvidenceNote[]
  report: string
  citation_errors: string[]
  verification_findings?: SentenceVerificationItem[]
  options?: RunOptions
  metrics?: RunMetrics | null
  ops_snapshot?: OpsAnalysisSnapshot | null
  bp_offline_notes?: string
}

export type RunListItem = Pick<
  Run,
  'id' | 'query' | 'status' | 'created_at' | 'updated_at' | 'error' | 'options'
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
      bp_offline_notes?: string
      report_outline?: string[]
      outline_sections?: OutlineSection[]
      plan_tasks?: PlanTask[]
      target_section_ids?: string[]
      target_task_ids?: string[]
    }
