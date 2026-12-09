import {
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  FileText,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  XCircle,
} from 'lucide-react'
import type { ResumeBody, Run, RunEvent } from '../../api/contracts'
import { ExecutiveDashboard } from '../bizops/ExecutiveDashboard'
import { ClarificationForm } from '../hitl/ClarificationForm'
import { PlanEditor } from '../hitl/PlanEditor'
import { ReportViewer } from '../report/ReportViewer'
import { RunMetricsPanel } from './RunMetricsPanel'
import { RunTimeline } from './RunTimeline'

type Props = {
  run: Run
  events: RunEvent[]
  reportDraft: string
  report: string
  busy: boolean
  onResume: (body: ResumeBody) => Promise<void>
  onCancel: (runId: string) => Promise<void>
  onRetry: (runId: string) => Promise<void>
  onDelete: (runId: string) => Promise<void>
  onInspectMetric: (metricId: string) => void
  onReportUpdated: (nextMarkdown: string) => void
}

const stateLabels: Record<Run['status'], string> = {
  draft: '准备中',
  queued: '排队中',
  running: '研究中',
  waiting_clarification: '等待澄清',
  waiting_plan: '等待确认计划',
  completed: '已完成',
  failed: '执行失败',
  cancelled: '已取消',
}

export function RunWorkspace({
  run,
  events,
  reportDraft,
  report,
  busy,
  onResume,
  onCancel,
  onRetry,
  onDelete,
  onInspectMetric,
  onReportUpdated,
}: Props) {
  const canCancel = ['queued', 'running', 'waiting_clarification', 'waiting_plan'].includes(
    run.status,
  )
  const canRetry = ['failed', 'cancelled', 'completed'].includes(run.status)
  const canDelete = !['queued', 'running'].includes(run.status)

  return (
    <div className="workspace-grid">
      <main className="workspace-main">
        <div className="run-heading">
          <div className="run-kicker">
            <span className="kicker-line" /> 当前研究 <span className="run-id">{run.id}</span>
          </div>
          <h1>{run.query}</h1>
          <div className="run-meta">
            <span className={`status-pill status-${run.status}`}>
              {run.status === 'running' || run.status === 'queued' ? (
                <LoaderCircle size={14} className="spin" />
              ) : run.status === 'completed' ? (
                <CheckCircle2 size={14} />
              ) : run.status === 'cancelled' ? (
                <XCircle size={14} />
              ) : null}
              {stateLabels[run.status]}
            </span>
            <span>{run.files.length} 份资料</span>
            <div className="run-actions">
              {canCancel && (
                <button
                  type="button"
                  className="button button-subtle button-compact"
                  disabled={busy}
                  onClick={() => void onCancel(run.id)}
                >
                  <Square size={13} /> 取消研究
                </button>
              )}
              {canRetry && (
                <button
                  type="button"
                  className="button button-subtle button-compact"
                  disabled={busy}
                  onClick={() => void onRetry(run.id)}
                >
                  <RotateCcw size={13} /> {run.status === 'completed' ? '重新研究' : '重试'}
                </button>
              )}
              {canDelete && (
                <button
                  type="button"
                  className="icon-button danger"
                  aria-label="删除此研究记录"
                  title="删除此研究记录"
                  disabled={busy}
                  onClick={() => void onDelete(run.id)}
                >
                  <Trash2 size={15} />
                </button>
              )}
            </div>
          </div>
        </div>
        {run.files.length > 0 && (
          <div className="run-files" aria-label="已上传资料">
            {run.files.map((file) => (
              <span key={file.file_id}>
                {['pdf', 'markdown', 'text'].includes(file.file_type) ? (
                  <FileText size={15} />
                ) : (
                  <FileSpreadsheet size={15} />
                )}
                {file.filename}
              </span>
            ))}
          </div>
        )}

        {run.interrupt?.type === 'clarification' && (
          <ClarificationForm interrupt={run.interrupt} busy={busy} onSubmit={onResume} />
        )}
        {run.interrupt?.type === 'plan_approval' && (
          <PlanEditor interrupt={run.interrupt} files={run.files} busy={busy} onSubmit={onResume} />
        )}

        {(run.status === 'running' || run.status === 'queued') && (
          <section className="running-panel" aria-live="polite">
            <div className="running-orbit">
              <Sparkles size={28} />
            </div>
            <span className="eyebrow">正在处理</span>
            <h2>{reportDraft ? '正在撰写报告' : '研究正在展开'}</h2>
            <p>
              {reportDraft
                ? '报告内容会逐步出现，完成校验后展示正式版本。'
                : '资料整理、检索、分析与核查会依次在右侧更新。'}
            </p>
            {reportDraft && <div className="draft-preview">{reportDraft.slice(-950)}</div>}
          </section>
        )}

        {run.status === 'failed' && (
          <div className="error-panel">
            <AlertCircle size={21} />
            <div>
              <h2>这次研究未能完成</h2>
              <p>{run.error || '请检查服务配置后重新发起研究。'}</p>
            </div>
          </div>
        )}
        {run.status === 'cancelled' && (
          <div className="cancelled-panel">
            <XCircle size={21} />
            <div>
              <h2>这次研究已取消</h2>
              <p>{run.error || '你可以点击上方「重试」复用原问题和资料重新发起研究。'}</p>
            </div>
          </div>
        )}
        {run.metrics && run.metrics.segments > 0 && <RunMetricsPanel metrics={run.metrics} />}
        {run.status === 'completed' && run.ops_snapshot && (
          <ExecutiveDashboard
            runId={run.id}
            snapshot={run.ops_snapshot}
            bpOfflineNotes={run.bp_offline_notes}
            onInspectMetric={onInspectMetric}
          />
        )}

        {run.status === 'completed' && (
          <ReportViewer
            runId={run.id}
            markdown={report || run.report}
            citationErrors={run.citation_errors}
            verificationFindings={run.verification_findings}
            researchNotes={run.research_notes}
            canDrilldown={Boolean(run.ops_snapshot)}
            onReportUpdated={onReportUpdated}
          />
        )}
      </main>
      <RunTimeline events={events} status={run.status} reportDraft={reportDraft} />
    </div>
  )
}
