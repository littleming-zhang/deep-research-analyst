import { Check, Circle, CircleAlert, LoaderCircle, Pause, Radio } from 'lucide-react'
import type { RunEvent, RunStatus } from '../../api/contracts'

type Props = { events: RunEvent[]; status: RunStatus; reportDraft: string }

const names: Record<string, string> = {
  preprocessor: '资料准备',
  biz_stage1: 'Stage 1 确定性算账与异常穿透',
  clarifier: '目标澄清',
  clarification_hitl: '澄清确认',
  planner: '研究规划',
  plan_approval_hitl: '计划确认',
  web_researcher: '联网调研',
  rag_researcher: '文档研究',
  data_analyst: '数据分析',
  critic: '证据复核',
  writer: '报告写作',
  verifier: '引用校验',
  // Web Researcher subgraph nodes
  plan_queries: '规划检索词',
  search_and_rank: '联网检索排序',
  fetch_and_rerank: '正文抓取精排',
  // RAG Researcher subgraph nodes
  route_documents: '文档目录路由',
  rewrite_queries: '查询改写扩展',
  retrieve: '混合检索召回',
  // Shared Web/RAG subgraph nodes
  evaluate_evidence: '证据充分性自检',
  distill: '强溯源证据提炼',
  // Data Analyst subgraph nodes
  prepare_context: '数据准备',
  generate_code: '分析代码',
  execute_code: '运行分析',
  summarize: '整理发现',
}

export function RunTimeline({ events, status, reportDraft }: Props) {
  const nodes = new Map<
    string,
    {
      name: string
      status: 'running' | 'completed' | 'failed'
      summary?: string
      durationMs?: number
      index: number
    }
  >()
  for (const event of events) {
    if (event.event.startsWith('node.') && event.payload.task_id) {
      const key = String(event.payload.task_id)
      const previous = nodes.get(key)
      const rawDuration = event.payload.duration_ms
      nodes.set(key, {
        name: String(event.payload.node || previous?.name || ''),
        status:
          event.event === 'node.failed'
            ? 'failed'
            : event.event === 'node.completed'
              ? 'completed'
              : previous?.status || 'running',
        summary: previous?.summary,
        durationMs: typeof rawDuration === 'number' ? rawDuration : previous?.durationMs,
        index: previous?.index ?? event.seq,
      })
    }
    if (event.event === 'node.output') {
      const name = String(event.payload.node || '')
      const target = [...nodes.values()].reverse().find((item) => item.name === name)
      if (target) target.summary = String(event.payload.summary || '')
    }
  }
  const items = [...nodes.values()].sort((a, b) => a.index - b.index)
  return (
    <aside className="timeline-panel" aria-label="执行进度">
      <div className="timeline-head">
        <div>
          <span className="eyebrow">执行过程</span>
          <h2>研究进度</h2>
        </div>
        <Radio size={18} className={status === 'running' ? 'radio-live' : ''} />
      </div>
      {items.length === 0 ? (
        <div className="timeline-empty">
          <Circle size={19} />
          <p>启动研究后，这里会逐步显示节点状态和执行结果。</p>
        </div>
      ) : (
        <ol className="timeline-list">
          {items.map((item, index) => (
            <li key={`${item.index}-${index}`} className={`timeline-item ${item.status}`}>
              <span className="timeline-mark">
                {item.status === 'completed' ? (
                  <Check size={13} />
                ) : item.status === 'failed' ? (
                  <CircleAlert size={15} />
                ) : (
                  <LoaderCircle size={14} />
                )}
              </span>
              <div>
                <strong>
                  {names[item.name] || item.name.replaceAll('_', ' ')}
                  {typeof item.durationMs === 'number' && item.durationMs > 0 && (
                    <span className="timeline-duration">
                      {item.durationMs < 1000
                        ? `${Math.round(item.durationMs)}ms`
                        : `${(item.durationMs / 1000).toFixed(1)}s`}
                    </span>
                  )}
                </strong>
                <small>
                  {item.summary ||
                    (item.status === 'running'
                      ? '正在执行…'
                      : item.status === 'failed'
                        ? '执行失败'
                        : '已完成')}
                </small>
              </div>
            </li>
          ))}
        </ol>
      )}
      {(status === 'waiting_clarification' || status === 'waiting_plan') && (
        <div className="timeline-wait">
          <Pause size={17} />
          等待你的确认
        </div>
      )}
      {status === 'running' && reportDraft && (
        <div className="timeline-writing">
          <span className="eyebrow">写作预览</span>
          <p>{reportDraft.slice(-220)}</p>
        </div>
      )}
    </aside>
  )
}
