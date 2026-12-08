import { Activity, AlertTriangle, Clock, Coins, Cpu, Wrench } from 'lucide-react'
import type { RunMetrics } from '../../api/contracts'

const NODE_LABELS: Record<string, string> = {
  preprocessor: '资料准备',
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
  plan_queries: '规划检索词',
  search_and_rank: '联网检索排序',
  fetch_and_rerank: '正文抓取精排',
  route_documents: '文档目录路由',
  rewrite_queries: '查询改写扩展',
  retrieve: '混合检索召回',
  evaluate_evidence: '证据充分性自检',
  distill: '强溯源证据提炼',
  prepare_context: '数据准备',
  generate_code: '分析代码',
  execute_code: '运行分析',
  summarize: '整理发现',
}

const TOOL_LABELS: Record<string, string> = {
  'search.tavily': 'Tavily 搜索',
  'search.ddg': 'DuckDuckGo 搜索',
  'search.exa': 'Exa 语义搜索',
  'search.arxiv': 'arXiv 学术检索',
  'fetch.trafilatura': '本地网页抓取',
  'fetch.tavily_extract': 'Tavily 正文提取',
  'fetch.jina': 'Jina Reader',
  'rag.embedding': '向量化 Embedding',
  'rag.rerank': '精排 Rerank',
  'rag.vision': '视觉解析 VLM',
  'sandbox.execute': 'Docker 代码沙箱',
}

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0.0s'
  if (ms < 1000) return `${Math.round(ms)}ms`
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`
  const mins = Math.floor(ms / 60_000)
  const secs = ((ms % 60_000) / 1000).toFixed(0)
  return `${mins}m ${secs}s`
}

function formatCost(cost: number, currency: string): string {
  const symbol = currency === 'CNY' ? '¥' : currency === 'USD' ? '$' : `${currency} `
  if (cost <= 0) return `${symbol}0.0000`
  if (cost < 0.01) return `${symbol}${cost.toFixed(4)}`
  return `${symbol}${cost.toFixed(3)}`
}

type Props = { metrics: RunMetrics }

export function RunMetricsPanel({ metrics }: Props) {
  const nodeEntries = Object.entries(metrics.nodes || {})
  const modelEntries = Object.entries(metrics.llm?.by_model || {})
  const toolEntries = Object.entries(metrics.tools || {})
  const fallbacks = metrics.fallbacks || []
  const hitRatePct = ((metrics.cache_hit_rate || 0) * 100).toFixed(1)

  return (
    <section className="metrics-card" aria-label="运行观测与成本统计">
      <div className="metrics-summary-grid">
        <div className="metrics-kpi">
          <span className="metrics-kpi-label">
            <Clock size={14} /> 有效执行耗时
          </span>
          <strong>{formatDuration(metrics.total_duration_ms)}</strong>
          <small>{metrics.segments || 1} 个执行阶段</small>
        </div>
        <div className="metrics-kpi">
          <span className="metrics-kpi-label">
            <Cpu size={14} /> Token 用量
          </span>
          <strong>{(metrics.llm?.total_tokens || 0).toLocaleString()}</strong>
          <small>
            入 {(metrics.llm?.input_tokens || 0).toLocaleString()} / 出{' '}
            {(metrics.llm?.output_tokens || 0).toLocaleString()}（缓存 {hitRatePct}%）
          </small>
        </div>
        <div className="metrics-kpi">
          <span className="metrics-kpi-label">
            <Coins size={14} /> 估算费用
          </span>
          <strong>{formatCost(metrics.total_cost || 0, metrics.currency || 'CNY')}</strong>
          <small>
            LLM {formatCost(metrics.llm_cost || 0, metrics.currency || 'CNY')} · 工具{' '}
            {formatCost(metrics.tools_cost || 0, metrics.currency || 'CNY')}
          </small>
        </div>
        <div className="metrics-kpi">
          <span className="metrics-kpi-label">
            <Wrench size={14} /> 调用次数
          </span>
          <strong>
            {(metrics.llm?.calls || 0) + (metrics.tool_calls_total || 0)}
          </strong>
          <small>
            LLM {metrics.llm?.calls || 0} 次 · 外部工具 {metrics.tool_calls_total || 0} 次
          </small>
        </div>
      </div>

      {(nodeEntries.length > 0 || toolEntries.length > 0 || fallbacks.length > 0) && (
        <details className="metrics-details">
          <summary>
            <Activity size={14} /> 查看节点耗时、模型与工具明细
            {fallbacks.length > 0 && (
              <span className="metrics-fallback-badge">
                <AlertTriangle size={12} /> {fallbacks.length} 次降级
              </span>
            )}
          </summary>

          <div className="metrics-details-body">
            {nodeEntries.length > 0 && (
              <div className="metrics-table-wrap">
                <h3>各节点耗时与 LLM 消耗</h3>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th>节点</th>
                      <th>次数</th>
                      <th>耗时</th>
                      <th>LLM 调用</th>
                      <th>Token</th>
                      <th>估算费用</th>
                    </tr>
                  </thead>
                  <tbody>
                    {nodeEntries.map(([name, item]) => (
                      <tr key={name}>
                        <td>{NODE_LABELS[name] || name}</td>
                        <td>{item.calls}</td>
                        <td>{formatDuration(item.duration_ms)}</td>
                        <td>{item.llm_calls}</td>
                        <td>{item.total_tokens.toLocaleString()}</td>
                        <td>{formatCost(item.cost, metrics.currency || 'CNY')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {modelEntries.length > 0 && (
              <div className="metrics-table-wrap">
                <h3>模型用量分布</h3>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th>模型</th>
                      <th>调用</th>
                      <th>输入 / 缓存命中</th>
                      <th>输出</th>
                      <th>估算费用</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelEntries.map(([model, item]) => (
                      <tr key={model}>
                        <td>{model}</td>
                        <td>{item.calls}</td>
                        <td>
                          {item.input_tokens.toLocaleString()} /{' '}
                          {item.cache_hit_tokens.toLocaleString()}
                        </td>
                        <td>{item.output_tokens.toLocaleString()}</td>
                        <td>{formatCost(item.cost, metrics.currency || 'CNY')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {toolEntries.length > 0 && (
              <div className="metrics-table-wrap">
                <h3>外部工具与沙箱调用</h3>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th>服务</th>
                      <th>调用</th>
                      <th>失败</th>
                      <th>耗时</th>
                      <th>估算费用</th>
                    </tr>
                  </thead>
                  <tbody>
                    {toolEntries.map(([tool, item]) => (
                      <tr key={tool}>
                        <td>{TOOL_LABELS[tool] || tool}</td>
                        <td>{item.calls}</td>
                        <td>{item.errors}</td>
                        <td>{formatDuration(item.duration_ms)}</td>
                        <td>{formatCost(item.cost, metrics.currency || 'CNY')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {fallbacks.length > 0 && (
              <div className="metrics-fallbacks">
                <h3>服务降级记录</h3>
                <ul>
                  {fallbacks.map((fb, idx) => (
                    <li key={`${fb.timestamp}-${idx}`}>
                      <strong>{fb.service}</strong>：{fb.from_provider} → {fb.to_provider}
                      {fb.reason ? `（${fb.reason}）` : ''}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </details>
      )}
    </section>
  )
}
