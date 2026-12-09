import { useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  ShieldCheck,
  Sliders,
  Users,
} from 'lucide-react'
import type { KpiCard, OpsAnalysisSnapshot } from '../../api/contracts'
import { WhatIfPanel } from './WhatIfPanel'

type Props = {
  runId: string
  snapshot: OpsAnalysisSnapshot
  bpOfflineNotes?: string
  onInspectMetric: (metricId: string) => void
}

const HEADLINE_KPI_IDS = [
  'revenue',
  'gross_margin',
  'operating_profit',
  'outsource_cost_ratio',
  'ndr',
  'delivery_manday_overrun_ratio',
]

function formatKpiVal(kpi: KpiCard): string {
  if (kpi.unit === '%') return `${(kpi.actual * 100).toFixed(2)}%`
  if (kpi.unit === '折(小数)') return `${(kpi.actual * 10).toFixed(2)} 折`
  return `${kpi.actual.toLocaleString('zh-CN', { maximumFractionDigits: 2 })} ${kpi.unit}`
}

function formatKpiSub(kpi: KpiCard): string {
  if (kpi.attainment !== null && kpi.attainment !== undefined) {
    return `预算达成 ${(kpi.attainment * 100).toFixed(2)}%`
  }
  if (kpi.vs_budget !== null && kpi.vs_budget !== undefined) {
    return kpi.unit === '%'
      ? `vs 预算 ${kpi.vs_budget >= 0 ? '+' : ''}${(kpi.vs_budget * 100).toFixed(2)} pct`
      : `vs 预算 ${kpi.vs_budget >= 0 ? '+' : ''}${kpi.vs_budget.toFixed(1)}`
  }
  if (kpi.qoq_change !== null && kpi.qoq_change !== undefined) {
    return `环比 ${kpi.qoq_change >= 0 ? '+' : ''}${(kpi.qoq_change * 100).toFixed(1)}%`
  }
  return `口径：${kpi.layer}`
}

const lightLabels = { green: '健康', yellow: '预警', red: '红灯' }

export function ExecutiveDashboard({ runId, snapshot, bpOfflineNotes, onInspectMetric }: Props) {
  const [tab, setTab] = useState<'anomalies' | 'ka' | 'whatif' | 'audit'>('anomalies')
  const [expandedAnomaly, setExpandedAnomaly] = useState<string | null>(null)

  const headlineKpis = HEADLINE_KPI_IDS.map((id) =>
    snapshot.executive_kpis.find((k) => k.metric_id === id),
  ).filter((k): k is KpiCard => Boolean(k))

  return (
    <section className="exec-dashboard" aria-label="高管 1 分钟经营驾驶舱">
      <div className="exec-dash-head">
        <div>
          <span className="eyebrow">
            EXECUTIVE SCORECARD · {snapshot.company} · {snapshot.analysis_quarter}
          </span>
          <h2>高管 1 分钟经营驾驶舱</h2>
        </div>
        <div className="exec-dash-badges">
          <span className="source-badge">{snapshot.source_label}</span>
          <span className={`audit-pill audit-${snapshot.audit.overall_status}`}>
            <ShieldCheck size={13} />
            {snapshot.audit.tables_loaded}/{snapshot.audit.tables_expected} 表勾稽
            {snapshot.audit.overall_status === 'passed' ? '通过' : '提醒'}
          </span>
        </div>
      </div>

      {bpOfflineNotes && (
        <div className="bp-notes-banner">
          <strong>财务 BP 线下核实补录已生效：</strong>
          <span>{bpOfflineNotes}</span>
        </div>
      )}

      <div className="kpi-card-grid">
        {headlineKpis.map((kpi) => (
          <article key={kpi.metric_id} className={`kpi-card light-${kpi.traffic_light}`}>
            <div className="kpi-card-top">
              <span className="kpi-name">{kpi.name}</span>
              <div className="kpi-card-actions">
                <span className={`light-pill light-${kpi.traffic_light}`}>
                  {lightLabels[kpi.traffic_light]}
                </span>
                <button
                  type="button"
                  className="kpi-help-btn"
                  title={`查看 ${kpi.name} 口径公式与防混淆说明`}
                  onClick={() => onInspectMetric(kpi.metric_id)}
                >
                  <HelpCircle size={14} />
                </button>
              </div>
            </div>
            <div className="kpi-value">{formatKpiVal(kpi)}</div>
            <div className="kpi-sub">{formatKpiSub(kpi)}</div>
          </article>
        ))}
      </div>

      <div className="exec-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'anomalies'}
          className={`exec-tab ${tab === 'anomalies' ? 'active' : ''}`}
          onClick={() => setTab('anomalies')}
        >
          <AlertTriangle size={14} /> 异常穿透与均值陷阱 ({snapshot.anomalies.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'ka'}
          className={`exec-tab ${tab === 'ka' ? 'active' : ''}`}
          onClick={() => setTab('ka')}
        >
          <Users size={14} /> Q4 高危 KA 保盘 ({snapshot.q4_at_risk_kas.length} 家 /{' '}
          {snapshot.q4_at_risk_ka_total_arr_wan.toFixed(0)} 万)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'whatif'}
          className={`exec-tab ${tab === 'whatif' ? 'active' : ''}`}
          onClick={() => setTab('whatif')}
        >
          <Sliders size={14} /> What-If 止血推演器
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'audit'}
          className={`exec-tab ${tab === 'audit' ? 'active' : ''}`}
          onClick={() => setTab('audit')}
        >
          <CheckCircle2 size={14} /> 数据体检证书
        </button>
      </div>

      <div className="exec-tab-panel">
        {tab === 'anomalies' && (
          <div className="exec-anomalies-wrap">
            <div className="region-strip">
              {snapshot.regions.map((r) => (
                <div key={r.region} className={`region-mini light-${r.revenue_light}`}>
                  <div className="region-mini-head">
                    <strong>{r.region}</strong>
                    <span className={`light-pill light-${r.revenue_light}`}>
                      达成 {(r.budget_attainment_rev * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="region-mini-nums">
                    <span>营收 {r.revenue_wan.toFixed(0)}万 ({r.revenue_gap_wan >= 0 ? '+' : ''}{r.revenue_gap_wan.toFixed(0)})</span>
                    <span>毛利 {(r.gross_margin * 100).toFixed(1)}% · 外包 {(r.outsource_cost_ratio * 100).toFixed(1)}%</span>
                    <span>NDR {(r.ndr * 100).toFixed(1)}% · 折扣 {(r.avg_discount_rate * 10).toFixed(2)}折</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="anomaly-cards">
              {snapshot.anomalies.map((anom) => {
                const isOpen = expandedAnomaly === anom.anomaly_id
                return (
                  <div key={anom.anomaly_id} className={`anomaly-card severity-${anom.severity}`}>
                    <div className="anomaly-card-head">
                      <div>
                        <span className={`sev-badge severity-${anom.severity}`}>
                          {anom.severity === 'critical' ? '严重红灯' : '高优预警'}
                        </span>
                        <strong>{anom.headline}</strong>
                      </div>
                      {anom.drilldown_evidence.length > 0 && (
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => setExpandedAnomaly(isOpen ? null : anom.anomaly_id)}
                        >
                          {isOpen ? '收起穿透' : `查看底层明细 (${anom.drilldown_evidence.length})`}
                          {isOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                        </button>
                      )}
                    </div>
                    <p>{anom.quantified_impact}</p>
                    {isOpen && anom.drilldown_evidence.length > 0 && (
                      <div className="mini-table-scroll">
                        <table className="mini-data-table">
                          <thead>
                            <tr>
                              {Object.keys(anom.drilldown_evidence[0]).map((col) => (
                                <th key={col}>{col}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {anom.drilldown_evidence.map((row, idx) => (
                              <tr key={idx}>
                                {Object.keys(anom.drilldown_evidence[0]).map((col) => (
                                  <td key={col}>
                                    {typeof row[col] === 'object' && row[col] !== null
                                      ? JSON.stringify(row[col])
                                      : String(row[col] ?? '')}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        )}

        {tab === 'ka' && (
          <div className="mini-table-scroll">
            <table className="mini-data-table ka-table">
              <thead>
                <tr>
                  <th>客户名称</th>
                  <th>大区 / 产品线</th>
                  <th>风险 ARR</th>
                  <th>合同到期日</th>
                  <th>健康度</th>
                  <th>近90天P1工单</th>
                  <th>竞品介入</th>
                  <th>责任销售</th>
                </tr>
              </thead>
              <tbody>
                {snapshot.q4_at_risk_kas.map((ka) => (
                  <tr key={ka.customer_id}>
                    <td>
                      <strong>{ka.customer_name}</strong>
                      <div className="muted-sub">{ka.customer_id} · {ka.industry}</div>
                    </td>
                    <td>{ka.region} / {ka.product_line}</td>
                    <td className="num-strong">{ka.arr_wan.toFixed(1)} 万</td>
                    <td>{ka.renewal_date}</td>
                    <td>
                      <span className="light-pill light-red">{ka.health_score} 分</span>
                    </td>
                    <td>{ka.p1_tickets_90d} 次</td>
                    <td>{ka.competitor_involved !== '无' ? <span className="competitor-tag">{ka.competitor_involved}</span> : '无'}</td>
                    <td>{ka.account_owner}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'whatif' && <WhatIfPanel runId={runId} snapshot={snapshot} />}

        {tab === 'audit' && (
          <div className="audit-cert-list">
            <div className="audit-cert-meta">
              <span>数据源：{snapshot.audit.source_label}</span>
              <span>已载入表：{snapshot.audit.tables_loaded} / {snapshot.audit.tables_expected}</span>
              <span>总记录数：{snapshot.audit.total_rows.toLocaleString()} 行</span>
              <span>已关账周期：{snapshot.audit.available_quarters.join(', ')}</span>
            </div>
            <ul>
              {snapshot.audit.checks.map((chk) => (
                <li key={chk.check_id} className={`audit-row status-${chk.status}`}>
                  <strong>{chk.title}</strong>
                  <span>{chk.detail}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  )
}
