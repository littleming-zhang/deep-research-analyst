import { useState } from 'react'
import { LoaderCircle, SearchCode, Sparkles, X } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from '../../api/client'
import type { SectionDrilldownResponse } from '../../api/contracts'

type Props = {
  runId: string
  open: boolean
  sectionTitle: string
  sectionContent: string
  onClose: () => void
  onReportUpdated?: (markdown: string) => void
}

const QUICK_DRILLS = [
  '穿透华南 2024-09 销售费用突刺对应的总账凭证编号与金额',
  '列出华北所有未审批非标定制项目的人天与外包费用明细',
  '列出华北逾期 60 天以上应收账款明细',
  '列出 Q4 高危到期 KA 客户保盘名单与工单详情',
]

export function SectionDrilldownDrawer({
  runId,
  open,
  sectionTitle,
  sectionContent,
  onClose,
  onReportUpdated,
}: Props) {
  const [question, setQuestion] = useState('')
  const [offlineNote, setOfflineNote] = useState('')
  const [rewriteSection, setRewriteSection] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<SectionDrilldownResponse | null>(null)

  if (!open) return null

  async function submitDrilldown() {
    if (!question.trim() || loading) return
    setLoading(true)
    setError('')
    try {
      const res = await api.sectionDrilldown(runId, {
        section_title: sectionTitle,
        section_content: sectionContent,
        question: question.trim(),
        offline_note: offlineNote.trim(),
        rewrite_section: rewriteSection,
      })
      setResult(res)
      if (res.updated_report_markdown && onReportUpdated) {
        onReportUpdated(res.updated_report_markdown)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '局部下钻失败')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="evidence-drawer drilldown-drawer"
        role="dialog"
        aria-label="章节局部下钻追问"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-header">
          <div>
            <span className="eyebrow">SECTION DRILL-DOWN · 无需重跑全文</span>
            <h2>
              <SearchCode size={18} /> 局部穿透：{sectionTitle}
            </h2>
          </div>
          <button type="button" className="icon-button" aria-label="关闭下钻抽屉" onClick={onClose}>
            <X size={18} />
          </button>
        </div>

        <div className="drawer-body">
          <div className="drill-presets">
            <span className="preset-label">
              <Sparkles size={13} /> 常用穿透指令：
            </span>
            {QUICK_DRILLS.map((preset) => (
              <button
                key={preset}
                type="button"
                className={`preset-chip ${question === preset ? 'active' : ''}`}
                onClick={() => setQuestion(preset)}
              >
                {preset}
              </button>
            ))}
          </div>

          <label className="field-label" htmlFor="drilldown-question">
            你想针对本节穿透或追问什么？
          </label>
          <textarea
            id="drilldown-question"
            rows={3}
            className="drill-textarea"
            value={question}
            placeholder="例如：把华北外包费用下钻到具体违规项目编号、外包供应商与单价……"
            onChange={(e) => setQuestion(e.target.value)}
          />

          <label className="field-label" htmlFor="drilldown-offline">
            财务 BP 线下补充核实说明（可选）
          </label>
          <textarea
            id="drilldown-offline"
            rows={2}
            className="drill-textarea"
            value={offlineNote}
            placeholder="如有线下核实结论（例如确认某笔费用属于预付款），可填入并结合重写本节"
            onChange={(e) => setOfflineNote(e.target.value)}
          />

          <label className="biz-checkbox-field drill-rewrite-check">
            <input
              type="checkbox"
              checked={rewriteSection}
              onChange={(e) => setRewriteSection(e.target.checked)}
            />
            <span>同步将最新穿透/核实结论原地重写进本章节报告（持久化保存）</span>
          </label>

          <div className="drill-actions">
            <button
              type="button"
              className="button button-primary"
              disabled={loading || question.trim().length < 2}
              onClick={() => void submitDrilldown()}
            >
              {loading ? <LoaderCircle size={15} className="spin" /> : <SearchCode size={15} />}
              {rewriteSection ? '穿透并原地更新本节' : '立即穿透底层明细'}
            </button>
          </div>

          {error && <div className="inline-error">{error}</div>}

          {result && (
            <div className="drill-result">
              <div className="drill-result-meta">
                <span>穿透表：`{result.drilldown_category}`</span>
                <span>命中明细：{result.supporting_rows.length} 条</span>
                {result.updated_report_markdown && (
                  <span className="audit-pill audit-passed">已同步更新报告本章节</span>
                )}
              </div>

              <div className="drill-answer report-paper">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.answer_markdown}</ReactMarkdown>
              </div>

              {result.supporting_rows.length > 0 && (
                <div className="drill-table-block">
                  <strong>底层确定性明细表（前 {result.supporting_rows.length} 条）</strong>
                  <div className="mini-table-scroll">
                    <table className="mini-data-table">
                      <thead>
                        <tr>
                          {Object.keys(result.supporting_rows[0]).map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.supporting_rows.map((row, idx) => (
                          <tr key={idx}>
                            {Object.keys(result.supporting_rows[0]).map((col) => (
                              <td key={col}>{String(row[col] ?? '')}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </aside>
    </div>
  )
}
