import { useEffect, useState } from 'react'
import {
  BarChart3,
  BookOpen,
  Check,
  Code2,
  Copy,
  ExternalLink,
  Globe,
  Quote,
  X,
} from 'lucide-react'
import type { EvidenceNote } from '../../api/contracts'

type Props = {
  notes: EvidenceNote[]
  selectedSourceId: string | null
  highlightedClaimId?: string | null
  open: boolean
  onSelect: (sourceId: string | null) => void
  onClose: () => void
}

const AGENT_META: Record<
  EvidenceNote['agent_type'],
  { label: string; badgeClass: string }
> = {
  web: { label: '联网调研', badgeClass: 'evidence-agent-web' },
  rag: { label: '文档研究', badgeClass: 'evidence-agent-rag' },
  data_analysis: { label: '数据分析', badgeClass: 'evidence-agent-data' },
}

const CREDIBILITY_LABELS: Record<string, string> = {
  authoritative: '权威来源',
  reputable: '主流来源',
  standard: '一般来源',
  low: '低质来源',
}

function extractUrls(text: string): string[] {
  const matches = text.match(/https?:\/\/[^\s,;)\]]+/g)
  return matches ? [...new Set(matches)] : []
}

export function EvidenceDrawer({
  notes,
  selectedSourceId,
  highlightedClaimId = null,
  open,
  onSelect,
  onClose,
}: Props) {
  const [filter, setFilter] = useState<'all' | EvidenceNote['agent_type']>('all')
  const [copiedId, setCopiedId] = useState<string | null>(null)

  useEffect(() => {
    if (!open || !highlightedClaimId) return
    const timer = window.setTimeout(() => {
      const el = document.getElementById(`claim-card-${highlightedClaimId}`)
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' })
      }
    }, 60)
    return () => window.clearTimeout(timer)
  }, [open, highlightedClaimId])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open, onClose])

  useEffect(() => {
    if (selectedSourceId) {
      setFilter('all')
    }
  }, [selectedSourceId])

  if (!open) return null

  const visibleNotes = selectedSourceId
    ? notes.filter((note) => note.source_id === selectedSourceId)
    : filter === 'all'
      ? notes
      : notes.filter((note) => note.agent_type === filter)

  async function copyCode(sourceId: string, code: string) {
    try {
      await navigator.clipboard.writeText(code)
      setCopiedId(sourceId)
      window.setTimeout(() => setCopiedId((prev) => (prev === sourceId ? null : prev)), 1800)
    } catch {
      /* Clipboard unavailable. */
    }
  }

  return (
    <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="证据溯源面板">
      <button
        type="button"
        className="drawer-scrim"
        aria-label="关闭证据面板"
        onClick={onClose}
      />
      <aside className="evidence-drawer">
        <div className="evidence-drawer-head">
          <div>
            <span className="eyebrow">证据溯源</span>
            <h2>
              {selectedSourceId ? `引用详情 [${selectedSourceId}]` : `全部研究证据（${notes.length}）`}
            </h2>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label="关闭证据面板"
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </div>

        <div className="evidence-drawer-bar">
          {selectedSourceId ? (
            <button
              type="button"
              className="button button-subtle button-compact"
              onClick={() => onSelect(null)}
            >
              查看全部 {notes.length} 条证据
            </button>
          ) : (
            <div className="evidence-filter-tabs" role="tablist" aria-label="按来源筛选">
              {(
                [
                  ['all', `全部 (${notes.length})`],
                  ['web', `联网 (${notes.filter((n) => n.agent_type === 'web').length})`],
                  ['rag', `文档 (${notes.filter((n) => n.agent_type === 'rag').length})`],
                  [
                    'data_analysis',
                    `数据 (${notes.filter((n) => n.agent_type === 'data_analysis').length})`,
                  ],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={filter === key}
                  className={`evidence-tab ${filter === key ? 'active' : ''}`}
                  onClick={() => setFilter(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="evidence-drawer-body">
          {visibleNotes.length === 0 ? (
            <div className="evidence-empty">未找到对应的证据记录。</div>
          ) : (
            visibleNotes.map((note) => {
              const meta = AGENT_META[note.agent_type]
              const refUrls = extractUrls(note.source_ref)
              return (
                <article key={note.source_id} className="evidence-card">
                  <div className="evidence-card-head">
                    <span className="evidence-source-id">[{note.source_id}]</span>
                    <span className={`evidence-agent-badge ${meta.badgeClass}`}>
                      {note.agent_type === 'web' ? (
                        <Globe size={12} />
                      ) : note.agent_type === 'rag' ? (
                        <BookOpen size={12} />
                      ) : (
                        <BarChart3 size={12} />
                      )}
                      {meta.label}
                    </span>
                    <span className="evidence-task-id">任务 {note.task_id}</span>
                  </div>

                  <div className="evidence-section">
                    <h3>核心发现</h3>
                    <p className="evidence-findings">{note.key_findings}</p>
                  </div>

                  {note.source_ref && (
                    <div className="evidence-section">
                      <h3>原始来源</h3>
                      {refUrls.length > 0 ? (
                        <ul className="evidence-url-list">
                          {refUrls.map((url) => (
                            <li key={url}>
                              <a href={url} target="_blank" rel="noopener noreferrer">
                                <ExternalLink size={12} /> {url}
                              </a>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="evidence-ref-text">{note.source_ref}</p>
                      )}
                    </div>
                  )}

                  {note.grounded_claims && note.grounded_claims.length > 0 && (
                    <div className="evidence-section">
                      <h3>逐条溯源声明（{note.grounded_claims.length}）</h3>
                      <div className="evidence-claim-list">
                        {note.grounded_claims.map((item, idx) => {
                          const cid = item.claim_id || `${note.source_id}_c${idx + 1}`
                          const isHighlighted = highlightedClaimId === cid
                          return (
                          <div
                            key={cid}
                            id={`claim-card-${cid}`}
                            className={`evidence-claim-item ${isHighlighted ? 'is-highlighted' : ''}`}
                          >
                            <div className="evidence-claim-head">
                              <span className="evidence-claim-id-tag">[{cid}]</span>
                              {isHighlighted && (
                                <span className="evidence-claim-focus-pill">当前定位片段</span>
                              )}
                            </div>
                            <p className="evidence-claim-text">{item.claim}</p>
                            {item.evidence_text && (
                              <blockquote className="evidence-quote">
                                <Quote size={12} />
                                <span>{item.evidence_text}</span>
                              </blockquote>
                            )}
                            {item.derived_reasoning && (
                              <p className="evidence-reasoning">推导：{item.derived_reasoning}</p>
                            )}
                            <div className="evidence-claim-meta">
                              {item.url && (
                                <a href={item.url} target="_blank" rel="noopener noreferrer">
                                  <ExternalLink size={11} /> {item.title || item.url}
                                </a>
                              )}
                              {item.file_id && !item.url && <span>文档 {item.file_id}</span>}
                              {item.section_path && <span>{item.section_path}</span>}
                              {typeof item.page_number === 'number' && (
                                <span>第 {item.page_number} 页</span>
                              )}
                              {item.published_date && <span>{item.published_date}</span>}
                              {item.credibility_tier && (
                                <span>
                                  {CREDIBILITY_LABELS[item.credibility_tier] ||
                                    item.credibility_tier}
                                </span>
                              )}
                            </div>
                          </div>
                          )
                        })}
                      </div>
                    </div>
                  )}

                  {(!note.grounded_claims || note.grounded_claims.length === 0) &&
                    note.raw_quotes &&
                    note.raw_quotes.length > 0 && (
                      <div className="evidence-section">
                        <h3>原文摘录 / 执行输出</h3>
                        <div className="evidence-raw-quotes">
                          {note.raw_quotes.map((quote, idx) => (
                            <pre key={idx}>{quote}</pre>
                          ))}
                        </div>
                      </div>
                    )}

                  {note.generated_code && (
                    <div className="evidence-section">
                      <div className="evidence-code-head">
                        <h3>
                          <Code2 size={13} /> 沙箱执行代码
                        </h3>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => void copyCode(note.source_id, note.generated_code || '')}
                        >
                          {copiedId === note.source_id ? (
                            <>
                              <Check size={12} /> 已复制
                            </>
                          ) : (
                            <>
                              <Copy size={12} /> 复制代码
                            </>
                          )}
                        </button>
                      </div>
                      <pre className="evidence-code-block">{note.generated_code}</pre>
                    </div>
                  )}
                </article>
              )
            })
          )}
        </div>
      </aside>
    </div>
  )
}
