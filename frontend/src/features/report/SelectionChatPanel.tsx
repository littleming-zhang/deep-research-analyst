import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ExternalLink,
  Globe,
  LoaderCircle,
  MessageSquareText,
  PencilLine,
  Send,
  ShieldCheck,
  Sparkles,
  Undo2,
  X,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from '../../api/client'
import type {
  SelectionAnchor,
  SelectionChatResponse,
  SurgicalPatch,
} from '../../api/contracts'

type Props = {
  runId: string
  open: boolean
  queue: SelectionAnchor[]
  onRemoveQueueItem: (id: string) => void
  onClearQueue: () => void
  onClose: () => void
  onReportUpdated?: (nextMarkdown: string) => void
}

type ThreadItem = {
  id: string
  role: 'user' | 'assistant'
  content: string
  selections?: SelectionAnchor[]
  response?: SelectionChatResponse
  appliedPatchIds?: string[]
}

export function SelectionChatPanel({
  runId,
  open,
  queue,
  onRemoveQueueItem,
  onClearQueue,
  onClose,
  onReportUpdated,
}: Props) {
  const [messages, setMessages] = useState<ThreadItem[]>([])
  const [input, setInput] = useState('')
  const [mode, setMode] = useState<'auto' | 'ask' | 'edit'>('auto')
  const [offlineNote, setOfflineNote] = useState('')
  const [showOfflineNote, setShowOfflineNote] = useState(false)
  const [allowWebSearch, setAllowWebSearch] = useState(true)
  const [loading, setLoading] = useState(false)
  const [applyingId, setApplyingId] = useState<string | null>(null)
  const [undoDepth, setUndoDepth] = useState(0)
  const [error, setError] = useState('')
  const endRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  if (!open) return null

  async function handleSend() {
    const text = input.trim()
    if (!text || loading) return

    const attached = [...queue]
    const userMsg: ThreadItem = {
      id: `u_${Date.now()}`,
      role: 'user',
      content: text,
      selections: attached,
    }
    const history = messages.slice(-8).map((m) => ({
      role: m.role,
      content: m.content,
    }))

    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setLoading(true)
    setError('')

    try {
      const res = await api.selectionChat(runId, {
        selections: attached,
        instruction: text,
        mode,
        offline_note: offlineNote.trim(),
        allow_web_search: allowWebSearch,
        history,
      })
      setUndoDepth(res.undo_depth)
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          content: res.answer_markdown,
          response: res,
          appliedPatchIds: [],
        },
      ])
      if (attached.length > 0 && res.intent === 'ask') {
        // Keep queue only if user didn't consume it, or clear cleanly after sending
        onClearQueue()
      } else if (attached.length > 0) {
        onClearQueue()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '追问或局部修改请求失败')
    } finally {
      setLoading(false)
    }
  }

  async function handleApplyPatches(msgId: string, patches: SurgicalPatch[]) {
    if (!patches.length || applyingId) return
    setApplyingId(msgId)
    setError('')
    try {
      const res = await api.applyPatches(runId, patches)
      setUndoDepth(res.undo_depth)
      if (onReportUpdated) {
        onReportUpdated(res.updated_report_markdown)
      }
      const appliedIds = patches.map((p) => p.patch_id)
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? {
                ...m,
                appliedPatchIds: Array.from(new Set([...(m.appliedPatchIds || []), ...appliedIds])),
              }
            : m,
        ),
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : '应用局部修改失败')
    } finally {
      setApplyingId(null)
    }
  }

  async function handleUndo() {
    if (undoDepth <= 0 || loading || applyingId) return
    setError('')
    try {
      const res = await api.undoReport(runId)
      setUndoDepth(res.undo_depth)
      if (onReportUpdated) {
        onReportUpdated(res.updated_report_markdown)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '撤销修改失败')
    }
  }

  return (
    <aside className="selection-chat-dock" aria-label="划词追问与局部修订侧边对话">
      <div className="selection-chat-head">
        <div>
          <span className="eyebrow">INLINE COPILOT · 精准局部修订</span>
          <h3>
            <MessageSquareText size={16} /> 划词追问与局部修改
          </h3>
        </div>
        <div className="selection-chat-head-actions">
          {undoDepth > 0 && (
            <button
              type="button"
              className="button button-subtle button-compact"
              title="撤销上一次局部应用到正文的修改"
              onClick={() => void handleUndo()}
            >
              <Undo2 size={13} /> 撤销 ({undoDepth})
            </button>
          )}
          <button
            type="button"
            className="icon-button"
            aria-label="关闭侧边对话"
            onClick={onClose}
          >
            <X size={17} />
          </button>
        </div>
      </div>

      <div className="selection-chat-tip">
        在左侧报告正文按住鼠标左键划选任意段落、句子或单个数字，松开点击「添加到对话」即可加入下方队列（支持连续添加多处）。
      </div>

      <div className="selection-chat-messages">
        {messages.length === 0 ? (
          <div className="selection-chat-empty">
            <Sparkles size={20} />
            <p>
              <strong>直接划选正文开始对话</strong>
              <br />
              • 追问数据来源 / 底层明细 / 竞品最新动态（支持按需联网）
              <br />• 对选中的一段话或单个数字生成 Diff 预览并原地精准替换（绝不改动其他正文）
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className={`chat-bubble chat-${msg.role}`}>
              {msg.selections && msg.selections.length > 0 && (
                <div className="chat-attached-quotes">
                  {msg.selections.map((sel) => (
                    <div key={sel.id} className="chat-attached-chip">
                      <span>{sel.section_title || '引用片段'}</span>
                      <q>{sel.selected_text.slice(0, 90)}</q>
                    </div>
                  ))}
                </div>
              )}

              <div className="chat-bubble-body">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
              </div>

              {msg.response && msg.response.web_sources.length > 0 && (
                <div className="chat-extra-block">
                  <div className="chat-extra-title">
                    <Globe size={12} /> 实时联网检索补充（{msg.response.web_sources.length}）
                  </div>
                  <ul className="chat-web-list">
                    {msg.response.web_sources.map((ws, i) => (
                      <li key={i}>
                        <a href={ws.url} target="_blank" rel="noopener noreferrer">
                          <ExternalLink size={11} /> {ws.title || ws.url}
                        </a>
                        <p>{ws.snippet}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {msg.response && msg.response.supporting_rows.length > 0 && (
                <details className="chat-extra-block">
                  <summary className="chat-extra-title">
                    底层数据穿透：`{msg.response.drilldown_category}`（命中{' '}
                    {msg.response.supporting_rows.length} 条）
                  </summary>
                  <div className="mini-table-scroll">
                    <table className="mini-data-table">
                      <thead>
                        <tr>
                          {Object.keys(msg.response.supporting_rows[0]).map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {msg.response.supporting_rows.slice(0, 8).map((row, rIdx) => (
                          <tr key={rIdx}>
                            {Object.keys(msg.response!.supporting_rows[0]).map((col) => (
                              <td key={col}>{String(row[col] ?? '')}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}

              {msg.response && msg.response.patches.length > 0 && (
                <div className="patch-diff-list">
                  <div className="patch-diff-header">
                    <span>
                      <PencilLine size={13} /> 精准局部修改 Diff 预览（仅改动以下{' '}
                      {msg.response.patches.length} 处）
                    </span>
                  </div>
                  {msg.response.patches.map((patch) => {
                    const applied = (msg.appliedPatchIds || []).includes(patch.patch_id)
                    return (
                      <div key={patch.patch_id} className="patch-diff-card">
                        <div className="patch-diff-meta">
                          <strong>{patch.section_title || '局部片段'}</strong>
                          <span className={`patch-verify-badge verify-${patch.verification_status}`}>
                            {patch.verification_status === 'passed' ? (
                              <>
                                <ShieldCheck size={12} /> 局部核验通过
                              </>
                            ) : patch.verification_status === 'warning' ? (
                              <>
                                <AlertTriangle size={12} /> 核验提醒
                              </>
                            ) : (
                              <>
                                <AlertTriangle size={12} /> 数字冲突警告
                              </>
                            )}
                          </span>
                        </div>
                        <div className="patch-diff-view">
                          {patch.context_before && (
                            <span className="diff-ctx">…{patch.context_before.slice(-28)}</span>
                          )}
                          <del className="diff-del">{patch.original_text}</del>
                          <ins className="diff-ins">{patch.replacement_text}</ins>
                          {patch.context_after && (
                            <span className="diff-ctx">{patch.context_after.slice(0, 28)}…</span>
                          )}
                        </div>
                        {patch.change_reason && (
                          <div className="patch-reason">修改说明：{patch.change_reason}</div>
                        )}
                        {patch.verification_notes.length > 0 && (
                          <ul className="patch-verify-notes">
                            {patch.verification_notes.map((n, ni) => (
                              <li key={ni}>{n}</li>
                            ))}
                          </ul>
                        )}
                        <div className="patch-card-actions">
                          {applied ? (
                            <span className="patch-applied-pill">
                              <CheckCircle2 size={13} /> 已应用到正文
                            </span>
                          ) : (
                            <button
                              type="button"
                              className="button button-primary button-compact"
                              disabled={Boolean(applyingId)}
                              onClick={() => void handleApplyPatches(msg.id, [patch])}
                            >
                              {applyingId === msg.id ? (
                                <LoaderCircle size={13} className="spin" />
                              ) : (
                                <Check size={13} />
                              )}
                              确认应用此修改
                            </button>
                          )}
                        </div>
                      </div>
                    )
                  })}
                  {msg.response.patches.length > 1 &&
                    msg.response.patches.some(
                      (p) => !(msg.appliedPatchIds || []).includes(p.patch_id),
                    ) && (
                      <button
                        type="button"
                        className="button button-primary button-compact"
                        disabled={Boolean(applyingId)}
                        onClick={() =>
                          void handleApplyPatches(
                            msg.id,
                            msg.response!.patches.filter(
                              (p) => !(msg.appliedPatchIds || []).includes(p.patch_id),
                            ),
                          )
                        }
                      >
                        <Check size={13} /> 一键应用全部 {msg.response.patches.length} 处修改
                      </button>
                    )}
                </div>
              )}
            </div>
          ))
        )}
        {loading && (
          <div className="chat-loading-row">
            <LoaderCircle size={15} className="spin" /> 正在结合底层数据、内部文档与外部情报分析…
          </div>
        )}
        <div ref={endRef} />
      </div>

      {error && <div className="inline-error chat-error">{error}</div>}

      <div className="selection-chat-composer">
        {queue.length > 0 && (
          <div className="selection-queue-bar">
            <div className="selection-queue-head">
              <span>待处理引用队列（{queue.length} 处）</span>
              <button type="button" className="text-button" onClick={onClearQueue}>
                清空
              </button>
            </div>
            <div className="selection-queue-chips">
              {queue.map((item, idx) => (
                <div key={item.id} className="selection-queue-chip">
                  <span className="queue-chip-idx">#{idx + 1}</span>
                  <div className="queue-chip-body">
                    {item.section_title && <small>{item.section_title}</small>}
                    <span>{item.selected_text.slice(0, 72)}</span>
                  </div>
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="移出队列"
                    onClick={() => onRemoveQueueItem(item.id)}
                  >
                    <X size={13} />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="chat-mode-row">
          <div className="chat-mode-pills">
            {(
              [
                ['auto', '智能判断'],
                ['ask', '追问查证'],
                ['edit', '局部修改'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                className={`mode-pill ${mode === val ? 'active' : ''}`}
                onClick={() => setMode(val)}
              >
                {label}
              </button>
            ))}
          </div>
          <label className="chat-web-toggle">
            <input
              type="checkbox"
              checked={allowWebSearch}
              onChange={(e) => setAllowWebSearch(e.target.checked)}
            />
            <span>按需联网</span>
          </label>
          <button
            type="button"
            className="text-button"
            onClick={() => setShowOfflineNote(!showOfflineNote)}
          >
            {showOfflineNote ? '收起线下备注' : '+ 线下核实说明'}
          </button>
        </div>

        {showOfflineNote && (
          <input
            className="chat-offline-input"
            value={offlineNote}
            placeholder="可选：填入财务 BP 线下核实依据（修改时将纳入本地核验白名单）"
            onChange={(e) => setOfflineNote(e.target.value)}
          />
        )}

        <div className="chat-input-row">
          <textarea
            rows={2}
            value={input}
            placeholder={
              queue.length > 0
                ? '输入追问（如“这个数字怎么算出来的”）或修改要求（如“把这段精简成一句话，并补充凭证号”）…'
                : '划选左侧正文添加到队列，或直接输入问题…'
            }
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void handleSend()
              }
            }}
          />
          <button
            type="button"
            className="button button-primary chat-send-btn"
            disabled={loading || !input.trim()}
            onClick={() => void handleSend()}
          >
            <Send size={15} />
          </button>
        </div>
      </div>
    </aside>
  )
}
