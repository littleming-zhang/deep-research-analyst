import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  BookMarked,
  Download,
  ExternalLink,
  FileDown,
  FileSpreadsheet,
  FileText,
  MessageSquarePlus,
  MessageSquareText,
  Presentation,
  Quote,
  SearchCode,
  X,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Components } from 'react-markdown'
import { api } from '../../api/client'
import type {
  EvidenceNote,
  GroundedClaim,
  SelectionAnchor,
  SentenceVerificationItem,
} from '../../api/contracts'
import { EvidenceDrawer } from './EvidenceDrawer'
import { PptExportModal } from './PptExportModal'
import { SectionDrilldownDrawer } from './SectionDrilldownDrawer'
import { SelectionChatPanel } from './SelectionChatPanel'

type Props = {
  runId: string
  markdown: string
  citationErrors: string[]
  verificationFindings?: SentenceVerificationItem[]
  researchNotes?: EvidenceNote[]
  canDrilldown?: boolean
  onReportUpdated?: (nextMarkdown: string) => void
}

type CitationEntry = {
  citationId: string
  index: number
  note: EvidenceNote
  claim: GroundedClaim | null
}

type ActivePopover = {
  entry: CitationEntry
  x: number
  y: number
}

type FloatingSelection = {
  anchor: SelectionAnchor
  x: number
  y: number
}

const CITATION_RE = /(?<!!)\[((?:web|rag|data|doc|csv|biz)_[A-Za-z0-9_-]+|\d+)\](?!\()/g

const CREDIBILITY_LABELS: Record<string, string> = {
  authoritative: '权威来源',
  reputable: '主流来源',
  standard: '一般来源',
  low: '低质来源',
}

function buildCitationIndex(markdown: string, notes: EvidenceNote[]) {
  const byId = new Map<string, { note: EvidenceNote; claim: GroundedClaim | null }>()
  for (const note of notes) {
    byId.set(note.source_id, { note, claim: null })
    ;(note.grounded_claims || []).forEach((claim, idx) => {
      const cid = (claim.claim_id || '').trim() || `${note.source_id}_c${idx + 1}`
      byId.set(cid, { note, claim: { ...claim, claim_id: cid } })
    })
  }

  const orderedEntries = new Map<string, CitationEntry>()
  let counter = 0

  const segments = markdown.split(/(```[\s\S]*?```|`[^`\n]+`)/g)
  const linked = segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment
      return segment.replace(CITATION_RE, (full, id: string) => {
        const hit = byId.get(id)
        if (!hit) return full
        let entry = orderedEntries.get(id)
        if (!entry) {
          counter += 1
          entry = { citationId: id, index: counter, note: hit.note, claim: hit.claim }
          orderedEntries.set(id, entry)
        }
        return `[${entry.index}](#cite-${encodeURIComponent(id)})`
      })
    })
    .join('')

  return { linkedMarkdown: linked, entries: orderedEntries }
}

function extractSectionBody(markdown: string, headingText: string): string {
  const re = /^##\s+(.+?)\s*$/gm
  const matches = Array.from(markdown.matchAll(re))
  const target = headingText.trim()
  for (let i = 0; i < matches.length; i++) {
    const heading = matches[i][1].trim()
    if (heading === target || heading.includes(target) || target.includes(heading)) {
      const start = matches[i].index ?? 0
      const end = i + 1 < matches.length ? (matches[i + 1].index ?? markdown.length) : markdown.length
      return markdown.slice(start, end).trim()
    }
  }
  return markdown.slice(0, 2000)
}

function flattenText(node: unknown): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(flattenText).join('')
  if (node && typeof node === 'object' && 'props' in node) {
    return flattenText((node as { props?: { children?: unknown } }).props?.children)
  }
  return ''
}

function findNearestSectionTitle(node: Node | null, container: HTMLElement | null): string {
  if (!node || !container) return ''
  let el: HTMLElement | null =
    node.nodeType === Node.ELEMENT_NODE ? (node as HTMLElement) : node.parentElement
  while (el && el !== container) {
    let sibling: Element | null = el.previousElementSibling
    while (sibling) {
      if (sibling.tagName === 'H2') return sibling.textContent?.trim() || ''
      const nestedH2 = sibling.querySelector('h2')
      if (nestedH2) return nestedH2.textContent?.trim() || ''
      sibling = sibling.previousElementSibling
    }
    el = el.parentElement
  }
  return ''
}

function matchVerificationFinding(
  text: string,
  findings: SentenceVerificationItem[],
): SentenceVerificationItem | null {
  if (!findings.length || !text || text.length < 8) return null
  const normBlock = text.replace(/\s+/g, '')
  for (const f of findings) {
    if (f.severity === 'ok') continue
    const probe = f.sentence.replace(/\s+/g, '').slice(0, 28)
    if (probe.length >= 8 && normBlock.includes(probe)) {
      return f
    }
  }
  return null
}

export function ReportViewer({
  runId,
  markdown,
  citationErrors,
  verificationFindings = [],
  researchNotes = [],
  canDrilldown = false,
  onReportUpdated,
}: Props) {
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null)
  const [highlightedClaimId, setHighlightedClaimId] = useState<string | null>(null)
  const [popover, setPopover] = useState<ActivePopover | null>(null)
  const [activeVerifyBadge, setActiveVerifyBadge] = useState<SentenceVerificationItem | null>(null)
  const [pptModalOpen, setPptModalOpen] = useState(false)
  const [drillTarget, setDrillTarget] = useState<{ title: string; content: string } | null>(null)

  // Selection-anchored side chat state (biz_ops)
  const [chatOpen, setChatOpen] = useState(false)
  const [selectionQueue, setSelectionQueue] = useState<SelectionAnchor[]>([])
  const [floatingSelection, setFloatingSelection] = useState<FloatingSelection | null>(null)
  const articleRef = useRef<HTMLElement | null>(null)

  const activeFindings = useMemo(
    () => verificationFindings.filter((f) => f.severity !== 'ok'),
    [verificationFindings],
  )

  const { linkedMarkdown, entries } = useMemo(
    () => buildCitationIndex(markdown, researchNotes),
    [markdown, researchNotes],
  )

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setPopover(null)
        setFloatingSelection(null)
        setActiveVerifyBadge(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  function handleMouseUp() {
    if (!articleRef.current) return
    const sel = window.getSelection()
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      setFloatingSelection(null)
      return
    }
    const range = sel.getRangeAt(0)
    if (!articleRef.current.contains(range.commonAncestorContainer)) {
      setFloatingSelection(null)
      return
    }
    const selectedText = sel.toString().trim()
    if (!selectedText) {
      setFloatingSelection(null)
      return
    }

    const rect = range.getBoundingClientRect()
    const blockEl =
      (range.startContainer.nodeType === Node.ELEMENT_NODE
        ? (range.startContainer as HTMLElement)
        : range.startContainer.parentElement
      )?.closest('p, li, td, th, blockquote') || articleRef.current
    const blockText = blockEl.textContent || ''
    const idx = blockText.indexOf(selectedText)
    const prefix = idx >= 0 ? blockText.slice(Math.max(0, idx - 60), idx) : ''
    const suffix =
      idx >= 0 ? blockText.slice(idx + selectedText.length, idx + selectedText.length + 60) : ''
    const sectionTitle = findNearestSectionTitle(range.startContainer, articleRef.current)

    setFloatingSelection({
      anchor: {
        id: `sel_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        selected_text: selectedText,
        prefix,
        suffix,
        section_title: sectionTitle,
      },
      x: Math.min(window.innerWidth - 180, Math.max(16, rect.left + rect.width / 2 - 72)),
      y: Math.max(16, rect.top - 46),
    })
  }

  function addFloatingSelectionToQueue() {
    if (!floatingSelection) return
    const item = floatingSelection.anchor
    setSelectionQueue((prev) => {
      if (prev.length >= 12) return prev
      return [...prev, item]
    })
    setChatOpen(true)
    setFloatingSelection(null)
    window.getSelection()?.removeAllRanges()
  }

  const components = useMemo<Components>(
    () => ({
      h2: ({ children }) => {
        const titleText = flattenText(children).trim()
        return (
          <div className="report-h2-row">
            <h2>{children}</h2>
            {canDrilldown && titleText && (
              <button
                type="button"
                className="section-drill-btn"
                title={`针对「${titleText}」下钻穿透底层明细或局部重写`}
                onClick={() =>
                  setDrillTarget({
                    title: titleText,
                    content: extractSectionBody(markdown, titleText),
                  })
                }
              >
                <SearchCode size={13} /> 章节下钻
              </button>
            )}
          </div>
        )
      },
      p: ({ children }) => {
        const plain = flattenText(children)
        const finding = matchVerificationFinding(plain, activeFindings)
        if (!finding) return <p>{children}</p>
        return (
          <p className={`verify-highlight verify-highlight-${finding.severity}`}>
            {children}
            <button
              type="button"
              className={`verify-inline-pill verify-pill-${finding.severity}`}
              title={`${finding.reason}${finding.suggested_fix ? `（建议：${finding.suggested_fix}）` : ''}`}
              onClick={() =>
                setActiveVerifyBadge((prev) =>
                  prev?.sentence_id === finding.sentence_id ? null : finding,
                )
              }
            >
              <AlertTriangle size={11} />
              {finding.severity === 'error' ? '待核实/无依据' : '存疑提醒'}
            </button>
          </p>
        )
      },
      li: ({ children }) => {
        const plain = flattenText(children)
        const finding = matchVerificationFinding(plain, activeFindings)
        if (!finding) return <li>{children}</li>
        return (
          <li className={`verify-highlight verify-highlight-${finding.severity}`}>
            {children}
            <button
              type="button"
              className={`verify-inline-pill verify-pill-${finding.severity}`}
              title={`${finding.reason}${finding.suggested_fix ? `（建议：${finding.suggested_fix}）` : ''}`}
              onClick={() =>
                setActiveVerifyBadge((prev) =>
                  prev?.sentence_id === finding.sentence_id ? null : finding,
                )
              }
            >
              <AlertTriangle size={11} />
              {finding.severity === 'error' ? '待核实/无依据' : '存疑提醒'}
            </button>
          </li>
        )
      },
      a: ({ href, children }) => {
        if (href && href.startsWith('#cite-')) {
          const cid = decodeURIComponent(href.slice('#cite-'.length))
          const entry = entries.get(cid)
          if (!entry) return <span>{children}</span>
          return (
            <button
              type="button"
              className="citation-sup-badge"
              title={`点击查看证据 [${entry.index}] (${entry.citationId})`}
              onClick={(event) => {
                event.stopPropagation()
                const rect = event.currentTarget.getBoundingClientRect()
                const x = Math.min(window.innerWidth - 400, Math.max(16, rect.left - 24))
                const y = Math.min(window.innerHeight - 280, rect.bottom + 8)
                setPopover({ entry, x, y })
              }}
            >
              [{entry.index}]
            </button>
          )
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        )
      },
      img: ({ src, alt }) => (
        <figure>
          <img src={src} alt={alt || '报告图表'} loading="lazy" />
          <figcaption>{alt}</figcaption>
        </figure>
      ),
    }),
    [canDrilldown, markdown, entries, activeFindings],
  )

  return (
    <section className="report-section" aria-labelledby="report-title">
      <div className="report-toolbar">
        <div>
          <span className="eyebrow">研究成果</span>
          <h2 id="report-title">最终报告</h2>
        </div>
        <div className="export-actions">
          <button
            type="button"
            className={`button ${chatOpen ? 'button-primary' : 'button-subtle'}`}
            onClick={() => setChatOpen((prev) => !prev)}
          >
            <MessageSquareText size={16} /> 划词对话
            {selectionQueue.length > 0 ? ` (${selectionQueue.length})` : ''}
          </button>
          {researchNotes.length > 0 && (
            <button
              type="button"
              className="button button-subtle"
              onClick={() => {
                setSelectedSourceId(null)
                setHighlightedClaimId(null)
                setDrawerOpen(true)
              }}
            >
              <BookMarked size={16} /> 证据溯源 ({researchNotes.length})
            </button>
          )}
          <button
            type="button"
            className="button button-subtle"
            onClick={() => setPptModalOpen(true)}
          >
            <Presentation size={16} /> 导出 PPT
          </button>
          <a className="button button-subtle" href={api.exportUrl(runId, 'markdown')}>
            <FileText size={16} /> Markdown
          </a>
          {canDrilldown && (
            <a className="button button-subtle" href={api.exportUrl(runId, 'excel')}>
              <FileSpreadsheet size={16} /> Excel 底稿
            </a>
          )}
          <a className="button button-subtle" href={api.exportUrl(runId, 'docx')}>
            <FileDown size={16} /> Word
          </a>
          <a className="button button-primary" href={api.exportUrl(runId, 'pdf')}>
            <FileDown size={16} /> PDF
          </a>
        </div>
      </div>

      {activeFindings.length > 0 && (
        <div className="report-warning verify-summary-banner">
          <strong>
            <AlertTriangle size={15} /> 两级逐句核验发现 {activeFindings.length} 处存疑表述（已在正文高亮标注）
          </strong>
          <ul>
            {activeFindings.slice(0, 6).map((item) => (
              <li key={item.sentence_id} className={`verify-banner-${item.severity}`}>
                <span className="verify-tag">
                  {item.severity === 'error' ? '红标·无依据' : '黄标·存疑'}
                </span>
                <strong>「{item.sentence.slice(0, 70)}」</strong>：{item.reason}
                {item.suggested_fix ? `（建议：${item.suggested_fix}）` : ''}
              </li>
            ))}
          </ul>
        </div>
      )}

      {activeFindings.length === 0 && citationErrors.length > 0 && (
        <div className="report-warning">
          <strong>报告校验提示</strong>
          <ul>
            {citationErrors.map((error, index) => (
              <li key={index}>{error}</li>
            ))}
          </ul>
        </div>
      )}

      {activeVerifyBadge && (
        <div className={`verify-detail-card verify-detail-${activeVerifyBadge.severity}`}>
          <div className="verify-detail-head">
            <strong>
              <AlertTriangle size={14} /> 逐句核验详情（{activeVerifyBadge.sentence_id}）
            </strong>
            <button
              type="button"
              className="icon-button"
              onClick={() => setActiveVerifyBadge(null)}
            >
              <X size={14} />
            </button>
          </div>
          <p className="verify-detail-reason">{activeVerifyBadge.reason}</p>
          {activeVerifyBadge.suggested_fix && (
            <p className="verify-detail-fix">建议修正：{activeVerifyBadge.suggested_fix}</p>
          )}
        </div>
      )}

      <div className={`report-split-shell ${chatOpen ? 'with-chat' : ''}`}>
        <article
          ref={articleRef}
          className="report-paper"
          onMouseUp={handleMouseUp}
          onClick={() => {
            if (popover) setPopover(null)
          }}
        >
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
            {linkedMarkdown}
          </ReactMarkdown>
        </article>

        {chatOpen && (
          <SelectionChatPanel
            runId={runId}
            open={chatOpen}
            queue={selectionQueue}
            onRemoveQueueItem={(id) =>
              setSelectionQueue((prev) => prev.filter((item) => item.id !== id))
            }
            onClearQueue={() => setSelectionQueue([])}
            onClose={() => setChatOpen(false)}
            onReportUpdated={onReportUpdated}
          />
        )}
      </div>

      {floatingSelection && (
        <button
          type="button"
          className="selection-float-btn"
          style={{ left: `${floatingSelection.x}px`, top: `${floatingSelection.y}px` }}
          onMouseDown={(e) => e.preventDefault()}
          onClick={addFloatingSelectionToQueue}
        >
          <MessageSquarePlus size={14} /> 添加到对话
        </button>
      )}

      {popover && (
        <div
          className="citation-popover"
          style={{ left: `${popover.x}px`, top: `${popover.y}px` }}
          role="dialog"
          aria-label="证据片段速览"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="citation-popover-head">
            <div>
              <span className="citation-popover-num">[{popover.entry.index}]</span>
              <code>{popover.entry.citationId}</code>
            </div>
            <button
              type="button"
              className="icon-button"
              aria-label="关闭速览"
              onClick={() => setPopover(null)}
            >
              <X size={14} />
            </button>
          </div>

          {popover.entry.claim ? (
            <div className="citation-popover-body">
              <p className="citation-popover-claim">{popover.entry.claim.claim}</p>
              {popover.entry.claim.evidence_text && (
                <blockquote className="citation-popover-quote">
                  <Quote size={12} />
                  <span>{popover.entry.claim.evidence_text}</span>
                </blockquote>
              )}
              {popover.entry.claim.derived_reasoning && (
                <p className="citation-popover-reasoning">
                  推导/计算：{popover.entry.claim.derived_reasoning}
                </p>
              )}
              <div className="citation-popover-meta">
                {popover.entry.claim.url && (
                  <a
                    href={popover.entry.claim.url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <ExternalLink size={11} />{' '}
                    {popover.entry.claim.title || popover.entry.claim.url}
                  </a>
                )}
                {popover.entry.claim.file_id && !popover.entry.claim.url && (
                  <span>来源：{popover.entry.claim.file_id}</span>
                )}
                {popover.entry.claim.section_path && (
                  <span>{popover.entry.claim.section_path}</span>
                )}
                {typeof popover.entry.claim.page_number === 'number' && (
                  <span>第 {popover.entry.claim.page_number} 页</span>
                )}
                {popover.entry.claim.published_date && (
                  <span>{popover.entry.claim.published_date}</span>
                )}
                {popover.entry.claim.credibility_tier && (
                  <span>
                    {CREDIBILITY_LABELS[popover.entry.claim.credibility_tier] ||
                      popover.entry.claim.credibility_tier}
                  </span>
                )}
              </div>
            </div>
          ) : (
            <div className="citation-popover-body">
              <p className="citation-popover-claim">{popover.entry.note.key_findings}</p>
              {popover.entry.note.raw_quotes?.[0] && (
                <blockquote className="citation-popover-quote">
                  <Quote size={12} />
                  <span>{popover.entry.note.raw_quotes[0]}</span>
                </blockquote>
              )}
              <div className="citation-popover-meta">
                <span>出处：{popover.entry.note.source_ref}</span>
              </div>
            </div>
          )}

          <div className="citation-popover-foot">
            <button
              type="button"
              className="text-button"
              onClick={() => {
                setSelectedSourceId(popover.entry.note.source_id)
                setHighlightedClaimId(popover.entry.claim?.claim_id || null)
                setPopover(null)
                setDrawerOpen(true)
              }}
            >
              <BookMarked size={13} /> 查看完整证据卡片
            </button>
          </div>
        </div>
      )}

      <div className="report-foot">
        <Download size={15} /> 支持 Markdown、Word、PDF、PPT（多风格/自定义母版）导出
        {researchNotes.length > 0 ? '；点击正文数字角标可即时弹出对应原文依据' : ''}
        ；按住鼠标左键划选任意段落或数字即可添加到右侧对话进行追问、按需联网与精准局部修改。
      </div>

      <EvidenceDrawer
        notes={researchNotes}
        selectedSourceId={selectedSourceId}
        highlightedClaimId={highlightedClaimId}
        open={drawerOpen}
        onSelect={(sid) => {
          setSelectedSourceId(sid)
          if (!sid) setHighlightedClaimId(null)
        }}
        onClose={() => setDrawerOpen(false)}
      />

      <PptExportModal
        runId={runId}
        open={pptModalOpen}
        onClose={() => setPptModalOpen(false)}
      />

      <SectionDrilldownDrawer
        runId={runId}
        open={Boolean(drillTarget)}
        sectionTitle={drillTarget?.title || ''}
        sectionContent={drillTarget?.content || ''}
        onClose={() => setDrillTarget(null)}
        onReportUpdated={onReportUpdated}
      />
    </section>
  )
}
