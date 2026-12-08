import { useMemo, useState } from 'react'
import { BookMarked, Download, FileDown, FileText } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Components } from 'react-markdown'
import { api } from '../../api/client'
import type { EvidenceNote } from '../../api/contracts'
import { EvidenceDrawer } from './EvidenceDrawer'

type Props = {
  runId: string
  markdown: string
  citationErrors: string[]
  researchNotes?: EvidenceNote[]
}

const CITATION_RE = /(?<!!)\[((?:web|rag|data|doc|csv)_[A-Za-z0-9_-]+|\d+)\](?!\()/g

function linkifyCitations(markdown: string, knownIds: Set<string>): string {
  if (knownIds.size === 0 || !markdown) return markdown
  // Split around fenced code blocks and inline code so code snippets remain untouched.
  const segments = markdown.split(/(```[\s\S]*?```|`[^`\n]+`)/g)
  return segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment
      return segment.replace(CITATION_RE, (full, id: string) =>
        knownIds.has(id) ? `[${id}](#cite-${encodeURIComponent(id)})` : full,
      )
    })
    .join('')
}

export function ReportViewer({ runId, markdown, citationErrors, researchNotes = [] }: Props) {
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null)

  const knownIds = useMemo(
    () => new Set(researchNotes.map((note) => note.source_id)),
    [researchNotes],
  )
  const renderedMarkdown = useMemo(
    () => linkifyCitations(markdown, knownIds),
    [markdown, knownIds],
  )

  const components = useMemo<Components>(
    () => ({
      a: ({ href, children }) => {
        if (href && href.startsWith('#cite-')) {
          const sourceId = decodeURIComponent(href.slice('#cite-'.length))
          return (
            <button
              type="button"
              className="citation-chip"
              title={`查看证据 [${sourceId}]`}
              onClick={() => {
                setSelectedSourceId(sourceId)
                setDrawerOpen(true)
              }}
            >
              [{sourceId}]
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
    [],
  )

  return (
    <section className="report-section" aria-labelledby="report-title">
      <div className="report-toolbar">
        <div>
          <span className="eyebrow">研究成果</span>
          <h2 id="report-title">最终报告</h2>
        </div>
        <div className="export-actions">
          {researchNotes.length > 0 && (
            <button
              type="button"
              className="button button-subtle"
              onClick={() => {
                setSelectedSourceId(null)
                setDrawerOpen(true)
              }}
            >
              <BookMarked size={16} /> 证据溯源 ({researchNotes.length})
            </button>
          )}
          <a className="button button-subtle" href={api.exportUrl(runId, 'markdown')}>
            <FileText size={16} /> Markdown 与图表
          </a>
          <a className="button button-primary" href={api.exportUrl(runId, 'pdf')}>
            <FileDown size={16} /> 导出 PDF
          </a>
        </div>
      </div>
      {citationErrors.length > 0 && (
        <div className="report-warning">
          <strong>报告校验提示</strong>
          <ul>
            {citationErrors.map((error, index) => (
              <li key={index}>{error}</li>
            ))}
          </ul>
        </div>
      )}
      <article className="report-paper">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
          {renderedMarkdown}
        </ReactMarkdown>
      </article>
      <div className="report-foot">
        <Download size={15} /> Markdown 下载包含报告和图表文件，解压后可离线阅读
        {researchNotes.length > 0 ? '；点击正文中的蓝色引用编号可随时查看原始证据。' : '。'}
      </div>
      <EvidenceDrawer
        notes={researchNotes}
        selectedSourceId={selectedSourceId}
        open={drawerOpen}
        onSelect={setSelectedSourceId}
        onClose={() => setDrawerOpen(false)}
      />
    </section>
  )
}
