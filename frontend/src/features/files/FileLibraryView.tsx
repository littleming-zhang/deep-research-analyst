import { useRef, useState } from 'react'
import {
  ArrowRight,
  Check,
  Database,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Search,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import type { LibraryFileItem } from '../../api/contracts'

type Props = {
  files: LibraryFileItem[]
  busy: boolean
  onUpload: (incoming: File[]) => Promise<void>
  onDelete: (file: LibraryFileItem) => void
  onStartWithFiles: (fileIds: string[]) => void
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`
  return `${Math.max(1, Math.round(bytes / 1024))} KB`
}

function formatDate(value: string): string {
  return new Date(value).toLocaleDateString('zh-CN', {
    timeZone: 'Asia/Shanghai',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function FileLibraryView({
  files,
  busy,
  onUpload,
  onDelete,
  onStartWithFiles,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [keyword, setKeyword] = useState('')
  const [pickedIds, setPickedIds] = useState<string[]>([])
  const [error, setError] = useState('')

  const validPicked = pickedIds.filter((id) => files.some((item) => item.file_id === id))
  const filtered = files.filter((item) =>
    item.filename.toLowerCase().includes(keyword.trim().toLowerCase()),
  )
  const indexedCount = files.filter((item) => item.indexed).length

  function togglePick(fileId: string) {
    setPickedIds((prev) =>
      prev.includes(fileId) ? prev.filter((id) => id !== fileId) : [...prev, fileId],
    )
  }

  async function handleIncoming(list: FileList | File[]) {
    setError('')
    const accepted: File[] = []
    for (const file of Array.from(list)) {
      if (!/\.(pdf|md|markdown|txt|csv|xlsx|xls)$/i.test(file.name)) {
        setError(`不支持 ${file.name}；仅支持 PDF、Markdown、TXT、CSV 或 Excel 文件。`)
        continue
      }
      if (file.size > 50 * 1024 * 1024) {
        setError(`${file.name} 超过 50 MB。`)
        continue
      }
      accepted.push(file)
    }
    if (accepted.length > 0) {
      await onUpload(accepted)
    }
  }

  return (
    <main className="library-page">
      <div className="library-header">
        <div>
          <span className="eyebrow">共享资料库</span>
          <h1>跨会话复用的本地资料资产</h1>
          <p>
            同一份财报、论文或数据表上传一次即可反复用于多个研究问题；支持按内容指纹自动去重，并可随时彻底清理磁盘与向量索引。
          </p>
        </div>
        <div className="library-stats">
          <div className="library-stat">
            <span>资料总数</span>
            <strong>{files.length}</strong>
          </div>
          <div className="library-stat">
            <span>已建向量索引</span>
            <strong>{indexedCount}</strong>
          </div>
        </div>
      </div>

      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf,.md,.markdown,.txt,.csv,.xlsx,.xls"
        className="visually-hidden"
        aria-label="上传资料到资料库"
        onChange={(event) => {
          if (event.target.files) void handleIncoming(event.target.files)
          event.target.value = ''
        }}
      />

      <div
        className={`dropzone ${dragging ? 'is-dragging' : ''}`}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragging(false)
          void handleIncoming(event.dataTransfer.files)
        }}
      >
        <div className="dropzone-icon">
          <UploadCloud size={24} strokeWidth={1.8} />
        </div>
        <div>
          <strong>上传资料到全局资料库</strong>
          <span>支持 PDF、Markdown、TXT、CSV、Excel（≤ 50 MB），重复上传同一文件将自动去重</span>
        </div>
        <button
          type="button"
          className="button button-subtle"
          disabled={busy}
          onClick={() => inputRef.current?.click()}
        >
          {busy ? '正在上传…' : '选择文件'}
        </button>
      </div>
      {error && (
        <p className="upload-error" role="alert">
          {error}
        </p>
      )}

      <section className="library-card">
        <div className="library-toolbar">
          <label className="library-search-box">
            <Search size={15} />
            <input
              value={keyword}
              onChange={(event) => setKeyword(event.target.value)}
              placeholder="搜索文件名…"
              aria-label="搜索资料库"
            />
          </label>
          <div className="library-toolbar-actions">
            {validPicked.length > 0 && (
              <button
                type="button"
                className="button button-primary"
                onClick={() => onStartWithFiles(validPicked)}
              >
                用选中的 {validPicked.length} 份资料新建研究 <ArrowRight size={15} />
              </button>
            )}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="library-empty-state">
            <FolderOpen size={30} strokeWidth={1.5} />
            <strong>{files.length === 0 ? '资料库还是空的' : '未找到匹配的资料'}</strong>
            <p>
              {files.length === 0
                ? '上传 PDF 研报、论文或 CSV/Excel 数据表后，即可在任意研究任务中反复勾选复用。'
                : '换个关键词试试。'}
            </p>
          </div>
        ) : (
          <ul className="library-table">
            {filtered.map((file) => {
              const checked = validPicked.includes(file.file_id)
              return (
                <li key={file.file_id} className={`library-row ${checked ? 'is-selected' : ''}`}>
                  <button
                    type="button"
                    className="library-row-main"
                    onClick={() => togglePick(file.file_id)}
                    aria-pressed={checked}
                  >
                    <span className={`library-checkbox ${checked ? 'checked' : ''}`}>
                      {checked && <Check size={12} strokeWidth={3} />}
                    </span>
                    <span className="library-row-icon">
                      {['pdf', 'markdown', 'text'].includes(file.file_type) ? (
                        <FileText size={18} />
                      ) : (
                        <FileSpreadsheet size={18} />
                      )}
                    </span>
                    <div className="library-row-info">
                      <strong>{file.filename}</strong>
                      <span>
                        ID: {file.file_id} · {formatSize(file.size)} · 上传于{' '}
                        {formatDate(file.created_at)}
                      </span>
                    </div>
                  </button>
                  <div className="library-row-tags">
                    {['pdf', 'markdown', 'text'].includes(file.file_type) ? (
                      file.indexed ? (
                        <span className="library-badge badge-indexed">
                          <Database size={11} /> 已建索引
                        </span>
                      ) : (
                        <span className="library-badge">待首次研究索引</span>
                      )
                    ) : (
                      <span className="library-badge">表格数据</span>
                    )}
                    <span className="library-badge">被 {file.run_count} 个研究引用</span>
                    {file.active_run_count > 0 && (
                      <span className="library-badge badge-active">
                        {file.active_run_count} 个任务运行中
                      </span>
                    )}
                  </div>
                  <div className="library-row-actions">
                    <button
                      type="button"
                      className="button button-subtle button-compact"
                      onClick={() => onStartWithFiles([file.file_id])}
                    >
                      去研究
                    </button>
                    <button
                      type="button"
                      className="icon-button danger"
                      aria-label={`删除 ${file.filename}`}
                      title={
                        file.active_run_count > 0
                          ? '有进行中的研究任务正在使用，无法删除'
                          : '从资料库彻底删除'
                      }
                      disabled={busy || file.active_run_count > 0}
                      onClick={() => onDelete(file)}
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                </li>
              )
            })}
          </ul>
        )}
      </section>
    </main>
  )
}
