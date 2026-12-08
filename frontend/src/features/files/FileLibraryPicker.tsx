import { useState } from 'react'
import {
  Check,
  Database,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Search,
  Trash2,
} from 'lucide-react'
import type { LibraryFileItem } from '../../api/contracts'

type Props = {
  files: LibraryFileItem[]
  selectedIds: string[]
  attachedIds?: string[]
  busy?: boolean
  onToggle: (fileId: string) => void
  onDelete: (file: LibraryFileItem) => void
  onOpenLibrary: () => void
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`
  return `${Math.max(1, Math.round(bytes / 1024))} KB`
}

export function FileLibraryPicker({
  files,
  selectedIds,
  attachedIds = [],
  busy = false,
  onToggle,
  onDelete,
  onOpenLibrary,
}: Props) {
  const [keyword, setKeyword] = useState('')

  if (files.length === 0) return null

  const attachedSet = new Set(attachedIds)
  const selectedSet = new Set(selectedIds)
  const visible = files.filter((file) =>
    file.filename.toLowerCase().includes(keyword.trim().toLowerCase()),
  )

  return (
    <div className="library-picker">
      <div className="library-picker-head">
        <div className="library-picker-title">
          <FolderOpen size={15} />
          <strong>从资料库复用</strong>
          <span>已存 {files.length} 份资料，勾选后直接复用，无需重复上传与向量化</span>
        </div>
        <button type="button" className="text-button" onClick={onOpenLibrary}>
          管理资料库
        </button>
      </div>

      {files.length > 4 && (
        <label className="library-picker-search">
          <Search size={14} />
          <input
            value={keyword}
            onChange={(event) => setKeyword(event.target.value)}
            placeholder="筛选资料库文件…"
            aria-label="筛选资料库文件"
          />
        </label>
      )}

      <ul className="library-picker-list" aria-label="资料库已有文件">
        {visible.map((file) => {
          const isAttached = attachedSet.has(file.file_id)
          const isSelected = isAttached || selectedSet.has(file.file_id)
          return (
            <li key={file.file_id} className={isSelected ? 'is-selected' : ''}>
              <button
                type="button"
                className="library-picker-select"
                disabled={busy || isAttached}
                onClick={() => onToggle(file.file_id)}
                aria-pressed={isSelected}
              >
                <span className={`library-checkbox ${isSelected ? 'checked' : ''}`}>
                  {isSelected && <Check size={12} strokeWidth={3} />}
                </span>
                {['pdf', 'markdown', 'text'].includes(file.file_type) ? (
                  <FileText size={16} />
                ) : (
                  <FileSpreadsheet size={16} />
                )}
                <span className="library-file-name" title={file.filename}>
                  {file.filename}
                </span>
                <span className="library-file-meta">
                  {['pdf', 'markdown', 'text'].includes(file.file_type) && file.indexed && (
                    <span className="library-badge badge-indexed">
                      <Database size={11} /> 已索引
                    </span>
                  )}
                  {isAttached && <span className="library-badge badge-attached">已关联</span>}
                  {file.run_count > 0 && (
                    <span className="library-badge">引用 {file.run_count}</span>
                  )}
                  <small>{formatSize(file.size)}</small>
                </span>
              </button>
              <button
                type="button"
                className="icon-button danger"
                aria-label={`从资料库删除 ${file.filename}`}
                title={
                  file.active_run_count > 0
                    ? '有进行中的研究任务正在使用，无法删除'
                    : '从资料库彻底删除'
                }
                disabled={busy || file.active_run_count > 0}
                onClick={() => onDelete(file)}
              >
                <Trash2 size={15} />
              </button>
            </li>
          )
        })}
        {visible.length === 0 && (
          <li className="library-picker-empty">没有匹配「{keyword}」的资料</li>
        )}
      </ul>
    </div>
  )
}
