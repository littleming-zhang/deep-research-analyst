import { useRef, useState } from 'react'
import { FileSpreadsheet, FileText, UploadCloud, X } from 'lucide-react'

type Props = { files: File[]; disabled?: boolean; onChange: (files: File[]) => void }

export function FileDropzone({ files, disabled = false, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')

  function add(incoming: FileList | File[]) {
    const next = [...files]
    setError('')
    for (const file of Array.from(incoming)) {
      if (!/\.(pdf|md|markdown|txt|csv|xlsx|xls|db|sqlite|sqlite3)$/i.test(file.name)) {
        setError(`不支持 ${file.name}；请选择 PDF、Markdown、TXT、CSV、Excel 或 SQLite (.db) 文件。`)
        continue
      }
      if (file.size > 50 * 1024 * 1024) {
        setError(`${file.name} 超过 50 MB。`)
        continue
      }
      if (!next.some((existing) => existing.name === file.name && existing.size === file.size))
        next.push(file)
    }
    onChange(next)
  }

  return (
    <div className="file-upload">
      <input
        ref={input}
        type="file"
        multiple
        accept=".pdf,.md,.markdown,.txt,.csv,.xlsx,.xls,.db,.sqlite,.sqlite3"
        className="visually-hidden"
        aria-label="选择 PDF、Markdown、TXT、CSV、Excel 或 SQLite (.db) 文件"
        disabled={disabled}
        onChange={(event) => {
          if (event.target.files) add(event.target.files)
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
          add(event.dataTransfer.files)
        }}
      >
        <div className="dropzone-icon">
          <UploadCloud size={24} strokeWidth={1.8} />
        </div>
        <div>
          <strong>把资料放进来</strong>
          <span>支持 PDF、Markdown、TXT、CSV、Excel、SQLite (.db)，单文件不超过 50 MB</span>
        </div>
        <button
          type="button"
          className="button button-subtle"
          disabled={disabled}
          onClick={() => input.current?.click()}
        >
          选择文件
        </button>
      </div>
      {error && (
        <p className="upload-error" role="alert">
          {error}
        </p>
      )}
      {files.length > 0 && (
        <ul className="selected-files" aria-label="待上传文件">
          {files.map((file, index) => (
            <li key={`${file.name}-${file.size}-${index}`}>
              {/\.(pdf|md|markdown|txt)$/i.test(file.name) ? (
                <FileText size={18} />
              ) : (
                <FileSpreadsheet size={18} />
              )}
              <span className="file-name">{file.name}</span>
              <small>{(file.size / 1024 / 1024).toFixed(1)} MB</small>
              <button
                type="button"
                className="icon-button"
                aria-label={`移除 ${file.name}`}
                onClick={() => onChange(files.filter((_, i) => i !== index))}
              >
                <X size={16} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
