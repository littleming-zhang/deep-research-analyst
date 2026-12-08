import { AlertTriangle, Trash2, X } from 'lucide-react'
import type { ApiError } from '../../api/client'
import type { LibraryFileItem, RunStatus } from '../../api/contracts'

const statusLabels: Record<RunStatus, string> = {
  draft: '准备中',
  queued: '排队中',
  running: '研究中',
  waiting_clarification: '待澄清',
  waiting_plan: '待审批',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
}

type Props = {
  file: LibraryFileItem
  conflict: ApiError
  busy: boolean
  onCancel: () => void
  onConfirm: () => Promise<void>
}

export function DeleteFileModal({ file, conflict, busy, onCancel, onConfirm }: Props) {
  const refs = conflict.runs ?? []

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="delete-file-title">
      <div className="modal-card">
        <div className="modal-head">
          <span className="modal-icon-warn">
            <AlertTriangle size={20} />
          </span>
          <div className="modal-head-text">
            <h2 id="delete-file-title">确认强制删除资料？</h2>
            <p>{file.filename}</p>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label="关闭弹窗"
            disabled={busy}
            onClick={onCancel}
          >
            <X size={18} />
          </button>
        </div>

        <div className="modal-body">
          <p className="modal-desc">
            该资料正被 <strong>{conflict.run_count ?? refs.length}</strong>{' '}
            个研究记录引用。强制删除将会：
          </p>
          <ul className="modal-consequences">
            <li>永久删除本地原始文件与文档解析缓存</li>
            <li>从 Qdrant 向量库与内存 BM25 索引中彻底清除该文件切片</li>
            <li>自动解除以下研究记录的关联（已生成的最终报告正文不受影响）</li>
          </ul>

          {refs.length > 0 && (
            <div className="modal-refs">
              <span>关联的研究记录</span>
              <ul>
                {refs.map((ref) => (
                  <li key={ref.run_id}>
                    <span className="modal-ref-query">{ref.query}</span>
                    <span className={`status-pill status-${ref.status}`}>
                      {statusLabels[ref.status]}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <div className="modal-actions">
          <button
            type="button"
            className="button button-subtle"
            disabled={busy}
            onClick={onCancel}
          >
            取消
          </button>
          <button
            type="button"
            className="button button-danger"
            disabled={busy}
            onClick={() => void onConfirm()}
          >
            <Trash2 size={15} /> {busy ? '正在删除…' : '确认强制删除'}
          </button>
        </div>
      </div>
    </div>
  )
}
