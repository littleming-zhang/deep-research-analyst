import { useCallback, useEffect, useState } from 'react'
import {
  ArrowRight,
  BarChart3,
  BookOpenCheck,
  BookOpenText,
  ChevronRight,
  Clock3,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Menu,
  Plus,
  Search,
  SlidersHorizontal,
  Trash2,
  X,
} from 'lucide-react'
import { ApiError, api } from './api/client'
import type {
  BizPlaybook,
  LibraryFileItem,
  ResumeBody,
  Run,
  RunEvent,
  RunListItem,
  RunOptions,
  WorkflowMode,
} from './api/contracts'
import { useRunEvents } from './api/useRunEvents'
import { BizOpsLauncher } from './features/bizops/BizOpsLauncher'
import { MetricDictionaryDrawer } from './features/bizops/MetricDictionaryDrawer'
import { DeleteFileModal } from './features/files/DeleteFileModal'
import { FileDropzone } from './features/files/FileDropzone'
import { FileLibraryPicker } from './features/files/FileLibraryPicker'
import { FileLibraryView } from './features/files/FileLibraryView'
import { RunWorkspace } from './features/runs/RunWorkspace'

const statusLabels: Record<RunListItem['status'], string> = {
  draft: '准备中',
  queued: '排队中',
  running: '研究中',
  waiting_clarification: '待澄清',
  waiting_plan: '待审批',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
}

function displayDate(value: string) {
  return new Date(value).toLocaleDateString('zh-CN', {
    timeZone: 'Asia/Shanghai',
    month: '2-digit',
    day: '2-digit',
  })
}

export default function App() {
  const [view, setView] = useState<'workspace' | 'library'>('workspace')
  const [workspaceMode, setWorkspaceMode] = useState<WorkflowMode>('biz_ops')
  const [bizPlaybook, setBizPlaybook] = useState<BizPlaybook>('mbr_qbr')
  const [bizQuarter, setBizQuarter] = useState('2024Q3')
  const [bizEnableApproval, setBizEnableApproval] = useState(true)
  const [metricDictOpen, setMetricDictOpen] = useState(false)
  const [highlightMetricId, setHighlightMetricId] = useState<string | null>(null)
  const [runs, setRuns] = useState<RunListItem[]>([])
  const [libraryFiles, setLibraryFiles] = useState<LibraryFileItem[]>([])
  const [activeRunId, setActiveRunId] = useState<string | null>(
    new URLSearchParams(location.search).get('run'),
  )
  const [activeRun, setActiveRun] = useState<Run | null>(null)
  const [events, setEvents] = useState<RunEvent[]>([])
  const [reportDraft, setReportDraft] = useState('')
  const [report, setReport] = useState('')
  const [query, setQuery] = useState('')
  const [runOptions, setRunOptions] = useState<RunOptions>({})
  const [files, setFiles] = useState<File[]>([])
  const [selectedLibraryIds, setSelectedLibraryIds] = useState<string[]>([])
  const [pendingDelete, setPendingDelete] = useState<{
    file: LibraryFileItem
    conflict: ApiError
  } | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [search, setSearch] = useState('')
  const [uploadIndex, setUploadIndex] = useState(0)

  const refreshLibrary = useCallback(async () => {
    setLibraryFiles(await api.listFiles())
  }, [])

  const refreshRun = useCallback(async (id: string) => {
    const current = await api.getRun(id)
    setActiveRun((previous) => (previous?.id === id || !previous ? current : previous))
    if (current.status === 'draft') setQuery((previous) => previous || current.query)
    if (current.status === 'completed') {
      const rendered = await api.getReport(id)
      setReport(rendered.markdown)
    }
    const [nextRuns, nextLibrary] = await Promise.all([api.listRuns(), api.listFiles()])
    setRuns(nextRuns)
    setLibraryFiles(nextLibrary)
  }, [])

  useEffect(() => {
    void Promise.all([api.listRuns(), api.listFiles()])
      .then(([nextRuns, nextLibrary]) => {
        setRuns(nextRuns)
        setLibraryFiles(nextLibrary)
      })
      .catch((error: Error) => setNotice(error.message))
    if (activeRunId) void refreshRun(activeRunId).catch((error: Error) => setNotice(error.message))
  }, [activeRunId, refreshRun])

  const onEvent = useCallback(
    (event: RunEvent) => {
      setEvents((previous) =>
        previous.some((item) => item.seq === event.seq) ? previous : [...previous, event],
      )
      if (event.event === 'node.started' && event.payload.node === 'writer') {
        setReportDraft('')
      }
      if (event.event === 'report.delta')
        setReportDraft((previous) => previous + String(event.payload.text || ''))
      if (
        activeRunId &&
        [
          'hitl.requested',
          'metrics.updated',
          'run.completed',
          'run.failed',
          'run.cancelled',
          'run.started',
        ].includes(event.event)
      ) {
        void refreshRun(activeRunId).catch((error: Error) => setNotice(error.message))
      }
    },
    [activeRunId, refreshRun],
  )
  useRunEvents(activeRunId, onEvent)

  function selectRun(id: string | null, preselectedFileIds: string[] = []) {
    setView('workspace')
    setActiveRunId(id)
    setActiveRun(null)
    setEvents([])
    setReportDraft('')
    setReport('')
    setFiles([])
    setRunOptions({})
    setSelectedLibraryIds(preselectedFileIds)
    setNotice('')
    setSidebarOpen(false)
    const url = id ? `?run=${encodeURIComponent(id)}` : location.pathname
    history.replaceState(null, '', url)
    if (id) {
      const item = runs.find((run) => run.id === id)
      setQuery(item?.status === 'draft' ? item.query : '')
    } else setQuery('')
  }

  function openLibrary() {
    setView('library')
    setSidebarOpen(false)
    setNotice('')
    void refreshLibrary().catch((error: Error) => setNotice(error.message))
  }

  function toggleLibrarySelection(fileId: string) {
    setSelectedLibraryIds((prev) =>
      prev.includes(fileId) ? prev.filter((id) => id !== fileId) : [...prev, fileId],
    )
  }

  async function detachDraftFile(fileId: string) {
    if (!activeRun || activeRun.status !== 'draft' || busy) return
    setBusy(true)
    setNotice('')
    try {
      await api.detachFile(activeRun.id, fileId)
      await refreshRun(activeRun.id)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '移除资料失败')
    } finally {
      setBusy(false)
    }
  }

  async function uploadToLibrary(incoming: File[]) {
    if (!incoming.length || busy) return
    setBusy(true)
    setNotice('')
    try {
      let dedupCount = 0
      for (const file of incoming) {
        const res = await api.uploadLibraryFile(file)
        if (res.deduplicated) dedupCount += 1
      }
      await refreshLibrary()
      if (dedupCount === incoming.length) {
        setNotice('资料库中已存在相同内容的文件，已自动去重复用。')
      } else if (dedupCount > 0) {
        setNotice(`已上传 ${incoming.length - dedupCount} 份新资料，${dedupCount} 份相同文件已自动去重。`)
      } else {
        setNotice(`已将 ${incoming.length} 份资料存入资料库。`)
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '上传资料失败')
    } finally {
      setBusy(false)
    }
  }

  async function requestDeleteLibraryFile(file: LibraryFileItem) {
    if (busy) return
    setBusy(true)
    setNotice('')
    try {
      const result = await api.deleteLibraryFile(file.file_id, false)
      setSelectedLibraryIds((prev) => prev.filter((id) => id !== file.file_id))
      await refreshLibrary()
      if (activeRunId) await refreshRun(activeRunId)
      const chunkNote =
        result.deleted_chunks > 0 ? `，并清理 ${result.deleted_chunks} 个向量切片` : ''
      setNotice(`已从资料库彻底删除「${file.filename}」${chunkNote}。`)
    } catch (error) {
      if (error instanceof ApiError && error.status === 409 && error.requires_force) {
        setPendingDelete({ file, conflict: error })
      } else {
        setNotice(error instanceof Error ? error.message : '删除资料失败')
      }
    } finally {
      setBusy(false)
    }
  }

  async function confirmForceDelete() {
    if (!pendingDelete || busy) return
    const target = pendingDelete.file
    setBusy(true)
    setNotice('')
    try {
      const result = await api.deleteLibraryFile(target.file_id, true)
      setPendingDelete(null)
      setSelectedLibraryIds((prev) => prev.filter((id) => id !== target.file_id))
      await refreshLibrary()
      if (activeRunId) await refreshRun(activeRunId)
      const chunkNote =
        result.deleted_chunks > 0 ? `，清理 ${result.deleted_chunks} 个向量切片` : ''
      setNotice(`已强制删除「${target.filename}」${chunkNote}。`)
    } catch (error) {
      setPendingDelete(null)
      setNotice(error instanceof Error ? error.message : '强制删除失败')
    } finally {
      setBusy(false)
    }
  }

  async function startResearch() {
    if (!query.trim() || busy) return
    setBusy(true)
    setNotice('')
    try {
      const cleanedOptions: RunOptions = {}
      if (workspaceMode === 'biz_ops') {
        cleanedOptions.workflow_mode = 'biz_ops'
        cleanedOptions.biz_playbook = bizPlaybook
        cleanedOptions.domain_id = 'saas_ops'
        cleanedOptions.analysis_quarter = bizQuarter
        cleanedOptions.enable_plan_approval = bizEnableApproval
        cleanedOptions.enable_clarifier = false
      } else {
        cleanedOptions.workflow_mode = 'general'
        if (runOptions.enable_clarifier !== undefined && runOptions.enable_clarifier !== null) {
          cleanedOptions.enable_clarifier = runOptions.enable_clarifier
        }
        if (
          runOptions.enable_plan_approval !== undefined &&
          runOptions.enable_plan_approval !== null
        ) {
          cleanedOptions.enable_plan_approval = runOptions.enable_plan_approval
        }
        if (runOptions.max_revisions !== undefined && runOptions.max_revisions !== null) {
          cleanedOptions.max_revisions = runOptions.max_revisions
        }
        if (runOptions.report_language) {
          cleanedOptions.report_language = runOptions.report_language
        }
      }
      const optionsPayload = Object.keys(cleanedOptions).length > 0 ? cleanedOptions : undefined

      const draft =
        activeRun?.status === 'draft'
          ? await api.updateRun(activeRun.id, query.trim(), optionsPayload)
          : await api.createRun(query.trim(), optionsPayload)
      if (!activeRun || activeRun.status !== 'draft') {
        setActiveRunId(draft.id)
        history.replaceState(null, '', `?run=${encodeURIComponent(draft.id)}`)
      }
      setActiveRun(draft)

      const existingIds = new Set(draft.files.map((item) => item.file_id))
      const toAttach = selectedLibraryIds.filter((id) => !existingIds.has(id))
      if (toAttach.length > 0) {
        await api.attachFiles(draft.id, toAttach)
      }

      setUploadIndex(0)
      for (let index = 0; index < files.length; index++) {
        await api.upload(draft.id, files[index])
        setUploadIndex(index + 1)
        setFiles((current) => current.filter((file) => file !== files[index]))
      }
      await api.startRun(draft.id)
      setFiles([])
      setSelectedLibraryIds([])
      await refreshRun(draft.id)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '启动失败')
    } finally {
      setBusy(false)
    }
  }

  async function resume(body: ResumeBody) {
    if (!activeRunId) return
    setBusy(true)
    setNotice('')
    try {
      await api.resumeRun(activeRunId, body)
      await refreshRun(activeRunId)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '提交失败')
    } finally {
      setBusy(false)
    }
  }

  async function cancelRun(runId: string) {
    if (busy) return
    setBusy(true)
    setNotice('')
    try {
      await api.cancelRun(runId)
      await refreshRun(runId)
      setNotice('已发送取消指令，任务将尽快停止。')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '取消失败')
    } finally {
      setBusy(false)
    }
  }

  async function retryRun(runId: string) {
    if (busy) return
    setBusy(true)
    setNotice('')
    try {
      const cloned = await api.retryRun(runId, true)
      selectRun(cloned.id)
      await refreshRun(cloned.id)
      setNotice('已复用原问题与资料，启动新的研究任务。')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '重试失败')
    } finally {
      setBusy(false)
    }
  }

  async function deleteRun(runId: string) {
    if (busy) return
    if (!window.confirm('确认删除这条研究记录？共享资料库中的原文件不会被删除。')) return
    setBusy(true)
    setNotice('')
    try {
      await api.deleteRun(runId)
      if (activeRunId === runId) {
        selectRun(null)
      }
      const [nextRuns, nextLibrary] = await Promise.all([api.listRuns(), api.listFiles()])
      setRuns(nextRuns)
      setLibraryFiles(nextLibrary)
      setNotice('已删除该研究记录。')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '删除失败')
    } finally {
      setBusy(false)
    }
  }

  const filteredRuns = runs.filter((run) => run.query.toLowerCase().includes(search.toLowerCase()))
  const showComposer = view === 'workspace' && (!activeRunId || activeRun?.status === 'draft')
  const draftAttachedIds = activeRun?.status === 'draft' ? activeRun.files.map((f) => f.file_id) : []
  const totalSelectedCount =
    files.length +
    new Set([...draftAttachedIds, ...selectedLibraryIds]).size

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? 'is-open' : ''}`} aria-label="任务导航">
        <div className="brand">
          <span className="brand-mark">
            {workspaceMode === 'biz_ops' ? (
              <BarChart3 size={22} strokeWidth={1.8} />
            ) : (
              <BookOpenText size={22} strokeWidth={1.8} />
            )}
          </span>
          <div>
            <strong>{workspaceMode === 'biz_ops' ? '星云经分台' : '深度研究'}</strong>
            <small>{workspaceMode === 'biz_ops' ? 'Enterprise FP&A' : 'Research workspace'}</small>
          </div>
        </div>
        <div className="mode-switcher" role="tablist" aria-label="工作台模式切换">
          <button
            type="button"
            role="tab"
            aria-selected={workspaceMode === 'biz_ops'}
            className={workspaceMode === 'biz_ops' ? 'active' : ''}
            onClick={() => {
              setWorkspaceMode('biz_ops')
              if (!activeRunId) setView('workspace')
            }}
          >
            企业经营分析
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={workspaceMode === 'general'}
            className={workspaceMode === 'general' ? 'active' : ''}
            onClick={() => {
              setWorkspaceMode('general')
              if (!activeRunId) setView('workspace')
            }}
          >
            通用深度调研
          </button>
        </div>
        <div className="sidebar-actions">
          <button className="new-run-button" onClick={() => selectRun(null)}>
            <Plus size={18} /> {workspaceMode === 'biz_ops' ? '新建经营分析' : '新建研究'}
          </button>
          <button
            type="button"
            className="library-nav-button"
            onClick={() => {
              setHighlightMetricId(null)
              setMetricDictOpen(true)
            }}
          >
            <BookOpenCheck size={17} /> 指标口径字典
            <span>18</span>
          </button>
          <button
            className={`library-nav-button ${view === 'library' ? 'active' : ''}`}
            onClick={openLibrary}
          >
            <FolderOpen size={17} /> 资料库
            <span>{libraryFiles.length}</span>
          </button>
        </div>
        <div className="sidebar-section">
          <div className="sidebar-label">
            <span>研究记录</span>
            <span>{runs.length}</span>
          </div>
          <label className="sidebar-search">
            <Search size={16} />
            <input
              aria-label="搜索研究记录"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="搜索主题"
            />
          </label>
          <nav className="run-nav">
            {filteredRuns.length ? (
              filteredRuns.map((run) => {
                const canDeleteItem = !['queued', 'running'].includes(run.status)
                return (
                  <div
                    key={run.id}
                    className={`run-nav-row ${view === 'workspace' && activeRunId === run.id ? 'active' : ''}`}
                  >
                    <button
                      type="button"
                      className={`run-nav-item ${view === 'workspace' && activeRunId === run.id ? 'active' : ''}`}
                      onClick={() => selectRun(run.id)}
                    >
                      <span className="run-nav-title">{run.query}</span>
                      <span className="run-nav-meta">
                        <span className={`nav-dot nav-dot-${run.status}`} />
                        {run.options?.workflow_mode === 'biz_ops' ? '经分 · ' : ''}
                        {statusLabels[run.status]}
                        <span>{displayDate(run.created_at)}</span>
                      </span>
                    </button>
                    {canDeleteItem && (
                      <button
                        type="button"
                        className="run-nav-delete"
                        aria-label={`删除研究 ${run.query}`}
                        title="删除研究记录"
                        disabled={busy}
                        onClick={() => void deleteRun(run.id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    )}
                  </div>
                )
              })
            ) : (
              <p className="sidebar-empty">还没有研究记录</p>
            )}
          </nav>
        </div>
        <div className="sidebar-foot">
          <span className="sidebar-foot-mark" /> 研究过程保存在本机
        </div>
      </aside>
      {sidebarOpen && (
        <button
          className="sidebar-scrim"
          aria-label="关闭导航"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <div className="app-content">
        <header className="topbar">
          <button
            className="mobile-menu icon-button"
            aria-label="打开导航"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu size={21} />
          </button>
          <div className="breadcrumbs">
            <span>{workspaceMode === 'biz_ops' ? '企业经营分析工作台' : '通用研究工作台'}</span>
            <ChevronRight size={15} />
            <strong>
              {view === 'library'
                ? '资料库'
                : showComposer
                  ? workspaceMode === 'biz_ops'
                    ? '新建经营分析'
                    : '新建研究'
                  : '分析详情'}
            </strong>
          </div>
          <div className="topbar-right">
            <Clock3 size={16} /> 从问题到可追溯报告
          </div>
        </header>
        {notice && (
          <div className="toast" role="alert">
            <span>{notice}</span>
            <button className="icon-button" aria-label="关闭提示" onClick={() => setNotice('')}>
              <X size={17} />
            </button>
          </div>
        )}
        {view === 'library' ? (
          <FileLibraryView
            files={libraryFiles}
            busy={busy}
            onUpload={uploadToLibrary}
            onDelete={(file) => void requestDeleteLibraryFile(file)}
            onStartWithFiles={(fileIds) => selectRun(null, fileIds)}
          />
        ) : showComposer && workspaceMode === 'biz_ops' ? (
          <main className="composer-page biz-composer-page">
            <BizOpsLauncher
              query={query}
              playbook={bizPlaybook}
              quarter={bizQuarter}
              enablePlanApproval={bizEnableApproval}
              files={files}
              libraryFiles={libraryFiles}
              selectedLibraryIds={selectedLibraryIds}
              busy={busy}
              onQueryChange={setQuery}
              onPlaybookChange={setBizPlaybook}
              onQuarterChange={setBizQuarter}
              onEnablePlanApprovalChange={setBizEnableApproval}
              onFilesChange={setFiles}
              onToggleLibraryFile={toggleLibrarySelection}
              onDeleteLibraryFile={(file) => void requestDeleteLibraryFile(file)}
              onOpenLibrary={openLibrary}
              onDemoPackLoaded={async (fileIds) => {
                await refreshLibrary()
                setSelectedLibraryIds(fileIds)
              }}
              onOpenMetricDict={() => {
                setHighlightMetricId(null)
                setMetricDictOpen(true)
              }}
              onStart={startResearch}
            />
          </main>
        ) : showComposer ? (
          <main className="composer-page">
            <div className="composer-intro">
              <span className="eyebrow">研究工作台</span>
              <h1>
                让每一步研究
                <br />
                <em>都有据可循。</em>
              </h1>
              <p>
                提出问题，加入新资料或直接复用资料库文档。研究计划由你确认，执行过程实时可见，结论与图表直接落在报告中。
              </p>
            </div>
            <div className="composer-card">
              <div className="card-header">
                <span>01 / 研究输入</span>
                <strong>开始一项新研究</strong>
              </div>
              <label className="field-label" htmlFor="research-query">
                你想研究什么？
              </label>
              <textarea
                id="research-query"
                className="query-input"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                rows={5}
                placeholder="例如：结合上传的经营数据和行业资料，分析今年的增长驱动因素与主要风险。"
              />
              <div className="input-divider" />
              <label className="field-label">
                参考资料 <small>可选{totalSelectedCount > 0 ? ` · 已选 ${totalSelectedCount} 份` : ''}</small>
              </label>
              {activeRun?.status === 'draft' && activeRun.files.length > 0 && (
                <ul className="selected-files draft-attached-list" aria-label="本次草稿已关联资料">
                  {activeRun.files.map((file) => (
                    <li key={file.file_id}>
                      {['pdf', 'markdown', 'text'].includes(file.file_type) ? (
                        <FileText size={16} />
                      ) : (
                        <FileSpreadsheet size={16} />
                      )}
                      <span className="file-name">{file.filename}</span>
                      <span className="library-badge badge-attached">已关联</span>
                      <button
                        type="button"
                        className="icon-button"
                        aria-label={`从本次研究移除 ${file.filename}`}
                        disabled={busy}
                        onClick={() => void detachDraftFile(file.file_id)}
                      >
                        <X size={15} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <FileDropzone files={files} onChange={setFiles} />
              <FileLibraryPicker
                files={libraryFiles}
                selectedIds={selectedLibraryIds}
                attachedIds={draftAttachedIds}
                busy={busy}
                onToggle={toggleLibrarySelection}
                onDelete={(file) => void requestDeleteLibraryFile(file)}
                onOpenLibrary={openLibrary}
              />
              <details className="composer-options">
                <summary>
                  <SlidersHorizontal size={14} /> 高级研究选项
                  <span>按本次任务覆盖默认配置（可选）</span>
                </summary>
                <div className="composer-options-grid">
                  <label className="option-field">
                    <span>需求澄清（HITL #1）</span>
                    <select
                      value={
                        runOptions.enable_clarifier === undefined ||
                        runOptions.enable_clarifier === null
                          ? 'default'
                          : runOptions.enable_clarifier
                            ? 'on'
                            : 'off'
                      }
                      onChange={(event) => {
                        const val = event.target.value
                        setRunOptions((prev) => ({
                          ...prev,
                          enable_clarifier: val === 'default' ? undefined : val === 'on',
                        }))
                      }}
                    >
                      <option value="default">跟随全局配置</option>
                      <option value="on">开启前置澄清</option>
                      <option value="off">跳过澄清直接规划</option>
                    </select>
                  </label>
                  <label className="option-field">
                    <span>大纲审批（HITL #2）</span>
                    <select
                      value={
                        runOptions.enable_plan_approval === undefined ||
                        runOptions.enable_plan_approval === null
                          ? 'default'
                          : runOptions.enable_plan_approval
                            ? 'on'
                            : 'off'
                      }
                      onChange={(event) => {
                        const val = event.target.value
                        setRunOptions((prev) => ({
                          ...prev,
                          enable_plan_approval: val === 'default' ? undefined : val === 'on',
                        }))
                      }}
                    >
                      <option value="default">跟随全局配置</option>
                      <option value="on">需要人工确认大纲</option>
                      <option value="off">全自动执行（跳过审批）</option>
                    </select>
                  </label>
                  <label className="option-field">
                    <span>最大补查轮数</span>
                    <select
                      value={
                        runOptions.max_revisions === undefined || runOptions.max_revisions === null
                          ? 'default'
                          : String(runOptions.max_revisions)
                      }
                      onChange={(event) => {
                        const val = event.target.value
                        setRunOptions((prev) => ({
                          ...prev,
                          max_revisions: val === 'default' ? undefined : Number(val),
                        }))
                      }}
                    >
                      <option value="default">跟随全局配置</option>
                      <option value="0">0 轮（不打回补查，最快）</option>
                      <option value="1">1 轮定向补查</option>
                      <option value="2">2 轮定向补查（推荐）</option>
                      <option value="3">3 轮深度补查</option>
                    </select>
                  </label>
                  <label className="option-field">
                    <span>报告输出语言</span>
                    <select
                      value={runOptions.report_language || 'default'}
                      onChange={(event) => {
                        const val = event.target.value
                        setRunOptions((prev) => ({
                          ...prev,
                          report_language:
                            val === 'default' ? undefined : (val as 'zh-CN' | 'en-US'),
                        }))
                      }}
                    >
                      <option value="default">跟随全局配置</option>
                      <option value="zh-CN">简体中文（zh-CN）</option>
                      <option value="en-US">English（en-US）</option>
                    </select>
                  </label>
                </div>
              </details>
              <div className="composer-actions">
                <span>
                  {busy && files.length
                    ? `正在上传 ${uploadIndex}/${files.length} 份资料`
                    : '重复上传相同文件会自动去重并复用已有索引'}
                </span>
                <button
                  className="button button-primary start-button"
                  disabled={busy || query.trim().length < 2}
                  onClick={() => void startResearch()}
                >
                  {busy ? '正在启动…' : '开始研究'} <ArrowRight size={18} />
                </button>
              </div>
            </div>
            <div className="composer-flow">
              <span>提出问题</span>
              <i />
              <span>审阅计划</span>
              <i />
              <span>实时研究</span>
              <i />
              <span>阅读报告</span>
            </div>
          </main>
        ) : activeRun ? (
          <RunWorkspace
            run={activeRun}
            events={events}
            reportDraft={reportDraft}
            report={report}
            busy={busy}
            onResume={resume}
            onCancel={cancelRun}
            onRetry={retryRun}
            onDelete={deleteRun}
            onInspectMetric={(metricId) => {
              setHighlightMetricId(metricId)
              setMetricDictOpen(true)
            }}
            onReportUpdated={(nextMarkdown) => setReport(nextMarkdown)}
          />
        ) : (
          <div className="loading-page">正在打开研究记录…</div>
        )}
      </div>
      <MetricDictionaryDrawer
        open={metricDictOpen}
        highlightMetricId={highlightMetricId}
        onClose={() => setMetricDictOpen(false)}
      />
      {pendingDelete && (
        <DeleteFileModal
          file={pendingDelete.file}
          conflict={pendingDelete.conflict}
          busy={busy}
          onCancel={() => setPendingDelete(null)}
          onConfirm={confirmForceDelete}
        />
      )}
    </div>
  )
}
