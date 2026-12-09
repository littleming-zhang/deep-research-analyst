import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Lock,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  Unlock,
} from 'lucide-react'
import type {
  FileItem,
  OutlineSection,
  PlanInterrupt,
  PlanTask,
  ResumeBody,
} from '../../api/contracts'

type Props = {
  interrupt: PlanInterrupt
  files: FileItem[]
  busy: boolean
  onSubmit: (body: ResumeBody) => Promise<void>
}

const agentNames = { web: '联网调研', rag: '文档检索', data_analysis: '数据分析' }

function initialSections(interrupt: PlanInterrupt): OutlineSection[] {
  if (interrupt.outline_sections && interrupt.outline_sections.length > 0) {
    return interrupt.outline_sections.map((sec, idx) => ({
      section_id: sec.section_id || `S${idx + 1}`,
      title: sec.title,
      key_points: Array.isArray(sec.key_points) ? sec.key_points : [],
      writing_requirements: sec.writing_requirements || '',
      locked: false,
    }))
  }
  return interrupt.report_outline.map((title, idx) => ({
    section_id: `S${idx + 1}`,
    title,
    key_points: [],
    writing_requirements: '',
    locked: false,
  }))
}

export function PlanEditor({ interrupt, files, busy, onSubmit }: Props) {
  const [sections, setSections] = useState<OutlineSection[]>(() => initialSections(interrupt))
  const [tasks, setTasks] = useState<PlanTask[]>(interrupt.plan_tasks)
  const [selectedSectionIds, setSelectedSectionIds] = useState<string[]>([])
  const [selectedTaskIds, setSelectedTaskIds] = useState<string[]>([])
  const [feedback, setFeedback] = useState('')
  const [bpNotes, setBpNotes] = useState(interrupt.bp_offline_notes || '')
  const [showFeedback, setShowFeedback] = useState(false)

  useEffect(() => {
    setSections(initialSections(interrupt))
    setTasks(interrupt.plan_tasks)
    setSelectedSectionIds([])
    setSelectedTaskIds([])
    setFeedback('')
    setBpNotes(interrupt.bp_offline_notes || '')
    setShowFeedback(false)
  }, [interrupt])

  const hasBizStage1 = Boolean(interrupt.ops_anomalies && interrupt.ops_anomalies.length > 0)
  const outlineTitles = sections.map((s) => s.title)
  const hasPartialSelection = selectedSectionIds.length > 0 || selectedTaskIds.length > 0

  function patchSection(index: number, patch: Partial<OutlineSection>) {
    const oldTitle = sections[index]?.title
    const next = sections.map((item, i) => (i === index ? { ...item, ...patch } : item))
    setSections(next)
    if (patch.title !== undefined && oldTitle && patch.title !== oldTitle) {
      setTasks((prev) =>
        prev.map((t) => (t.section_title === oldTitle ? { ...t, section_title: patch.title! } : t)),
      )
    }
  }

  function patchTask(index: number, patch: Partial<PlanTask>) {
    setTasks(tasks.map((item, i) => (i === index ? { ...item, ...patch } : item)))
  }

  function moveSection(index: number, direction: -1 | 1) {
    const target = index + direction
    if (target < 0 || target >= sections.length) return
    const next = [...sections]
    ;[next[index], next[target]] = [next[target], next[index]]
    setSections(next)
  }

  function toggleSectionTarget(sectionId: string) {
    setSelectedSectionIds((prev) =>
      prev.includes(sectionId) ? prev.filter((id) => id !== sectionId) : [...prev, sectionId],
    )
    setShowFeedback(true)
  }

  function toggleTaskTarget(taskId: string) {
    setSelectedTaskIds((prev) =>
      prev.includes(taskId) ? prev.filter((id) => id !== taskId) : [...prev, taskId],
    )
    setShowFeedback(true)
  }

  function addSection() {
    const maxNum = Math.max(
      0,
      ...sections.map((s) => Number(s.section_id.replace(/\D/g, '')) || 0),
    )
    setSections([
      ...sections,
      {
        section_id: `S${maxNum + 1}`,
        title: '新章节',
        key_points: [],
        writing_requirements: '',
      },
    ])
  }

  return (
    <section className="review-panel plan-panel" aria-labelledby="plan-title">
      <div className="review-heading">
        <span className="review-icon">02</span>
        <div>
          <span className="eyebrow">执行前审阅 · 第二步</span>
          <h2 id="plan-title">
            {hasBizStage1 ? '审阅 Stage 1 异常侦测与 Stage 2 破案计划' : '检查与定段修改研究计划'}
          </h2>
          <p>
            {interrupt.message ||
              '可直接编辑各章节标题、写作要点和要求；也可勾选部分章节或子任务，仅让 AI 针对选中项局部重规划（未勾选项自动锁定）。'}
          </p>
        </div>
      </div>

      {hasBizStage1 && (
        <div className="editor-block hitl-stage1-preview">
          <div className="section-head">
            <h3>
              <AlertTriangle size={16} /> Stage 1 已侦测到 {interrupt.ops_anomalies?.length}{' '}
              条高优经营异常
            </h3>
            {interrupt.data_audit && (
              <span className={`audit-pill audit-${interrupt.data_audit.overall_status}`}>
                <CheckCircle2 size={13} /> {interrupt.data_audit.tables_loaded}/
                {interrupt.data_audit.tables_expected} 表勾稽通过
              </span>
            )}
          </div>
          <ul className="hitl-anomaly-list">
            {interrupt.ops_anomalies?.map((anom) => (
              <li key={anom.anomaly_id} className={`severity-${anom.severity}`}>
                <strong>{anom.headline}</strong>
                <span>{anom.quantified_impact}</span>
              </li>
            ))}
          </ul>
          <div className="bp-offline-box">
            <label className="field-label" htmlFor="bp-offline-notes">
              财务 BP 线下业务核实补录（可选）
            </label>
            <textarea
              id="bp-offline-notes"
              rows={2}
              value={bpNotes}
              placeholder="例如：已向华南财务核实，9 月 GL-202409-S9901/S9902 合计 38 万为预付 Q4 峰会赞助费（若留空，无文档依据异常将自动标为【原因缺失 / 待核实】）"
              onChange={(event) => setBpNotes(event.target.value)}
            />
          </div>
        </div>
      )}

      <div className="editor-block">
        <div className="section-head">
          <h3>结构化报告大纲（支持逐段编辑与锁定）</h3>
          <span>
            {sections.length} 个章节
            {selectedSectionIds.length > 0
              ? ` · 已选 ${selectedSectionIds.length} 章待 AI 重规划`
              : ''}
          </span>
        </div>
        <ol className="outline-editor structured-outline-editor">
          {sections.map((sec, index) => {
            const isTargeted = selectedSectionIds.includes(sec.section_id)
            return (
              <li
                key={sec.section_id}
                className={`outline-card ${isTargeted ? 'is-targeted' : ''}`}
              >
                <div className="outline-card-top">
                  <button
                    type="button"
                    className={`replan-toggle-chip ${isTargeted ? 'active' : ''}`}
                    title={
                      isTargeted
                        ? '已选中：AI 定向重规划将改写此章节'
                        : '点击勾选此章节参与 AI 局部重规划（未选则锁定不动）'
                    }
                    onClick={() => toggleSectionTarget(sec.section_id)}
                  >
                    {isTargeted ? <Unlock size={13} /> : <Lock size={13} />}
                    <span>{isTargeted ? '待 AI 修改' : '锁定'}</span>
                  </button>
                  <span className="outline-number">
                    {sec.section_id || String(index + 1).padStart(2, '0')}
                  </span>
                  <input
                    aria-label={`第 ${index + 1} 章标题`}
                    value={sec.title}
                    onChange={(event) => patchSection(index, { title: event.target.value })}
                  />
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="上移章节"
                    disabled={index === 0}
                    onClick={() => moveSection(index, -1)}
                  >
                    <ArrowUp size={16} />
                  </button>
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="下移章节"
                    disabled={index === sections.length - 1}
                    onClick={() => moveSection(index, 1)}
                  >
                    <ArrowDown size={16} />
                  </button>
                  <button
                    type="button"
                    className="icon-button danger"
                    aria-label="删除章节"
                    disabled={sections.length <= 1}
                    onClick={() => {
                      setSections(sections.filter((_, i) => i !== index))
                      setSelectedSectionIds((prev) => prev.filter((id) => id !== sec.section_id))
                    }}
                  >
                    <Trash2 size={16} />
                  </button>
                </div>

                <div className="outline-card-details">
                  <label className="outline-detail-field">
                    <span>段落写作要点（每行一条）</span>
                    <textarea
                      rows={Math.max(2, Math.min(4, sec.key_points.length || 2))}
                      value={sec.key_points.join('\n')}
                      placeholder="例如：\n- 拆解营收与毛利预算偏差的核心驱动因子\n- 明确华北外包费用率超红线的具体项目与金额"
                      onChange={(event) =>
                        patchSection(index, {
                          key_points: event.target.value
                            .split('\n')
                            .map((line) => line.replace(/^[-*•·\s]+/, '').trim())
                            .filter(Boolean),
                        })
                      }
                    />
                  </label>
                  <label className="outline-detail-field">
                    <span>本段特殊写作要求（可选）</span>
                    <input
                      value={sec.writing_requirements}
                      placeholder="例如：必须附地区对比表格、语气客观克制、控制字数在 400 字以内"
                      onChange={(event) =>
                        patchSection(index, { writing_requirements: event.target.value })
                      }
                    />
                  </label>
                </div>
              </li>
            )
          })}
        </ol>
        <button type="button" className="text-button" onClick={addSection}>
          <Plus size={16} /> 添加章节
        </button>
      </div>

      <div className="editor-block">
        <div className="section-head">
          <h3>研究子任务</h3>
          <span>
            {tasks.length} 项任务
            {selectedTaskIds.length > 0
              ? ` · 已选 ${selectedTaskIds.length} 项待 AI 重规划`
              : ''}
          </span>
        </div>
        <div className="task-editor-list">
          {tasks.map((task, index) => {
            const isTargeted = selectedTaskIds.includes(task.task_id)
            const allowedFiles = files.filter((file) =>
              task.agent_type === 'rag'
                ? ['pdf', 'markdown', 'text'].includes(file.file_type)
                : task.agent_type === 'data_analysis'
                  ? ['csv', 'excel', 'sqlite'].includes(file.file_type)
                  : false,
            )
            return (
              <div
                className={`task-editor ${isTargeted ? 'is-targeted' : ''}`}
                key={`${task.task_id}-${index}`}
              >
                <div className="task-editor-top">
                  <div className="task-editor-id-row">
                    <button
                      type="button"
                      className={`replan-toggle-chip ${isTargeted ? 'active' : ''}`}
                      title={
                        isTargeted
                          ? '已选中：AI 定向重规划将改写此任务'
                          : '点击勾选此任务参与 AI 局部重规划'
                      }
                      onClick={() => toggleTaskTarget(task.task_id)}
                    >
                      {isTargeted ? <Unlock size={13} /> : <Lock size={13} />}
                      <span>{isTargeted ? '待 AI 修改' : '锁定'}</span>
                    </button>
                    <strong>{task.task_id}</strong>
                  </div>
                  <button
                    type="button"
                    className="icon-button danger"
                    aria-label={`删除任务 ${task.task_id}`}
                    disabled={tasks.length <= 1}
                    onClick={() => {
                      setTasks(tasks.filter((_, i) => i !== index))
                      setSelectedTaskIds((prev) => prev.filter((id) => id !== task.task_id))
                    }}
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
                <label>
                  研究内容
                  <textarea
                    rows={2}
                    value={task.query}
                    onChange={(event) => patchTask(index, { query: event.target.value })}
                  />
                </label>
                <div className="task-fields">
                  <label>
                    负责研究员
                    <select
                      value={task.agent_type}
                      onChange={(event) =>
                        patchTask(index, {
                          agent_type: event.target.value as PlanTask['agent_type'],
                          target_file_ids: [],
                        })
                      }
                    >
                      {Object.entries(agentNames).map(([value, name]) => (
                        <option value={value} key={value}>
                          {name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    对应章节
                    <select
                      value={task.section_title}
                      onChange={(event) => patchTask(index, { section_title: event.target.value })}
                    >
                      {!outlineTitles.includes(task.section_title) && (
                        <option value={task.section_title}>{task.section_title}</option>
                      )}
                      {outlineTitles.map((title, i) => (
                        <option value={title} key={`${title}-${i}`}>
                          {title}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                {task.agent_type !== 'web' && (
                  <div className="file-targets">
                    <span>使用资料</span>
                    {allowedFiles.length ? (
                      allowedFiles.map((file) => (
                        <label key={file.file_id}>
                          <input
                            type="checkbox"
                            checked={task.target_file_ids.includes(file.file_id)}
                            onChange={(event) =>
                              patchTask(index, {
                                target_file_ids: event.target.checked
                                  ? [...task.target_file_ids, file.file_id]
                                  : task.target_file_ids.filter((id) => id !== file.file_id),
                              })
                            }
                          />
                          {file.filename}
                        </label>
                      ))
                    ) : (
                      <small>当前没有适合这类研究员的文件</small>
                    )}
                  </div>
                )}
              </div>
            )
          })}
        </div>
        <button
          type="button"
          className="text-button"
          onClick={() =>
            setTasks([
              ...tasks,
              {
                task_id: `T${Math.max(0, ...tasks.map((task) => Number(task.task_id.replace(/\D/g, '')) || 0)) + 1}`,
                section_title: outlineTitles[0] || '新章节',
                query: '',
                agent_type: 'web',
                target_file_ids: [],
              },
            ])
          }
        >
          <Plus size={16} /> 添加子任务
        </button>
      </div>

      {(showFeedback || hasPartialSelection) && (
        <div className="feedback-box">
          <div className="feedback-box-head">
            <label className="field-label" htmlFor="plan-feedback">
              {hasPartialSelection
                ? `定段重规划意见（仅改写已选中的 ${selectedSectionIds.length} 章 / ${selectedTaskIds.length} 项任务，其余保持锁定）`
                : '全量重新规划意见'}
            </label>
            {hasPartialSelection && (
              <button
                type="button"
                className="text-button"
                onClick={() => {
                  setSelectedSectionIds([])
                  setSelectedTaskIds([])
                }}
              >
                清空勾选（切换全量重规划）
              </button>
            )}
          </div>
          <textarea
            id="plan-feedback"
            value={feedback}
            rows={3}
            placeholder={
              hasPartialSelection
                ? '例如：把选中章节的要点细化到具体大区和违约项目，并增加一个对比表格要求'
                : '写明调整方向，系统会重新生成计划'
            }
            onChange={(event) => setFeedback(event.target.value)}
          />
          <button
            type="button"
            className="button button-subtle"
            disabled={busy || !feedback.trim()}
            onClick={() =>
              void onSubmit({
                kind: 'plan_approval',
                approved: false,
                feedback,
                bp_offline_notes: bpNotes.trim(),
                report_outline: outlineTitles,
                outline_sections: sections,
                plan_tasks: tasks,
                target_section_ids: selectedSectionIds,
                target_task_ids: selectedTaskIds,
              })
            }
          >
            <Sparkles size={15} />
            {hasPartialSelection ? 'AI 仅重规划选中项（其余锁定）' : '提交全量重新规划'}
          </button>
        </div>
      )}

      <div className="review-actions two-actions">
        <button
          type="button"
          className="button button-ghost"
          onClick={() => setShowFeedback(!showFeedback)}
        >
          <RotateCcw size={16} />{' '}
          {hasPartialSelection ? '展开定段重规划指令' : '让系统重新规划'}
        </button>
        <button
          type="button"
          className="button button-primary"
          disabled={
            busy ||
            sections.some((item) => !item.title.trim()) ||
            tasks.some((task) => !task.query.trim())
          }
          onClick={() =>
            void onSubmit({
              kind: 'plan_approval',
              approved: true,
              bp_offline_notes: bpNotes.trim(),
              report_outline: outlineTitles,
              outline_sections: sections,
              plan_tasks: tasks,
            })
          }
        >
          确认并开始研究 <ArrowRight size={17} />
        </button>
      </div>
    </section>
  )
}
