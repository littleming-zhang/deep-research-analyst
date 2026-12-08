import { useEffect, useState } from 'react'
import { ArrowDown, ArrowRight, ArrowUp, Plus, RotateCcw, Trash2 } from 'lucide-react'
import type { FileItem, PlanInterrupt, PlanTask, ResumeBody } from '../../api/contracts'

type Props = {
  interrupt: PlanInterrupt
  files: FileItem[]
  busy: boolean
  onSubmit: (body: ResumeBody) => Promise<void>
}

const agentNames = { web: '联网调研', rag: '文档检索', data_analysis: '数据分析' }

export function PlanEditor({ interrupt, files, busy, onSubmit }: Props) {
  const [outline, setOutline] = useState(interrupt.report_outline)
  const [tasks, setTasks] = useState(interrupt.plan_tasks)
  const [feedback, setFeedback] = useState('')
  const [showFeedback, setShowFeedback] = useState(false)

  useEffect(() => {
    setOutline(interrupt.report_outline)
    setTasks(interrupt.plan_tasks)
    setFeedback('')
    setShowFeedback(false)
  }, [interrupt])

  function patchTask(index: number, patch: Partial<PlanTask>) {
    setTasks(tasks.map((item, i) => (i === index ? { ...item, ...patch } : item)))
  }

  function move(index: number, direction: -1 | 1) {
    const target = index + direction
    if (target < 0 || target >= outline.length) return
    const next = [...outline]
    ;[next[index], next[target]] = [next[target], next[index]]
    setOutline(next)
  }

  return (
    <section className="review-panel plan-panel" aria-labelledby="plan-title">
      <div className="review-heading">
        <span className="review-icon">02</span>
        <div>
          <span className="eyebrow">执行前审阅 · 第二步</span>
          <h2 id="plan-title">检查研究计划</h2>
          <p>可以直接修改章节和子任务。确认后，研究员将按这份计划执行。</p>
        </div>
      </div>
      <div className="editor-block">
        <div className="section-head">
          <h3>报告大纲</h3>
          <span>{outline.length} 个章节</span>
        </div>
        <ol className="outline-editor">
          {outline.map((title, index) => (
            <li key={index}>
              <span className="outline-number">{String(index + 1).padStart(2, '0')}</span>
              <input
                aria-label={`第 ${index + 1} 章标题`}
                value={title}
                onChange={(event) =>
                  setOutline(outline.map((item, i) => (i === index ? event.target.value : item)))
                }
              />
              <button
                type="button"
                className="icon-button"
                aria-label="上移章节"
                disabled={index === 0}
                onClick={() => move(index, -1)}
              >
                <ArrowUp size={16} />
              </button>
              <button
                type="button"
                className="icon-button"
                aria-label="下移章节"
                disabled={index === outline.length - 1}
                onClick={() => move(index, 1)}
              >
                <ArrowDown size={16} />
              </button>
              <button
                type="button"
                className="icon-button danger"
                aria-label="删除章节"
                disabled={outline.length <= 1}
                onClick={() => setOutline(outline.filter((_, i) => i !== index))}
              >
                <Trash2 size={16} />
              </button>
            </li>
          ))}
        </ol>
        <button
          type="button"
          className="text-button"
          onClick={() => setOutline([...outline, '新章节'])}
        >
          <Plus size={16} /> 添加章节
        </button>
      </div>
      <div className="editor-block">
        <div className="section-head">
          <h3>研究子任务</h3>
          <span>{tasks.length} 项任务</span>
        </div>
        <div className="task-editor-list">
          {tasks.map((task, index) => {
            const allowedFiles = files.filter((file) =>
              task.agent_type === 'rag'
                ? file.file_type === 'pdf'
                : task.agent_type === 'data_analysis'
                  ? file.file_type !== 'pdf'
                  : false,
            )
            return (
              <div className="task-editor" key={`${task.task_id}-${index}`}>
                <div className="task-editor-top">
                  <strong>{task.task_id}</strong>
                  <button
                    type="button"
                    className="icon-button danger"
                    aria-label={`删除任务 ${task.task_id}`}
                    disabled={tasks.length <= 1}
                    onClick={() => setTasks(tasks.filter((_, i) => i !== index))}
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
                      {!outline.includes(task.section_title) && (
                        <option value={task.section_title}>{task.section_title}</option>
                      )}
                      {outline.map((title, i) => (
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
                section_title: outline[0] || '新章节',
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
      {showFeedback && (
        <div className="feedback-box">
          <label className="field-label" htmlFor="plan-feedback">
            希望重新规划的地方
          </label>
          <textarea
            id="plan-feedback"
            value={feedback}
            rows={3}
            placeholder="写明调整方向，系统会重新生成计划"
            onChange={(event) => setFeedback(event.target.value)}
          />
          <button
            type="button"
            className="button button-subtle"
            disabled={busy || !feedback.trim()}
            onClick={() => void onSubmit({ kind: 'plan_approval', approved: false, feedback })}
          >
            提交重新规划
          </button>
        </div>
      )}
      <div className="review-actions two-actions">
        <button
          type="button"
          className="button button-ghost"
          onClick={() => setShowFeedback(!showFeedback)}
        >
          <RotateCcw size={16} /> 让系统重新规划
        </button>
        <button
          type="button"
          className="button button-primary"
          disabled={
            busy || outline.some((item) => !item.trim()) || tasks.some((task) => !task.query.trim())
          }
          onClick={() =>
            void onSubmit({
              kind: 'plan_approval',
              approved: true,
              report_outline: outline,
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
