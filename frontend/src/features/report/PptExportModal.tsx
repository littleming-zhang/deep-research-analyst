import { useEffect, useRef, useState } from 'react'
import {
  Check,
  Download,
  Eye,
  FileUp,
  Layers,
  LoaderCircle,
  Presentation,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { api } from '../../api/client'
import type { PptDeckPreview, PptSkill, PptTemplateMeta } from '../../api/contracts'

type Props = {
  runId: string
  open: boolean
  onClose: () => void
}

const SLIDE_TYPE_LABELS: Record<string, string> = {
  cover: '封面',
  toc: '目录',
  executive_summary: '执行摘要',
  kpi_cards: '核心 KPI 卡片',
  chart_insight: '图表洞察',
  table_slide: '结构化表格',
  two_column: '双栏分析',
  recommendations: '行动方案',
  closing: '结束页',
}

export function PptExportModal({ runId, open, onClose }: Props) {
  const [skills, setSkills] = useState<PptSkill[]>([])
  const [templates, setTemplates] = useState<PptTemplateMeta[]>([])
  const [selectedSkillId, setSelectedSkillId] = useState('executive_navy')
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null)
  const [customPrompt, setCustomPrompt] = useState('')
  const [slideCount, setSlideCount] = useState<number>(10)
  const [preview, setPreview] = useState<PptDeckPreview | null>(null)
  const [loadingCatalog, setLoadingCatalog] = useState(false)
  const [previewing, setPreviewing] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (!open) return
    setLoadingCatalog(true)
    setError('')
    void api
      .listPptSkills()
      .then((res) => {
        setSkills(res.skills)
        setTemplates(res.templates)
        if (res.skills.length > 0 && !res.skills.some((s) => s.skill_id === selectedSkillId)) {
          setSelectedSkillId(res.skills[0].skill_id)
          setSlideCount(res.skills[0].default_slide_count)
        }
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoadingCatalog(false))
  }, [open])

  if (!open) return null

  const activeSkill = skills.find((s) => s.skill_id === selectedSkillId) || skills[0]

  async function handleUploadTemplate(file: File | undefined) {
    if (!file) return
    setUploading(true)
    setError('')
    try {
      const meta = await api.uploadPptTemplate(file)
      setTemplates((prev) => [meta, ...prev])
      setSelectedTemplateId(meta.template_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : '母版上传失败')
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  async function handleDeleteTemplate(templateId: string) {
    try {
      await api.deletePptTemplate(templateId)
      setTemplates((prev) => prev.filter((t) => t.template_id !== templateId))
      if (selectedTemplateId === templateId) setSelectedTemplateId(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除母版失败')
    }
  }

  async function handlePreview() {
    setPreviewing(true)
    setError('')
    try {
      const deck = await api.previewPpt(runId, {
        skill_id: selectedSkillId,
        custom_prompt: customPrompt.trim(),
        slide_count: slideCount,
      })
      setPreview(deck)
    } catch (err) {
      setError(err instanceof Error ? err.message : '生成幻灯片脚本预览失败')
    } finally {
      setPreviewing(false)
    }
  }

  async function handleExport() {
    setExporting(true)
    setError('')
    try {
      const blob = await api.exportPptx(runId, {
        skill_id: selectedSkillId,
        custom_prompt: customPrompt.trim(),
        template_id: selectedTemplateId,
        slide_count: slideCount,
        deck_override: preview,
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `${runId}_${selectedSkillId}.pptx`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err instanceof Error ? err.message : '导出 PPT 失败')
    } finally {
      setExporting(false)
    }
  }

  return (
    <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="PPT 智能演示工坊">
      <button type="button" className="drawer-scrim" aria-label="关闭窗口" onClick={onClose} />
      <aside className="ppt-modal">
        <div className="ppt-modal-head">
          <div>
            <span className="eyebrow">PPT PRESENTATION SKILL STUDIO</span>
            <h2>
              <Presentation size={19} /> 生成演示文稿（.pptx）
            </h2>
          </div>
          <button type="button" className="icon-button" aria-label="关闭" onClick={onClose}>
            <X size={18} />
          </button>
        </div>

        <div className="ppt-modal-body">
          <div className="ppt-section">
            <div className="ppt-section-head">
              <h3>1. 选择 PPT 风格 Skill（多 Agent 演示模板库）</h3>
              <span>{skills.length} 套内置风格</span>
            </div>
            {loadingCatalog ? (
              <div className="ppt-loading">
                <LoaderCircle size={16} className="spin" /> 正在加载 PPT Skill 模板库...
              </div>
            ) : (
              <div className="ppt-skill-grid">
                {skills.map((skill) => {
                  const active = skill.skill_id === selectedSkillId
                  return (
                    <button
                      key={skill.skill_id}
                      type="button"
                      className={`ppt-skill-card ${active ? 'active' : ''}`}
                      onClick={() => {
                        setSelectedSkillId(skill.skill_id)
                        setSlideCount(skill.default_slide_count)
                        setPreview(null)
                      }}
                    >
                      <div
                        className="ppt-skill-swatch"
                        style={{
                          background: `#${skill.palette.cover_bg}`,
                          color: `#${skill.palette.cover_text}`,
                        }}
                      >
                        <span
                          className="ppt-swatch-bar"
                          style={{ background: `#${skill.palette.accent}` }}
                        />
                        <div className="ppt-swatch-title">{skill.name}</div>
                        <div className="ppt-swatch-dots">
                          <i style={{ background: `#${skill.palette.bg}` }} />
                          <i style={{ background: `#${skill.palette.primary}` }} />
                          <i style={{ background: `#${skill.palette.accent}` }} />
                        </div>
                      </div>
                      <div className="ppt-skill-info">
                        <strong>{skill.tagline}</strong>
                        <p>{skill.description}</p>
                        <div className="ppt-skill-tags">
                          {skill.best_for.slice(0, 2).map((tag) => (
                            <span key={tag}>{tag}</span>
                          ))}
                        </div>
                      </div>
                      {active && (
                        <span className="ppt-skill-check">
                          <Check size={13} /> 已选
                        </span>
                      )}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          <div className="ppt-section ppt-two-col">
            <div>
              <h3>2. 自定义风格与内容要求（可选）</h3>
              <textarea
                rows={3}
                className="drill-textarea"
                value={customPrompt}
                placeholder="例如：面向 CFO 与董事会，控制在 9 页以内，重点突出华北毛利拆解、违规外包红线与 Q4 保盘动作，每页要点简洁有数据冲击力"
                onChange={(e) => {
                  setCustomPrompt(e.target.value)
                  setPreview(null)
                }}
              />
              <label className="ppt-count-row">
                <span>目标幻灯片页数（含封面/结束页）</span>
                <input
                  type="number"
                  min={5}
                  max={20}
                  value={slideCount}
                  onChange={(e) => {
                    setSlideCount(Math.max(5, Math.min(20, Number(e.target.value) || 10)))
                    setPreview(null)
                  }}
                />
              </label>
            </div>

            <div>
              <div className="ppt-section-head">
                <h3>3. 上传企业自定义 .pptx 母版（可选）</h3>
                <button
                  type="button"
                  className="button button-subtle button-compact"
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {uploading ? (
                    <LoaderCircle size={13} className="spin" />
                  ) : (
                    <FileUp size={13} />
                  )}{' '}
                  上传 .pptx 母版
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pptx"
                  style={{ display: 'none' }}
                  onChange={(e) => void handleUploadTemplate(e.target.files?.[0])}
                />
              </div>
              <p className="ppt-hint">
                上传后将保留您企业的母版配色、LOGO、页眉页脚与版式，并由 LLM 自动填充报告结构与图表。
              </p>
              <div className="ppt-template-list">
                <button
                  type="button"
                  className={`ppt-template-item ${selectedTemplateId === null ? 'active' : ''}`}
                  onClick={() => setSelectedTemplateId(null)}
                >
                  <Layers size={14} />
                  <div>
                    <strong>使用内置 Skill 视觉排版</strong>
                    <small>{activeSkill?.name || '深蓝商务风'}（16:9 宽屏）</small>
                  </div>
                </button>
                {templates.map((tpl) => (
                  <div
                    key={tpl.template_id}
                    className={`ppt-template-item ${selectedTemplateId === tpl.template_id ? 'active' : ''}`}
                  >
                    <button
                      type="button"
                      className="ppt-template-select"
                      onClick={() => setSelectedTemplateId(tpl.template_id)}
                    >
                      <Presentation size={14} />
                      <div>
                        <strong>{tpl.name}</strong>
                        <small>
                          {tpl.slide_width_in}&quot; × {tpl.slide_height_in}&quot; ·{' '}
                          {tpl.layouts.length} 套母版版式
                        </small>
                      </div>
                    </button>
                    <button
                      type="button"
                      className="icon-button danger"
                      aria-label="删除母版"
                      onClick={() => void handleDeleteTemplate(tpl.template_id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {error && <div className="inline-error">{error}</div>}

          {preview && (
            <div className="ppt-section ppt-preview-box">
              <div className="ppt-section-head">
                <h3>
                  <Sparkles size={15} /> LLM 幻灯片脚本预览（共 {preview.slides.length} 页）
                </h3>
                <span>{preview.style_notes || activeSkill?.name}</span>
              </div>
              <div className="ppt-slide-strip">
                {preview.slides.map((slide, idx) => (
                  <div key={idx} className="ppt-slide-mini">
                    <div className="ppt-slide-mini-head">
                      <span className="ppt-slide-num">{String(idx + 1).padStart(2, '0')}</span>
                      <span className="ppt-slide-badge">
                        {SLIDE_TYPE_LABELS[slide.slide_type] || slide.slide_type}
                      </span>
                    </div>
                    <strong>{slide.title}</strong>
                    {slide.subtitle && <p className="ppt-slide-sub">{slide.subtitle}</p>}
                    {slide.bullets && slide.bullets.length > 0 && (
                      <ul>
                        {slide.bullets.slice(0, 3).map((b, bi) => (
                          <li key={bi}>{b}</li>
                        ))}
                      </ul>
                    )}
                    {slide.chart_key && (
                      <span className="ppt-slide-chart-tag">嵌入图表：{slide.chart_key}</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="ppt-modal-foot">
          <button
            type="button"
            className="button button-subtle"
            disabled={previewing || exporting}
            onClick={() => void handlePreview()}
          >
            {previewing ? <LoaderCircle size={15} className="spin" /> : <Eye size={15} />}
            预览幻灯片结构
          </button>
          <button
            type="button"
            className="button button-primary"
            disabled={exporting || previewing}
            onClick={() => void handleExport()}
          >
            {exporting ? <LoaderCircle size={15} className="spin" /> : <Download size={15} />}
            生成并下载 .pptx
          </button>
        </div>
      </aside>
    </div>
  )
}
