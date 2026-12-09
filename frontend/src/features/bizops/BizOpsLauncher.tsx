import { useState } from 'react'
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpenCheck,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  LoaderCircle,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { api } from '../../api/client'
import type { BizPlaybook, DataAuditReport, LibraryFileItem } from '../../api/contracts'
import { FileDropzone } from '../files/FileDropzone'
import { FileLibraryPicker } from '../files/FileLibraryPicker'

type Props = {
  query: string
  playbook: BizPlaybook
  quarter: string
  enablePlanApproval: boolean
  files: File[]
  libraryFiles: LibraryFileItem[]
  selectedLibraryIds: string[]
  busy: boolean
  onQueryChange: (val: string) => void
  onPlaybookChange: (val: BizPlaybook) => void
  onQuarterChange: (val: string) => void
  onEnablePlanApprovalChange: (val: boolean) => void
  onFilesChange: (next: File[]) => void
  onToggleLibraryFile: (fileId: string) => void
  onDeleteLibraryFile: (file: LibraryFileItem) => void
  onOpenLibrary: () => void
  onDemoPackLoaded: (fileIds: string[], audit: DataAuditReport, mode: 'sqlite' | 'csv') => Promise<void>
  onOpenMetricDict: () => void
  onStart: () => Promise<void>
}

const ANOMALY_PRESETS = [
  '为什么 2024Q3 华北毛利率大幅下滑至 53.84%？请穿透交付项目与上期纪要红线',
  '排查华南大区 2024 年 9 月销售费用异常突增原因，并穿透至 ERP 总账凭证',
  '诊断华北 2024Q3 NDR 跌至 80.39% 的 KA 流失根因，并列出 Q4 高危到期保盘清单',
]

const MBR_DEFAULT_QUERY =
  '请生成星云数科（NebulaCloud）2024Q3 季度经营复盘报告：穿透大盘均值陷阱、完成毛利与 ARR 零残差归因、对照 2024Q2 经分会纪要核查红线执行情况、排查单月异常凭证，并给出 Q4 保盘与 What-If 止血测算'

export function BizOpsLauncher({
  query,
  playbook,
  quarter,
  enablePlanApproval,
  files,
  libraryFiles,
  selectedLibraryIds,
  busy,
  onQueryChange,
  onPlaybookChange,
  onQuarterChange,
  onEnablePlanApprovalChange,
  onFilesChange,
  onToggleLibraryFile,
  onDeleteLibraryFile,
  onOpenLibrary,
  onDemoPackLoaded,
  onOpenMetricDict,
  onStart,
}: Props) {
  const [sourceMode, setSourceMode] = useState<'sqlite' | 'csv'>('sqlite')
  const [loadingDemo, setLoadingDemo] = useState(false)
  const [auditReport, setAuditReport] = useState<DataAuditReport | null>(null)
  const [demoNotice, setDemoNotice] = useState('')

  async function handleLoadDemo(mode: 'sqlite' | 'csv') {
    setSourceMode(mode)
    setLoadingDemo(true)
    setDemoNotice('')
    try {
      const res = await api.loadDemoPack(mode, 'saas_ops')
      setAuditReport(res.audit)
      setDemoNotice(
        mode === 'sqlite'
          ? `已载入只读 SQLite 数据库（nebula_cloud.db，${res.audit.total_rows.toLocaleString()} 行）+ 12 份企业内部文档`
          : `已载入 9 张标准业财 CSV 表（${res.audit.total_rows.toLocaleString()} 行）+ 12 份企业内部文档`,
      )
      await onDemoPackLoaded(res.file_ids, res.audit, mode)
      if (!query.trim()) {
        onQueryChange(playbook === 'mbr_qbr' ? MBR_DEFAULT_QUERY : ANOMALY_PRESETS[0])
      }
    } catch (err) {
      setDemoNotice(err instanceof Error ? err.message : '载入示例企业包失败')
    } finally {
      setLoadingDemo(false)
    }
  }

  function selectPlaybook(next: BizPlaybook) {
    onPlaybookChange(next)
    if (next === 'mbr_qbr' && (!query.trim() || ANOMALY_PRESETS.includes(query.trim()))) {
      onQueryChange(MBR_DEFAULT_QUERY)
    } else if (next === 'anomaly_diagnosis' && (!query.trim() || query.trim() === MBR_DEFAULT_QUERY)) {
      onQueryChange(ANOMALY_PRESETS[0])
    }
  }

  return (
    <div className="biz-launcher">
      <header className="biz-hero">
        <div className="biz-hero-top">
          <span className="eyebrow">ENTERPRISE FP&A · 两阶段数文联动经分工作台</span>
          <button type="button" className="button button-subtle button-compact" onClick={onOpenMetricDict}>
            <BookOpenCheck size={15} /> 查看 18 项指标口径字典
          </button>
        </div>
        <h1>从账本算账到内部文档破案，交付高管可直接拍板的经营分析</h1>
        <p className="biz-hero-sub">
          Stage 1 确定性引擎百毫秒算准 18 项指标、零残差桥图与异常凭证；Stage 2 派发 Hybrid RAG 翻查会议纪要、交付季报与流失访谈完成数文互证，无文档依据绝不编造。
        </p>
      </header>

      <section className="playbook-grid" aria-label="选择经营分析剧本">
        <button
          type="button"
          className={`playbook-card ${playbook === 'mbr_qbr' ? 'active' : ''}`}
          onClick={() => selectPlaybook('mbr_qbr')}
        >
          <div className="playbook-icon">
            <BarChart3 size={20} />
          </div>
          <div>
            <div className="playbook-title-row">
              <strong>月度 / 季度经营复盘（MBR / QBR）</strong>
              <span className="playbook-badge">5 大金字塔 SOP</span>
            </div>
            <p>大盘红绿灯驾驶舱 → 均值陷阱穿透 → 毛利/ARR 零残差瀑布 → 上期决议查旧账 → Q4 保盘与 What-If 行动表</p>
          </div>
        </button>

        <button
          type="button"
          className={`playbook-card ${playbook === 'anomaly_diagnosis' ? 'active' : ''}`}
          onClick={() => selectPlaybook('anomaly_diagnosis')}
        >
          <div className="playbook-icon anomaly">
            <Activity size={20} />
          </div>
          <div>
            <div className="playbook-title-row">
              <strong>单指标异动诊断</strong>
              <span className="playbook-badge">4 步定向深挖</span>
            </div>
            <p>围绕单个红灯指标或异常费用，直穿透 ERP 总账凭证 / 未审批项目 / 遥测工单，快速锁定根因与止血测算</p>
          </div>
        </button>
      </section>

      <section className="demo-pack-banner">
        <div className="demo-pack-head">
          <div>
            <strong>一键载入「星云数科 NebulaCloud」全真模拟企业包</strong>
            <p>420 家客户 · 9 张业财关联表（13,885 行）· 12 份含噪声内部文档 · 内埋 4 条真实经营暗雷</p>
          </div>
          <div className="demo-pack-actions">
            <button
              type="button"
              className={`button button-compact ${sourceMode === 'sqlite' ? 'button-primary' : 'button-subtle'}`}
              disabled={loadingDemo || busy}
              onClick={() => void handleLoadDemo('sqlite')}
            >
              {loadingDemo && sourceMode === 'sqlite' ? (
                <LoaderCircle size={14} className="spin" />
              ) : (
                <Database size={14} />
              )}
              只读 SQLite 库 + 12 份文档
            </button>
            <button
              type="button"
              className={`button button-compact ${sourceMode === 'csv' ? 'button-primary' : 'button-subtle'}`}
              disabled={loadingDemo || busy}
              onClick={() => void handleLoadDemo('csv')}
            >
              {loadingDemo && sourceMode === 'csv' ? (
                <LoaderCircle size={14} className="spin" />
              ) : (
                <FileSpreadsheet size={14} />
              )}
              9 张多表 CSV + 12 份文档
            </button>
          </div>
        </div>

        {demoNotice && (
          <div className="demo-audit-strip">
            <ShieldCheck size={16} />
            <span>{demoNotice}</span>
            {auditReport && (
              <span className={`audit-pill audit-${auditReport.overall_status}`}>
                <CheckCircle2 size={13} />
                前置会计勾稽：{auditReport.overall_status === 'passed' ? '全部通过 (0 误差)' : '存在提醒'} ·{' '}
                {auditReport.tables_loaded}/{auditReport.tables_expected} 表
              </span>
            )}
          </div>
        )}
      </section>

      <div className="composer-card biz-composer-card">
        <div className="biz-controls-row">
          <label className="biz-inline-field">
            <span>分析周期</span>
            <select value={quarter} onChange={(e) => onQuarterChange(e.target.value)} disabled={busy}>
              <option value="2024Q3">2024Q3（最新已关账 · 主案发现场）</option>
              <option value="2024Q2">2024Q2（历史对照基期）</option>
              <option value="2024Q1">2024Q1（年度开局）</option>
            </select>
          </label>
          <label className="biz-checkbox-field">
            <input
              type="checkbox"
              checked={enablePlanApproval}
              onChange={(e) => onEnablePlanApprovalChange(e.target.checked)}
              disabled={busy}
            />
            <span>Stage 1 算账后暂停（允许财务 BP 审阅异常并补录线下核实说明）</span>
          </label>
        </div>

        {playbook === 'anomaly_diagnosis' && (
          <div className="preset-chips">
            <span className="preset-label">
              <Sparkles size={13} /> 快捷异动诊断：
            </span>
            {ANOMALY_PRESETS.map((preset) => (
              <button
                key={preset}
                type="button"
                className={`preset-chip ${query === preset ? 'active' : ''}`}
                onClick={() => onQueryChange(preset)}
              >
                {preset.slice(0, 26)}…
              </button>
            ))}
          </div>
        )}

        <label className="visually-hidden" htmlFor="biz-query-input">
          经营分析诉求
        </label>
        <textarea
          id="biz-query-input"
          className="query-input"
          rows={3}
          placeholder="输入经营复盘目标或单一指标异动排查问题……"
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
        />

        <div className="biz-files-section">
          <FileLibraryPicker
            files={libraryFiles}
            selectedIds={selectedLibraryIds}
            busy={busy}
            onToggle={onToggleLibraryFile}
            onDelete={onDeleteLibraryFile}
            onOpenLibrary={onOpenLibrary}
          />
          <FileDropzone files={files} disabled={busy} onChange={onFilesChange} />
        </div>

        <div className="composer-footer">
          <span className="composer-hint">
            已关联 {selectedLibraryIds.length + files.length} 份企业资料（支持 `.db` 只读库 / `.csv` / `.xlsx` / `.md` / `.pdf`）
          </span>
          <button
            type="button"
            className="button button-primary"
            disabled={busy || query.trim().length < 2}
            onClick={() => void onStart()}
          >
            {busy ? <LoaderCircle size={16} className="spin" /> : <ArrowRight size={16} />}
            {playbook === 'mbr_qbr' ? '启动季度经营复盘' : '启动异动根因诊断'}
          </button>
        </div>
      </div>
    </div>
  )
}
