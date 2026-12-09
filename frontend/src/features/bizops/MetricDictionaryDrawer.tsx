import { useEffect, useMemo, useState } from 'react'
import { BookOpenCheck, ShieldAlert, X } from 'lucide-react'
import { api } from '../../api/client'
import type { MetricDefinition, MetricDictionary } from '../../api/contracts'

type Props = {
  open: boolean
  highlightMetricId?: string | null
  onClose: () => void
}

export function MetricDictionaryDrawer({ open, highlightMetricId, onClose }: Props) {
  const [dict, setDict] = useState<MetricDictionary | null>(null)
  const [activeLayer, setActiveLayer] = useState<string>('全部')
  const [error, setError] = useState('')

  useEffect(() => {
    if (!open || dict) return
    void api
      .getMetricDictionary('saas_ops')
      .then(setDict)
      .catch((err: Error) => setError(err.message))
  }, [open, dict])

  useEffect(() => {
    if (highlightMetricId) setActiveLayer('全部')
  }, [highlightMetricId])

  const layers = useMemo(() => {
    if (!dict) return ['全部']
    return ['全部', ...Array.from(new Set(dict.metrics.map((m) => m.layer)))]
  }, [dict])

  const filtered = useMemo<MetricDefinition[]>(() => {
    if (!dict) return []
    const list =
      activeLayer === '全部'
        ? dict.metrics
        : dict.metrics.filter((m) => m.layer === activeLayer)
    if (!highlightMetricId) return list
    return [...list].sort((a, b) =>
      a.id === highlightMetricId ? -1 : b.id === highlightMetricId ? 1 : 0,
    )
  }, [dict, activeLayer, highlightMetricId])

  if (!open) return null

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="evidence-drawer metric-dict-drawer"
        role="dialog"
        aria-label="企业经营指标口径字典"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-header">
          <div>
            <span className="eyebrow">SEMANTIC LAYER · 唯一口径宪法</span>
            <h2>
              <BookOpenCheck size={18} /> {dict?.domain_name || '企业经营指标口径字典'}
            </h2>
          </div>
          <button type="button" className="icon-button" aria-label="关闭口径字典" onClick={onClose}>
            <X size={18} />
          </button>
        </div>

        <div className="drawer-body">
          {error && <div className="inline-error">{error}</div>}
          {dict && (
            <>
              <div className="dict-meta-bar">
                <span>版本 v{dict.version}</span>
                <span>共 {dict.metrics.length} 项标准指标</span>
                <span>默认币种：{dict.currency}</span>
              </div>
              <div className="dict-layer-tabs" role="tablist">
                {layers.map((layer) => (
                  <button
                    key={layer}
                    type="button"
                    role="tab"
                    aria-selected={activeLayer === layer}
                    className={`dict-layer-tab ${activeLayer === layer ? 'active' : ''}`}
                    onClick={() => setActiveLayer(layer)}
                  >
                    {layer}
                  </button>
                ))}
              </div>

              <div className="dict-metric-list">
                {filtered.map((metric) => (
                  <article
                    key={metric.id}
                    className={`dict-metric-card ${
                      highlightMetricId === metric.id ? 'highlighted' : ''
                    }`}
                  >
                    <div className="dict-metric-top">
                      <div>
                        <strong>{metric.name}</strong>
                        <code>{metric.id}</code>
                      </div>
                      <span className="dict-layer-badge">{metric.layer}</span>
                    </div>
                    <div className="dict-formula">
                      <span>计算公式：</span>
                      <code>{metric.formula}</code>
                    </div>
                    <div className="dict-tags">
                      <span>聚合：{metric.aggregation === 'ratio_of_sums' ? '加权比值(先合后除)' : '汇总求和'}</span>
                      <span>源表：{metric.source_tables.join(', ')}</span>
                      <span>
                        预警：黄 {metric.thresholds.operator === 'lt' ? '<' : '>'} {metric.thresholds.yellow} / 红{' '}
                        {metric.thresholds.operator === 'lt' ? '<' : '>'} {metric.thresholds.red}
                      </span>
                    </div>
                    {metric.anti_confusion && (
                      <div className="dict-anti-confusion">
                        <ShieldAlert size={14} />
                        <span>{metric.anti_confusion}</span>
                      </div>
                    )}
                  </article>
                ))}
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  )
}
