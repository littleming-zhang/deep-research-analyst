import { useEffect, useState } from 'react'
import { LoaderCircle, RotateCcw, Sliders, TrendingUp } from 'lucide-react'
import { api } from '../../api/client'
import type { OpsAnalysisSnapshot, WhatIfResponse } from '../../api/contracts'

type Props = {
  runId: string
  snapshot: OpsAnalysisSnapshot
}

export function WhatIfPanel({ runId, snapshot }: Props) {
  const maxKa = Math.max(1, snapshot.q4_at_risk_kas.length)
  const [outsourceTarget, setOutsourceTarget] = useState(12.0) // %
  const [retainKaCount, setRetainKaCount] = useState(Math.min(4, maxKa))
  const [discountTarget, setDiscountTarget] = useState(8.5) // 折
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<WhatIfResponse | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    const timer = window.setTimeout(() => {
      setLoading(true)
      setError('')
      void api
        .simulateWhatIf(runId, {
          outsource_region: '华北',
          target_outsource_ratio: Number((outsourceTarget / 100).toFixed(4)),
          retain_ka_count: retainKaCount,
          discount_region: '华北',
          target_discount_rate: Number((discountTarget / 10).toFixed(4)),
        })
        .then((res) => {
          if (!cancelled) setResult(res)
        })
        .catch((err: Error) => {
          if (!cancelled) setError(err.message)
        })
        .finally(() => {
          if (!cancelled) setLoading(false)
        })
    }, 120)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [runId, outsourceTarget, retainKaCount, discountTarget])

  return (
    <div className="whatif-panel">
      <div className="whatif-header">
        <div>
          <strong>
            <Sliders size={16} /> 实时 What-If 止血敏感性推演器（零 LLM 消耗 · 确定性算账）
          </strong>
          <p>拖动下方经营抓手参数，实时测算对全公司毛利率、毛利额与 Q4 存量 ARR 的影响</p>
        </div>
        <button
          type="button"
          className="button button-subtle button-compact"
          onClick={() => {
            setOutsourceTarget(12.0)
            setRetainKaCount(Math.min(4, maxKa))
            setDiscountTarget(8.5)
          }}
        >
          <RotateCcw size={13} /> 重置基准假设
        </button>
      </div>

      <div className="whatif-sliders">
        <label className="whatif-slider-card">
          <div className="whatif-slider-top">
            <span>① 压降华北外包成本率目标</span>
            <strong>{outsourceTarget.toFixed(1)}%</strong>
          </div>
          <input
            type="range"
            min={6}
            max={18}
            step={0.5}
            value={outsourceTarget}
            onChange={(e) => setOutsourceTarget(Number(e.target.value))}
          />
          <small>当前华北 18.55% · 制度红线 12.0%</small>
        </label>

        <label className="whatif-slider-card">
          <div className="whatif-slider-top">
            <span>② Q4 保盘挽回高危 KA 数量</span>
            <strong>
              {retainKaCount} / {snapshot.q4_at_risk_kas.length} 家
            </strong>
          </div>
          <input
            type="range"
            min={0}
            max={snapshot.q4_at_risk_kas.length}
            step={1}
            value={retainKaCount}
            onChange={(e) => setRetainKaCount(Number(e.target.value))}
          />
          <small>风险池合计 {snapshot.q4_at_risk_ka_total_arr_wan.toFixed(0)} 万 ARR（按大额优先）</small>
        </label>

        <label className="whatif-slider-card">
          <div className="whatif-slider-top">
            <span>③ 恢复华北新签加权折扣</span>
            <strong>{discountTarget.toFixed(1)} 折</strong>
          </div>
          <input
            type="range"
            min={7.3}
            max={9.2}
            step={0.1}
            value={discountTarget}
            onChange={(e) => setDiscountTarget(Number(e.target.value))}
          />
          <small>当前华北 7.28 折 · 制度底线 8.2 折</small>
        </label>
      </div>

      {error && <div className="inline-error">{error}</div>}

      {result && (
        <div className="whatif-results">
          <div className="whatif-summary-strip">
            <div className="whatif-highlight">
              <span>预计单季增厚毛利</span>
              <strong>+{result.combined.total_incremental_gp_wan.toFixed(2)} 万</strong>
            </div>
            <div className="whatif-highlight">
              <span>全司毛利率预期回升</span>
              <strong>
                {(result.combined.projected_company_gm * 100).toFixed(2)}%
                <small> ({(result.combined.projected_gm_uplift_pct * 100 >= 0 ? '+' : '')}{(result.combined.projected_gm_uplift_pct * 100).toFixed(2)} pct)</small>
              </strong>
            </div>
            <div className="whatif-highlight">
              <span>守住 / 新增 ARR 总额</span>
              <strong>+{result.combined.total_incremental_arr_wan.toFixed(2)} 万</strong>
            </div>
            {loading && <LoaderCircle size={16} className="spin" />}
          </div>
          <ul className="whatif-scenario-notes">
            {result.scenarios.map((sc) => (
              <li key={sc.scenario_id}>
                <TrendingUp size={14} />
                <div>
                  <strong>{sc.title}：</strong>
                  <span>{sc.summary}</span>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
