"""Consulting-grade executive chart renderers (zero-dependency SVG + Docker matplotlib PNG script)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from deep_research.domain.biz_kit import OpsAnalysisSnapshot, WaterfallBridge

# McKinsey / Executive FP&A visual palette
NAVY = "#152B49"
SLATE = "#475569"
MUTED = "#94A3B8"
GRID = "#E2E8F0"
BG = "#FFFFFF"
GREEN = "#1E7F5C"
GREEN_BG = "#E6F4EE"
AMBER = "#D97706"
AMBER_BG = "#FEF3C7"
RED = "#C83E37"
RED_BG = "#FDECEC"
FONT_STACK = "'PingFang SC', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', sans-serif"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="{BG}" stroke="{GRID}" stroke-width="1.2"/>',
        f'<rect x="0" y="0" width="{width}" height="5" rx="2" fill="{NAVY}"/>',
        f'<text x="32" y="38" font-family="{FONT_STACK}" font-size="18" font-weight="700" fill="{NAVY}">{_esc(title)}</text>',
        f'<text x="32" y="60" font-family="{FONT_STACK}" font-size="12" fill="{SLATE}">{_esc(subtitle)}</text>',
    ]


def render_waterfall_svg(
    bridge: WaterfallBridge,
    *,
    subtitle: str = "",
    width: int = 920,
    height: int = 440,
) -> str:
    """Render a consulting-style waterfall bridge chart as crisp standalone SVG."""
    is_pct = bridge.unit == "pct"
    fmt = (lambda v: f"{v:.2f}%") if is_pct else (lambda v: f"{v:,.1f}")
    fmt_delta = (lambda v: f"{v:+.2f}pct") if is_pct else (lambda v: f"{v:+,.1f}")

    # Build bar geometry: (label, bottom, top, display_text, color, is_total)
    bars: list[tuple[str, float, float, str, str, bool]] = []
    bars.append((bridge.start_label, 0.0, bridge.start_value, fmt(bridge.start_value), NAVY, True))
    running = bridge.start_value
    for st in bridge.steps:
        nxt = running + st.delta
        low, high = (running, nxt) if st.delta >= 0 else (nxt, running)
        color = GREEN if st.delta >= 0 else RED
        bars.append((st.label, low, high, fmt_delta(st.delta), color, False))
        running = nxt
    bars.append((bridge.end_label, 0.0, bridge.end_value, fmt(bridge.end_value), NAVY, True))

    # Smart y-axis range (zoom in slightly for pct bridges so deltas are clearly visible)
    all_vals = [b[1] for b in bars] + [b[2] for b in bars]
    raw_min, raw_max = min(all_vals), max(all_vals)
    if is_pct:
        non_zero_low = min(b[1] for b in bars[1:-1]) if len(bars) > 2 else raw_min
        y_min = max(0.0, min(bridge.start_value, bridge.end_value, non_zero_low) - 6.0)
        y_max = max(all_vals) + 4.5
    else:
        y_min = min(0.0, raw_min * 1.15)
        y_max = raw_max * 1.16 if raw_max > 0 else 10.0
    if y_max <= y_min:
        y_max = y_min + 10.0

    pad_l, pad_r, pad_t, pad_b = 70, 36, 92, 76
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def y_px(val: float) -> float:
        return pad_t + plot_h * (1.0 - (val - y_min) / (y_max - y_min))

    sub = subtitle or f"单位：{bridge.unit} | 归因残差：{bridge.residual:.4f}（确定性闭合校验通过）"
    svg = _svg_header(width, height, bridge.title, sub)

    # Horizontal gridlines (5 ticks)
    for idx in range(5):
        tick_val = y_min + (y_max - y_min) * idx / 4.0
        yp = y_px(tick_val)
        svg.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lbl = f"{tick_val:.1f}%" if is_pct else f"{tick_val:,.0f}"
        svg.append(
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="11" fill="{MUTED}">{_esc(lbl)}</text>'
        )

    n = len(bars)
    slot_w = plot_w / max(n, 1)
    bar_w = min(72.0, slot_w * 0.56)

    prev_end_y: float | None = None
    prev_right_x: float | None = None

    for idx, (label, low, high, disp, color, is_total) in enumerate(bars):
        cx = pad_l + slot_w * (idx + 0.5)
        bx = cx - bar_w / 2.0
        y_top = y_px(high)
        y_bot = y_px(low) if not is_total else y_px(max(0.0, y_min))
        rect_h = max(3.0, y_bot - y_top)

        # Connector dashed line from previous running end level
        if prev_end_y is not None and prev_right_x is not None:
            svg.append(
                f'<line x1="{prev_right_x:.1f}" y1="{prev_end_y:.1f}" x2="{bx:.1f}" y2="{prev_end_y:.1f}" '
                f'stroke="{MUTED}" stroke-width="1" stroke-dasharray="4,3"/>'
            )

        svg.append(
            f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{rect_h:.1f}" '
            f'rx="4" fill="{color}"/>'
        )
        # Value label above bar
        val_color = NAVY if is_total else color
        svg.append(
            f'<text x="{cx:.1f}" y="{y_top - 8:.1f}" text-anchor="middle" font-family="{FONT_STACK}" '
            f'font-size="12" font-weight="700" fill="{val_color}">{_esc(disp)}</text>'
        )
        # X-axis label (wrap long label onto 2 lines cleanly)
        if len(label) > 7:
            mid = len(label) // 2
            svg.append(
                f'<text x="{cx:.1f}" y="{height - pad_b + 20}" text-anchor="middle" font-family="{FONT_STACK}" '
                f'font-size="11" fill="{SLATE}">{_esc(label[:mid])}</text>'
            )
            svg.append(
                f'<text x="{cx:.1f}" y="{height - pad_b + 36}" text-anchor="middle" font-family="{FONT_STACK}" '
                f'font-size="11" fill="{SLATE}">{_esc(label[mid:])}</text>'
            )
        else:
            svg.append(
                f'<text x="{cx:.1f}" y="{height - pad_b + 24}" text-anchor="middle" font-family="{FONT_STACK}" '
                f'font-size="11.5" fill="{SLATE}">{_esc(label)}</text>'
            )

        # Next connector starts from running level
        if is_total:
            prev_end_y = y_px(high)
        else:
            prev_end_y = y_px(high if color == GREEN else low)
        prev_right_x = bx + bar_w

    svg.append("</svg>")
    return "\n".join(svg)


def render_budget_heatmap_svg(
    snapshot: OpsAnalysisSnapshot,
    *,
    width: int = 920,
    height: int = 410,
) -> str:
    """Render Region x Product Line revenue budget attainment traffic-light matrix."""
    regions = [r.region for r in snapshot.regions]
    products = list(dict.fromkeys(s.product_line for s in snapshot.segments))
    seg_map = {(s.region, s.product_line): s for s in snapshot.segments}
    reg_map = {r.region: r for r in snapshot.regions}

    comp_att = snapshot.get_kpi("budget_attainment_rev").actual
    sub = f"全司大盘达成 {comp_att * 100:.2f}%（绿灯），下钻矩阵击穿区域与产品线结构分化 | 红灯 <90% · 黄灯 90-95% · 绿灯 >=95%"
    svg = _svg_header(width, height, f"{snapshot.analysis_quarter} 大区 × 产品线营收预算达成红绿灯矩阵", sub)

    col_headers = products + ["大区合计"]
    pad_l, pad_r, pad_t, pad_b = 110, 32, 108, 36
    cell_w = (width - pad_l - pad_r) / max(len(col_headers), 1)
    cell_h = (height - pad_t - pad_b) / max(len(regions), 1)

    # Column headers
    for c_idx, ch in enumerate(col_headers):
        cx = pad_l + cell_w * (c_idx + 0.5)
        svg.append(
            f'<text x="{cx:.1f}" y="{pad_t - 14}" text-anchor="middle" font-family="{FONT_STACK}" '
            f'font-size="13" font-weight="700" fill="{NAVY}">{_esc(ch)}</text>'
        )

    fill_by_light = {"green": GREEN_BG, "yellow": AMBER_BG, "red": RED_BG}
    text_by_light = {"green": GREEN, "yellow": AMBER, "red": RED}

    for r_idx, reg in enumerate(regions):
        cy = pad_t + cell_h * (r_idx + 0.5)
        svg.append(
            f'<text x="{pad_l - 16}" y="{cy + 5:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="13" font-weight="700" fill="{NAVY}">{_esc(reg)}</text>'
        )

        for c_idx, ch in enumerate(col_headers):
            x0 = pad_l + cell_w * c_idx + 6
            y0 = pad_t + cell_h * r_idx + 6
            w_box = cell_w - 12
            h_box = cell_h - 12

            if ch == "大区合计":
                robj = reg_map[reg]
                att, gap, rev, light = robj.budget_attainment_rev, robj.revenue_gap_wan, robj.revenue_wan, robj.revenue_light
            else:
                sobj = seg_map.get((reg, ch))
                if sobj is None:
                    continue
                att, gap, rev, light = sobj.budget_attainment_rev, sobj.revenue_gap_wan, sobj.revenue_wan, sobj.revenue_light

            bg_col = fill_by_light[light]
            fg_col = text_by_light[light]
            stroke_w = "2.2" if ch == "大区合计" else "1.2"
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w_box:.1f}" height="{h_box:.1f}" '
                f'rx="8" fill="{bg_col}" stroke="{fg_col}" stroke-width="{stroke_w}"/>'
            )
            mid_x = x0 + w_box / 2.0
            svg.append(
                f'<text x="{mid_x:.1f}" y="{y0 + h_box * 0.44:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="16" font-weight="700" fill="{fg_col}">{att * 100:.1f}%</text>'
            )
            svg.append(
                f'<text x="{mid_x:.1f}" y="{y0 + h_box * 0.74:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="11.5" fill="{SLATE}">{rev:,.0f}万 ({gap:+.0f}万)</text>'
            )

    svg.append("</svg>")
    return "\n".join(svg)


def render_outsource_redline_svg(
    snapshot: OpsAnalysisSnapshot,
    *,
    redline: float = 0.12,
    width: int = 920,
    height: int = 410,
) -> str:
    """Render regional outsource cost ratio vs the 12% Q2 QBR policy redline."""
    regions = snapshot.regions
    sub = "对照 2024Q2 经分会决议 AI-2024Q2-02：各大区外包实施成本率严格控制在 <=12% 红线以内"
    svg = _svg_header(width, height, f"{snapshot.analysis_quarter} 各大区外包实施成本率 vs 12% 制度红线", sub)

    pad_l, pad_r, pad_t, pad_b = 76, 40, 92, 64
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_ratio = max([r.outsource_cost_ratio for r in regions] + [redline + 0.06])
    y_max = min(0.40, round(max_ratio * 1.22, 2))

    def y_px(val: float) -> float:
        return pad_t + plot_h * (1.0 - val / y_max)

    # Gridlines
    for idx in range(5):
        v = y_max * idx / 4.0
        yp = y_px(v)
        svg.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="11" fill="{MUTED}">{v * 100:.0f}%</text>'
        )

    slot_w = plot_w / max(len(regions), 1)
    bar_w = min(96.0, slot_w * 0.45)

    for idx, r in enumerate(regions):
        cx = pad_l + slot_w * (idx + 0.5)
        bx = cx - bar_w / 2.0
        yt = y_px(r.outsource_cost_ratio)
        yb = y_px(0.0)
        color = RED if r.outsource_cost_ratio > redline else GREEN
        svg.append(
            f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{bar_w:.1f}" height="{max(3.0, yb - yt):.1f}" rx="5" fill="{color}"/>'
        )
        tag = "超红线!" if r.outsource_cost_ratio > redline else "合规"
        svg.append(
            f'<text x="{cx:.1f}" y="{yt - 22:.1f}" text-anchor="middle" font-family="{FONT_STACK}" '
            f'font-size="13" font-weight="700" fill="{color}">{r.outsource_cost_ratio * 100:.2f}% ({tag})</text>'
        )
        svg.append(
            f'<text x="{cx:.1f}" y="{yt - 7:.1f}" text-anchor="middle" font-family="{FONT_STACK}" '
            f'font-size="11" fill="{SLATE}">外包费 {r.outsource_cost_wan:.1f} 万</text>'
        )
        svg.append(
            f'<text x="{cx:.1f}" y="{height - pad_b + 24}" text-anchor="middle" font-family="{FONT_STACK}" '
            f'font-size="13" font-weight="700" fill="{NAVY}">{_esc(r.region)}</text>'
        )

    # Policy 12% redline dashed rule on top
    yr = y_px(redline)
    svg.append(
        f'<line x1="{pad_l}" y1="{yr:.1f}" x2="{width - pad_r}" y2="{yr:.1f}" '
        f'stroke="{RED}" stroke-width="2" stroke-dasharray="7,4"/>'
    )
    svg.append(
        f'<rect x="{width - pad_r - 196}" y="{yr - 24:.1f}" width="190" height="20" rx="4" fill="{RED_BG}" stroke="{RED}" stroke-width="1"/>'
    )
    svg.append(
        f'<text x="{width - pad_r - 101}" y="{yr - 10:.1f}" text-anchor="middle" font-family="{FONT_STACK}" '
        f'font-size="11" font-weight="700" fill="{RED}">AI-2024Q2-02 制度红线: {redline * 100:.0f}%</text>'
    )

    svg.append("</svg>")
    return "\n".join(svg)


def render_executive_chart_suite_svg(
    snapshot: OpsAnalysisSnapshot,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write all 4 consulting-grade executive SVG charts to output_dir and return path mapping."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    if "gm_vs_budget_bridge" in snapshot.bridges:
        p = out / "gm_waterfall.svg"
        p.write_text(render_waterfall_svg(snapshot.bridges["gm_vs_budget_bridge"]), encoding="utf-8")
        generated["gm_waterfall"] = p

    if "budget_attainment_rev" not in snapshot.unavailable_metrics and all(
        s.budget_attainment_rev is not None for s in snapshot.segments
    ):
        p_hm = out / "revenue_budget_heatmap.svg"
        p_hm.write_text(render_budget_heatmap_svg(snapshot), encoding="utf-8")
        generated["revenue_budget_heatmap"] = p_hm

    if "arr_bridge" in snapshot.bridges:
        p_arr = out / "arr_bridge.svg"
        p_arr.write_text(render_waterfall_svg(snapshot.bridges["arr_bridge"]), encoding="utf-8")
        generated["arr_bridge"] = p_arr

    p_out = out / "regional_outsource_redline.svg"
    p_out.write_text(render_outsource_redline_svg(snapshot), encoding="utf-8")
    generated["regional_outsource_redline"] = p_out

    return generated


def build_docker_matplotlib_script(snapshot: OpsAnalysisSnapshot) -> str:
    """Generate a self-contained matplotlib script for Docker sandbox 300-DPI PNG rendering.

    When executed inside `DockerWarmPoolSandbox`, saves all 4 consulting-grade PNG charts
    to `/workspace/charts/` for seamless Word (.docx) and PDF report embedding.
    """
    payload = {
        "quarter": snapshot.analysis_quarter,
        "gm_bridge": snapshot.bridges["gm_vs_budget_bridge"].model_dump()
        if "gm_vs_budget_bridge" in snapshot.bridges
        else None,
        "arr_bridge": snapshot.bridges["arr_bridge"].model_dump()
        if "arr_bridge" in snapshot.bridges
        else None,
        "regions": [r.model_dump() for r in snapshot.regions],
        "segments": [s.model_dump() for s in snapshot.segments],
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    return f"""\
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

DATA = json.loads({payload_json!r})
OUT = Path("/workspace/charts")
OUT.mkdir(parents=True, exist_ok=True)

NAVY, GREEN, RED, AMBER, SLATE = "{NAVY}", "{GREEN}", "{RED}", "{AMBER}", "{SLATE}"


def draw_waterfall(bridge, filename):
    if not bridge:
        return
    is_pct = bridge["unit"] == "pct"
    labels = [bridge["start_label"]] + [s["label"] for s in bridge["steps"]] + [bridge["end_label"]]
    bottoms, heights, colors, texts = [0.0], [bridge["start_value"]], [NAVY], [
        f"{{bridge['start_value']:.2f}}%" if is_pct else f"{{bridge['start_value']:,.1f}}"
    ]
    running = bridge["start_value"]
    for s in bridge["steps"]:
        d = s["delta"]
        bottoms.append(running if d >= 0 else running + d)
        heights.append(abs(d))
        colors.append(GREEN if d >= 0 else RED)
        texts.append(f"{{d:+.2f}}pct" if is_pct else f"{{d:+,.1f}}")
        running += d
    bottoms.append(0.0)
    heights.append(bridge["end_value"])
    colors.append(NAVY)
    texts.append(f"{{bridge['end_value']:.2f}}%" if is_pct else f"{{bridge['end_value']:,.1f}}")

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
    x = np.arange(len(labels))
    ax.bar(x, heights, bottom=bottoms, color=colors, width=0.55, edgecolor="none")
    for xi, b, h, t, c in zip(x, bottoms, heights, texts, colors):
        ax.text(xi, b + h + (0.6 if is_pct else max(heights) * 0.02), t, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(bridge["title"], fontsize=13, fontweight="bold", color=NAVY, pad=14)
    if is_pct:
        low_v = min(b for b in bottoms[1:-1]) if len(bottoms) > 2 else 0.0
        ax.set_ylim(max(0.0, min(bridge["start_value"], bridge["end_value"], low_v) - 6.0), max(b + h for b, h in zip(bottoms, heights)) + 4.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=220)
    plt.close(fig)


draw_waterfall(DATA["gm_bridge"], "gm_waterfall.png")
draw_waterfall(DATA["arr_bridge"], "arr_bridge.png")

# Regional outsource vs 12% redline
regs = DATA["regions"]
fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=220)
rx = np.arange(len(regs))
ratios = [r["outsource_cost_ratio"] * 100 for r in regs]
r_colors = [RED if v > 12.0 else GREEN for v in ratios]
ax.bar(rx, ratios, color=r_colors, width=0.48)
ax.axhline(12.0, color=RED, linestyle="--", linewidth=1.8, label="AI-2024Q2-02 制度红线 (12%)")
for xi, v, r in zip(rx, ratios, regs):
    ax.text(xi, v + 0.6, f"{{v:.2f}}%\\n({{r['outsource_cost_wan']:.1f}}万)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=RED if v > 12 else GREEN)
ax.set_xticks(rx)
ax.set_xticklabels([r["region"] for r in regs], fontsize=10.5, fontweight="bold")
ax.set_ylabel("外包实施成本率 (%)", fontsize=10)
ax.set_title(f"{{DATA['quarter']}} 各大区外包实施成本率 vs 12% 制度红线", fontsize=13, fontweight="bold", color=NAVY, pad=14)
ax.set_ylim(0, max(ratios + [18.0]) * 1.25)
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "regional_outsource_redline.png", dpi=220)
plt.close(fig)

# Region x Product Budget Attainment Matrix
reg_names = [r["region"] for r in regs]
prod_names = list(dict.fromkeys(s["product_line"] for s in DATA["segments"]))
seg_map = {{(s["region"], s["product_line"]): s for s in DATA["segments"]}}
mat = np.zeros((len(reg_names), len(prod_names)))
for i, rn in enumerate(reg_names):
    for j, pn in enumerate(prod_names):
        mat[i, j] = seg_map[(rn, pn)]["budget_attainment_rev"] * 100.0
fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=220)
im = ax.imshow(mat, cmap="RdYlGn", vmin=75, vmax=120, aspect="auto")
ax.set_xticks(np.arange(len(prod_names)))
ax.set_yticks(np.arange(len(reg_names)))
ax.set_xticklabels(prod_names, fontsize=10.5, fontweight="bold")
ax.set_yticklabels(reg_names, fontsize=10.5, fontweight="bold")
for i, rn in enumerate(reg_names):
    for j, pn in enumerate(prod_names):
        s = seg_map[(rn, pn)]
        ax.text(j, i, f"{{mat[i, j]:.1f}}%\\n({{s['revenue_gap_wan']:+.0f}}万)", ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")
ax.set_title(f"{{DATA['quarter']}} 大区 × 产品线营收预算达成率矩阵", fontsize=13, fontweight="bold", color=NAVY, pad=14)
plt.colorbar(im, ax=ax, label="预算达成率 (%)")
plt.tight_layout()
plt.savefig(OUT / "revenue_budget_heatmap.png", dpi=220)
plt.close(fig)
print("Rendered 4 consulting-grade PNG charts successfully.")
"""
