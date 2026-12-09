"""LLM-scripted consulting-grade PowerPoint (.pptx) generator with custom master template support.

Two-stage pipeline:
1. `plan_presentation_deck`: Uses LLM (with deterministic Markdown fallback) + selected PPT skill
   + user custom prompt to distill a long report & OpsAnalysisSnapshot into a structured `PresentationDeck`
   (cover, toc, executive_summary, kpi_cards, chart_insight, table_slide, two_column, recommendations, closing).
2. `render_deck_to_pptx`: Renders `PresentationDeck` to `.pptx` via `python-pptx`, supporting:
   - Built-in PPT skill themes (16:9 widescreen, 60-30-10 palettes, KPI cards, native tables, embedded PNG charts)
   - User-uploaded custom `.pptx` slide master templates (preserving Slide Master, Theme, Logos, Layouts).
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import re
from pathlib import Path
from typing import Any, Literal

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pydantic import BaseModel, Field

from deep_research.core.llm import invoke_structured
from deep_research.domain.biz_kit import OpsAnalysisSnapshot
from deep_research.domain.exporters import _rasterize_chart_to_png
from deep_research.domain.ppt_skills import PptPalette, PptSkill, get_ppt_skill

logger = logging.getLogger(__name__)

SlideType = Literal[
    "cover",
    "toc",
    "executive_summary",
    "kpi_cards",
    "chart_insight",
    "table_slide",
    "two_column",
    "recommendations",
    "closing",
]


class SlideKpiItem(BaseModel):
    label: str
    value: str
    delta: str = ""
    status: Literal["positive", "warning", "danger", "neutral"] = "neutral"


class SlideColumn(BaseModel):
    heading: str = ""
    bullets: list[str] = Field(default_factory=list)


class SlideSpec(BaseModel):
    slide_type: SlideType
    title: str = Field(..., description="简洁有力的 Action Title（结论式标题）")
    subtitle: str = Field(default="", description="副标题或语境说明")
    bullets: list[str] = Field(default_factory=list, description="核心要点列表（每页 3~5 条，简洁精炼）")
    kpi_items: list[SlideKpiItem] = Field(default_factory=list, description="KPI 卡片项（3~6 个）")
    left_column: SlideColumn | None = None
    right_column: SlideColumn | None = None
    table_headers: list[str] = Field(default_factory=list)
    table_rows: list[list[str]] = Field(default_factory=list)
    chart_key: str = Field(default="", description="必须来自可用图表键名列表；无匹配图表时留空")
    callout: str = Field(default="", description="页底/侧边高亮洞察提示框")
    source_footer: str = Field(default="", description="数据来源或引用标注")
    speaker_notes: str = Field(default="", description="演讲者备注")


class PresentationDeck(BaseModel):
    deck_title: str
    deck_subtitle: str = ""
    style_notes: str = ""
    slides: list[SlideSpec] = Field(default_factory=list)


_PPT_PLANNER_SYSTEM = """你是顶级战略咨询演示文稿设计师（Presentation Architect Agent）。
你的任务是将深度研究/经营分析报告提炼成一份结构清晰、可直接上会演示的 PowerPoint 幻灯片脚本（PresentationDeck JSON）。

核心设计原则：
1. 必须包含清晰的故事线：cover（封面）→ toc（目录）→ executive_summary（执行摘要）→ kpi_cards（如有核心指标）→ chart_insight / table_slide / two_column（核心分析页）→ recommendations（结论与行动建议）→ closing（结束页）。
2. 每页标题必须是结论式标题（Action Title），不要写“第二章”“数据分析”等空洞标题。
3. 严禁文字堆砌：每页 bullets 保持 3~5 条，单条控制在 35 字以内；表格最多 6 列 × 7 行。
4. 数字必须 100% 忠于原报告与经营快照，严禁编造或篡改任何数值。
5. 如果输入中提供了「可用图表键名」，请尽可能为关键图表安排独立的 `chart_insight` 页面，并在 `chart_key` 中精确填写对应键名。
6. 严格遵守下方所选 PPT 风格 Skill 的设计准则及用户的个性化描述要求。"""


def _rgb(hex_str: str) -> RGBColor:
    clean = hex_str.strip().lstrip("#")
    if len(clean) != 6:
        clean = "152B49"
    return RGBColor(int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def _is_runnable_llm(llm: Any) -> bool:
    return llm is not None and (
        callable(getattr(llm, "with_structured_output", None))
        or callable(getattr(llm, "invoke", None))
    )


def _strip_md(text: str) -> str:
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_`#]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _fallback_build_deck(
    *,
    title: str,
    markdown: str,
    snapshot: OpsAnalysisSnapshot | None,
    chart_lookup: dict[str, Path],
    skill: PptSkill,
    target_slides: int,
) -> PresentationDeck:
    """Deterministic fallback deck builder when LLM is absent or structured call fails."""
    slides: list[SlideSpec] = []
    subtitle = (
        f"{snapshot.company} · {snapshot.analysis_quarter} 经营分析汇报"
        if snapshot
        else f"深度研究分析报告 · {dt.datetime.now().strftime('%Y-%m-%d')}"
    )
    slides.append(
        SlideSpec(
            slide_type="cover",
            title=title[:70],
            subtitle=subtitle,
            source_footer=f"风格模板：{skill.name}",
        )
    )

    # Parse ## sections from markdown
    sec_matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", markdown))
    sections: list[tuple[str, str]] = []
    for idx, m in enumerate(sec_matches):
        h = _strip_md(m.group(1))
        if any(k in h for k in ("参考来源", "参考文献", "References")):
            continue
        start = m.end()
        end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else len(markdown)
        sections.append((h, markdown[start:end].strip()))

    if sections:
        slides.append(
            SlideSpec(
                slide_type="toc",
                title="汇报议程与核心结构",
                subtitle="按金字塔逻辑逐层展开结论、归因与行动方案",
                bullets=[sec_title[:48] for sec_title, _ in sections[:6]],
            )
        )

    if snapshot and snapshot.executive_kpis:
        kpis: list[SlideKpiItem] = []
        for k in snapshot.executive_kpis[:6]:
            val = f"{k.actual * 100:.2f}%" if k.unit == "%" else f"{k.actual:,.2f}{k.unit}"
            delta = ""
            if k.attainment is not None:
                delta = f"达成 {k.attainment * 100:.1f}%"
            elif k.vs_budget is not None and k.unit == "%":
                delta = f"vs预算 {k.vs_budget * 100:+.2f}pct"
            st: Literal["positive", "warning", "danger", "neutral"] = (
                "danger"
                if k.traffic_light == "red"
                else "warning"
                if k.traffic_light == "yellow"
                else "positive"
                if k.traffic_light == "green"
                else "neutral"
            )
            kpis.append(SlideKpiItem(label=k.name, value=val, delta=delta, status=st))
        slides.append(
            SlideSpec(
                slide_type="kpi_cards",
                title=f"{snapshot.analysis_quarter} 核心经营 KPI 达成速览",
                subtitle=f"数据源：{snapshot.source_label}",
                kpi_items=kpis,
                callout="所有核心数字均来自 Stage 1 确定性财务核算引擎，零幻觉可审计。",
                source_footer="来源：[biz_scorecard]",
            )
        )

    chart_keys = list(chart_lookup.keys())
    used_charts: set[str] = set()

    for idx, (sec_title, sec_body) in enumerate(sections):
        if len(slides) >= max(target_slides - 1, 6):
            break
        # Check if section contains a markdown table
        lines = [ln.strip() for ln in sec_body.splitlines() if ln.strip()]
        bullets = [
            _strip_md(ln.lstrip("-*• "))[:95]
            for ln in lines
            if not ln.startswith(("|", "!", "#")) and len(_strip_md(ln)) >= 8
        ][:5]
        matched_chart = ""
        for ck in chart_keys:
            if ck not in used_charts and (ck in sec_body or Path(ck).name in sec_body):
                matched_chart = ck
                used_charts.add(ck)
                break
        if not matched_chart and idx < len(chart_keys) and chart_keys[idx] not in used_charts:
            matched_chart = chart_keys[idx]
            used_charts.add(matched_chart)

        if matched_chart:
            slides.append(
                SlideSpec(
                    slide_type="chart_insight",
                    title=sec_title[:56],
                    subtitle="关键图表可视化与核心业务洞察",
                    bullets=bullets[:4] or ["核心指标趋势与偏差可视化拆解。"],
                    chart_key=matched_chart,
                    source_footer="来源：系统生成分析图表与可审计证据池",
                )
            )
        elif idx == len(sections) - 1:
            slides.append(
                SlideSpec(
                    slide_type="recommendations",
                    title=sec_title[:56],
                    subtitle="可落地止血动作与下阶段关键抓手",
                    bullets=bullets[:5] or ["结合根因诊断推进责任人闭环落地。"],
                )
            )
        elif len(bullets) >= 4:
            mid = len(bullets) // 2
            slides.append(
                SlideSpec(
                    slide_type="two_column",
                    title=sec_title[:56],
                    left_column=SlideColumn(heading="核心事实与现象", bullets=bullets[:mid]),
                    right_column=SlideColumn(heading="深层归因与影响", bullets=bullets[mid:]),
                )
            )
        else:
            slides.append(
                SlideSpec(
                    slide_type="executive_summary",
                    title=sec_title[:56],
                    bullets=bullets or [_strip_md(sec_body)[:120] or "详见完整分析报告。"],
                )
            )

    slides.append(
        SlideSpec(
            slide_type="closing",
            title="感谢聆听 · Q&A",
            subtitle=f"{title[:60]} | Deep Research Analyst 自动生成",
        )
    )
    return PresentationDeck(
        deck_title=title,
        deck_subtitle=subtitle,
        style_notes=f"采用「{skill.name}」模板自动排版",
        slides=slides,
    )


def plan_presentation_deck(
    *,
    title: str,
    markdown: str,
    skill_id: str = "executive_navy",
    custom_prompt: str = "",
    slide_count: int | None = None,
    snapshot: OpsAnalysisSnapshot | None = None,
    chart_lookup: dict[str, Path] | None = None,
    llm: Any = None,
    project_root: Path | None = None,
) -> PresentationDeck:
    """Use LLM (or fallback) to distill report into a structured PresentationDeck."""
    skill = get_ppt_skill(skill_id, project_root=project_root)
    lookup = chart_lookup or {}
    target_slides = slide_count or skill.default_slide_count

    if not _is_runnable_llm(llm):
        return _fallback_build_deck(
            title=title,
            markdown=markdown,
            snapshot=snapshot,
            chart_lookup=lookup,
            skill=skill,
            target_slides=target_slides,
        )

    chart_desc = "\n".join(f"- {k} ({p.name})" for k, p in lookup.items()) or "（无可用图表）"
    kpi_summary = ""
    if snapshot:
        kpi_lines = [
            f"- {k.name}: {k.actual * 100:.2f}%" if k.unit == "%" else f"- {k.name}: {k.actual:,.2f} {k.unit}"
            for k in snapshot.executive_kpis[:8]
        ]
        kpi_summary = "\n核心确定性 KPI：\n" + "\n".join(kpi_lines)

    user_prompt = (
        f"报告标题：{title}\n"
        f"所选 PPT 风格 Skill：{skill.name}（{skill.tagline}）\n"
        f"Skill 设计规范：{skill.prompt_instructions}\n"
        f"目标页数：约 {target_slides} 页（含封面与结束页）\n"
        f"用户自定义风格/内容要求：{custom_prompt.strip() or '无，按所选 Skill 最佳咨询实践自动规划'}\n\n"
        f"可用图表键名（仅允许从以下列表填写 chart_key）：\n{chart_desc}\n"
        f"{kpi_summary}\n\n"
        f"完整报告 Markdown 正文：\n{markdown[:14000]}\n\n"
        "请输出结构化 PresentationDeck JSON："
    )
    try:
        deck = invoke_structured(
            llm,
            PresentationDeck,
            [
                ("system", _PPT_PLANNER_SYSTEM),
                ("user", user_prompt),
            ],
        )
        if deck.slides:
            return deck
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM PPT script planning failed, using deterministic fallback: %s", exc)

    return _fallback_build_deck(
        title=title,
        markdown=markdown,
        snapshot=snapshot,
        chart_lookup=lookup,
        skill=skill,
        target_slides=target_slides,
    )


def _clear_existing_slides(prs: Presentation) -> None:
    """Remove any template sample slides while preserving Slide Master, Layouts, and Theme."""
    sld_id_lst = prs.slides._sldIdLst
    for sld_id in list(sld_id_lst):
        r_id = sld_id.rId
        prs.part.drop_rel(r_id)
        sld_id_lst.remove(sld_id)


def _pick_layout(prs: Presentation, preferred_keywords: tuple[str, ...], fallback_idx: int) -> Any:
    layouts = list(prs.slide_layouts)
    if not layouts:
        raise ValueError("PPT 母版中不包含可用版式")
    for kw in preferred_keywords:
        kw_low = kw.lower()
        for layout in layouts:
            if kw_low in (layout.name or "").lower():
                return layout
    return layouts[min(fallback_idx, len(layouts) - 1)]


def _set_slide_bg(slide: Any, hex_color: str) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = _rgb(hex_color)


def _add_textbox(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    font_name: str,
    font_size: int,
    color_hex: str,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> Any:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = _rgb(color_hex)
    return box


def _add_bullets_box(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    bullets: list[str],
    *,
    font_name: str,
    font_size: int,
    color_hex: str,
    accent_hex: str,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, b in enumerate(bullets[:6]):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.line_spacing = 1.25
        dot = p.add_run()
        dot.text = "▪  "
        dot.font.name = font_name
        dot.font.size = Pt(font_size)
        dot.font.bold = True
        dot.font.color.rgb = _rgb(accent_hex)

        run = p.add_run()
        run.text = b[:140]
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = _rgb(color_hex)


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill_hex: str,
    border_hex: str,
    top_bar_hex: str | None = None,
) -> Any:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = _rgb(fill_hex)
    card.line.color.rgb = _rgb(border_hex)
    card.line.width = Pt(1)
    if top_bar_hex:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = _rgb(top_bar_hex)
        bar.line.fill.background()
    return card


def _resolve_chart_path(chart_key: str, chart_lookup: dict[str, Path]) -> Path | None:
    if not chart_key:
        return None
    norm = chart_key.strip().replace("\\", "/")
    if norm in chart_lookup:
        return chart_lookup[norm]
    for k, v in chart_lookup.items():
        if k.endswith(norm) or Path(k).stem == Path(norm).stem or v.name == Path(norm).name:
            return v
    return None


def _add_header_and_footer(
    slide: Any,
    spec: SlideSpec,
    *,
    slide_idx: int,
    total_slides: int,
    w_in: float,
    h_in: float,
    palette: PptPalette,
    skill: PptSkill,
    use_custom_master: bool,
) -> float:
    """Render slide Action Title, subtitle, accent divider, and footer; returns content start Y (inches)."""
    if use_custom_master and slide.shapes.title is not None:
        slide.shapes.title.text = spec.title[:80]
        content_top = 1.65
    else:
        # Left vertical accent pill + Action Title
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.42), Inches(0.09), Inches(0.52)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = _rgb(palette.accent)
        bar.line.fill.background()

        _add_textbox(
            slide,
            0.75,
            0.36,
            w_in - 1.35,
            0.65,
            spec.title[:80],
            font_name=skill.font_title,
            font_size=24,
            color_hex=palette.primary,
            bold=True,
        )
        content_top = 1.18
        if spec.subtitle:
            _add_textbox(
                slide,
                0.75,
                0.96,
                w_in - 1.35,
                0.38,
                spec.subtitle[:110],
                font_name=skill.font_body,
                font_size=13,
                color_hex=palette.muted,
            )
            content_top = 1.44
        # Thin divider rule
        line = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(0.55),
            Inches(content_top - 0.08),
            Inches(w_in - 1.1),
            Inches(0.02),
        )
        line.fill.solid()
        line.fill.fore_color.rgb = _rgb(palette.border)
        line.line.fill.background()

    # Footer
    footer_text = spec.source_footer or "Deep Research Analyst · 可审计智能研究工作台"
    _add_textbox(
        slide,
        0.55,
        h_in - 0.45,
        w_in - 2.0,
        0.3,
        footer_text[:100],
        font_name=skill.font_body,
        font_size=10,
        color_hex=palette.muted,
    )
    _add_textbox(
        slide,
        w_in - 1.3,
        h_in - 0.45,
        0.75,
        0.3,
        f"{slide_idx} / {total_slides}",
        font_name=skill.font_body,
        font_size=10,
        color_hex=palette.muted,
        align=PP_ALIGN.RIGHT,
    )
    return content_top


def render_deck_to_pptx(
    deck: PresentationDeck,
    *,
    skill_id: str = "executive_navy",
    chart_lookup: dict[str, Path] | None = None,
    template_path: Path | None = None,
    project_root: Path | None = None,
) -> bytes:
    """Render a PresentationDeck into a `.pptx` binary stream."""
    skill = get_ppt_skill(skill_id, project_root=project_root)
    palette = skill.palette
    lookup = chart_lookup or {}
    use_custom_master = bool(template_path and template_path.is_file())

    if use_custom_master and template_path is not None:
        prs = Presentation(str(template_path))
        _clear_existing_slides(prs)
    else:
        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

    w_in = float(prs.slide_width) / 914400.0
    h_in = float(prs.slide_height) / 914400.0
    total = len(deck.slides)

    for idx, spec in enumerate(deck.slides, start=1):
        if use_custom_master:
            if spec.slide_type in {"cover", "closing"}:
                layout = _pick_layout(prs, ("title slide", "cover", "标题"), 0)
            else:
                layout = _pick_layout(prs, ("blank", "title only", "空白", "仅标题", "content"), 6)
            slide = prs.slides.add_slide(layout)
        else:
            blank_layout = _pick_layout(prs, ("blank", "空白"), 6)
            slide = prs.slides.add_slide(blank_layout)

        if spec.speaker_notes:
            try:
                slide.notes_slide.notes_text_frame.text = spec.speaker_notes
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping speaker notes for slide %d: %s", idx, exc)

        # ---- COVER / CLOSING ----
        if spec.slide_type in {"cover", "closing"}:
            if not use_custom_master:
                _set_slide_bg(slide, palette.cover_bg)
                # Decorative geometric accent stripe
                stripe = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(0.32), Inches(h_in)
                )
                stripe.fill.solid()
                stripe.fill.fore_color.rgb = _rgb(palette.accent)
                stripe.line.fill.background()

                accent_rule = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE, Inches(1.1), Inches(2.25), Inches(1.4), Inches(0.08)
                )
                accent_rule.fill.solid()
                accent_rule.fill.fore_color.rgb = _rgb(palette.accent)
                accent_rule.line.fill.background()

                _add_textbox(
                    slide,
                    1.1,
                    2.55,
                    w_in - 2.2,
                    1.8,
                    spec.title,
                    font_name=skill.font_title,
                    font_size=36 if spec.slide_type == "cover" else 34,
                    color_hex=palette.cover_text,
                    bold=True,
                )
                if spec.subtitle:
                    _add_textbox(
                        slide,
                        1.1,
                        4.45,
                        w_in - 2.2,
                        0.9,
                        spec.subtitle,
                        font_name=skill.font_body,
                        font_size=18,
                        color_hex=palette.border,
                    )
                if spec.source_footer:
                    _add_textbox(
                        slide,
                        1.1,
                        h_in - 0.85,
                        w_in - 2.2,
                        0.4,
                        spec.source_footer,
                        font_name=skill.font_body,
                        font_size=12,
                        color_hex=palette.muted,
                    )
            else:
                if slide.shapes.title is not None:
                    slide.shapes.title.text = spec.title
                else:
                    _add_textbox(
                        slide, 1.0, 2.3, w_in - 2.0, 1.5, spec.title,
                        font_name=skill.font_title, font_size=34, color_hex=palette.primary, bold=True
                    )
                if len(slide.placeholders) > 1 and spec.subtitle:
                    slide.placeholders[1].text = spec.subtitle
                elif spec.subtitle:
                    _add_textbox(
                        slide, 1.0, 4.2, w_in - 2.0, 0.8, spec.subtitle,
                        font_name=skill.font_body, font_size=16, color_hex=palette.muted
                    )
            continue

        # ---- STANDARD CONTENT SLIDES ----
        if not use_custom_master:
            _set_slide_bg(slide, palette.bg)

        y_top = _add_header_and_footer(
            slide,
            spec,
            slide_idx=idx,
            total_slides=total,
            w_in=w_in,
            h_in=h_in,
            palette=palette,
            skill=skill,
            use_custom_master=use_custom_master,
        )
        usable_h = h_in - y_top - 0.65
        callout_h = 0.72 if spec.callout else 0.0
        body_h = usable_h - callout_h - (0.15 if spec.callout else 0.0)

        # 1. TOC
        if spec.slide_type == "toc":
            items = spec.bullets[:6]
            cols = 2 if len(items) >= 4 else 1
            card_w = (w_in - 1.1 - (0.35 if cols == 2 else 0)) / cols
            rows_per_col = (len(items) + cols - 1) // cols
            card_h = min(1.25, (body_h - 0.25 * max(rows_per_col - 1, 0)) / max(rows_per_col, 1))
            for i_item, text in enumerate(items):
                c = i_item // rows_per_col
                r = i_item % rows_per_col
                cx = 0.55 + c * (card_w + 0.35)
                cy = y_top + 0.1 + r * (card_h + 0.22)
                _add_card(slide, cx, cy, card_w, card_h, fill_hex=palette.surface, border_hex=palette.border)
                _add_textbox(
                    slide, cx + 0.2, cy + 0.15, 0.75, 0.55, f"{i_item + 1:02d}",
                    font_name=skill.font_title, font_size=24, color_hex=palette.accent, bold=True
                )
                _add_textbox(
                    slide, cx + 0.95, cy + 0.2, card_w - 1.15, card_h - 0.3, text,
                    font_name=skill.font_body, font_size=15, color_hex=palette.text, bold=True
                )

        # 2. KPI CARDS
        elif spec.slide_type == "kpi_cards" and spec.kpi_items:
            items = spec.kpi_items[:6]
            cols = 3 if len(items) >= 3 else max(len(items), 1)
            rows = (len(items) + cols - 1) // cols
            gap_x, gap_y = 0.28, 0.28
            card_w = (w_in - 1.1 - gap_x * (cols - 1)) / cols
            card_h = min(2.15, (body_h - gap_y * max(rows - 1, 0)) / max(rows, 1))
            for i_k, kpi in enumerate(items):
                r, c = divmod(i_k, cols)
                cx = 0.55 + c * (card_w + gap_x)
                cy = y_top + 0.1 + r * (card_h + gap_y)
                bar_col = (
                    palette.danger
                    if kpi.status == "danger"
                    else palette.warning
                    if kpi.status == "warning"
                    else palette.positive
                    if kpi.status == "positive"
                    else palette.accent
                )
                _add_card(
                    slide, cx, cy, card_w, card_h,
                    fill_hex=palette.surface, border_hex=palette.border, top_bar_hex=bar_col
                )
                _add_textbox(
                    slide, cx + 0.22, cy + 0.22, card_w - 0.44, 0.4, kpi.label,
                    font_name=skill.font_body, font_size=13, color_hex=palette.muted, bold=True
                )
                _add_textbox(
                    slide, cx + 0.22, cy + 0.65, card_w - 0.44, 0.72, kpi.value,
                    font_name=skill.font_title, font_size=26, color_hex=palette.primary, bold=True
                )
                if kpi.delta:
                    _add_textbox(
                        slide, cx + 0.22, cy + card_h - 0.52, card_w - 0.44, 0.36, kpi.delta,
                        font_name=skill.font_body, font_size=12, color_hex=bar_col, bold=True
                    )

        # 3. CHART + INSIGHT
        elif spec.slide_type == "chart_insight":
            chart_path = _resolve_chart_path(spec.chart_key, lookup)
            raster = _rasterize_chart_to_png(chart_path) if chart_path else None
            if raster:
                png_bytes, pw, ph = raster
                chart_w = (w_in - 1.45) * 0.60
                chart_h = body_h - 0.15
                _add_card(
                    slide, 0.55, y_top + 0.08, chart_w, chart_h,
                    fill_hex="FFFFFF", border_hex=palette.border
                )
                # Fit image preserving aspect ratio inside card
                inner_w = chart_w - 0.24
                inner_h = chart_h - 0.24
                ratio = pw / max(ph, 1)
                if inner_w / max(inner_h, 0.1) > ratio:
                    draw_h = inner_h
                    draw_w = draw_h * ratio
                else:
                    draw_w = inner_w
                    draw_h = draw_w / max(ratio, 0.1)
                img_x = 0.55 + (chart_w - draw_w) / 2
                img_y = y_top + 0.08 + (chart_h - draw_h) / 2
                slide.shapes.add_picture(
                    io.BytesIO(png_bytes), Inches(img_x), Inches(img_y), width=Inches(draw_w), height=Inches(draw_h)
                )
                right_x = 0.55 + chart_w + 0.35
                right_w = w_in - right_x - 0.55
                _add_card(
                    slide, right_x, y_top + 0.08, right_w, chart_h,
                    fill_hex=palette.surface, border_hex=palette.border, top_bar_hex=palette.accent
                )
                _add_textbox(
                    slide, right_x + 0.22, y_top + 0.28, right_w - 0.44, 0.38, "核心数据解读",
                    font_name=skill.font_title, font_size=15, color_hex=palette.primary, bold=True
                )
                _add_bullets_box(
                    slide, right_x + 0.22, y_top + 0.72, right_w - 0.44, chart_h - 0.88,
                    spec.bullets or ["请结合左侧图表趋势查看详细指标拆解。"],
                    font_name=skill.font_body, font_size=13, color_hex=palette.text, accent_hex=palette.accent
                )
            else:
                _add_card(
                    slide, 0.55, y_top + 0.1, w_in - 1.1, body_h - 0.15,
                    fill_hex=palette.surface, border_hex=palette.border
                )
                _add_bullets_box(
                    slide, 0.85, y_top + 0.35, w_in - 1.7, body_h - 0.55,
                    spec.bullets,
                    font_name=skill.font_body, font_size=15, color_hex=palette.text, accent_hex=palette.accent
                )

        # 4. NATIVE TABLE SLIDE
        elif spec.slide_type == "table_slide" and spec.table_headers and spec.table_rows:
            headers = spec.table_headers[:6]
            rows_data = [r[: len(headers)] for r in spec.table_rows[:7]]
            n_rows = len(rows_data) + 1
            n_cols = len(headers)
            tbl_h = min(body_h - 0.2, 0.55 * n_rows + 0.2)
            tbl_shape = slide.shapes.add_table(
                n_rows, n_cols, Inches(0.55), Inches(y_top + 0.12), Inches(w_in - 1.1), Inches(tbl_h)
            )
            tbl = tbl_shape.table
            for c_idx, h_text in enumerate(headers):
                cell = tbl.cell(0, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = _rgb(palette.primary)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER
                r = p.add_run()
                r.text = str(h_text)[:30]
                r.font.name = skill.font_title
                r.font.size = Pt(12)
                r.font.bold = True
                r.font.color.rgb = _rgb("FFFFFF")
            for r_idx, row_vals in enumerate(rows_data, start=1):
                row_bg = palette.surface if r_idx % 2 == 0 else palette.bg
                for c_idx in range(n_cols):
                    val = str(row_vals[c_idx]) if c_idx < len(row_vals) else ""
                    cell = tbl.cell(r_idx, c_idx)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = _rgb(row_bg)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = cell.text_frame.paragraphs[0]
                    p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                    r = p.add_run()
                    r.text = val[:42]
                    r.font.name = skill.font_body
                    r.font.size = Pt(11)
                    r.font.color.rgb = _rgb(palette.text)

        # 5. TWO COLUMN
        elif spec.slide_type == "two_column" and (spec.left_column or spec.right_column):
            col_w = (w_in - 1.45) / 2
            for col_i, col in enumerate((spec.left_column, spec.right_column)):
                if col is None:
                    continue
                cx = 0.55 + col_i * (col_w + 0.35)
                bar_hex = palette.primary if col_i == 0 else palette.accent
                _add_card(
                    slide, cx, y_top + 0.1, col_w, body_h - 0.15,
                    fill_hex=palette.surface, border_hex=palette.border, top_bar_hex=bar_hex
                )
                if col.heading:
                    _add_textbox(
                        slide, cx + 0.25, y_top + 0.3, col_w - 0.5, 0.42, col.heading,
                        font_name=skill.font_title, font_size=16, color_hex=bar_hex, bold=True
                    )
                _add_bullets_box(
                    slide, cx + 0.25, y_top + 0.82, col_w - 0.5, body_h - 1.05,
                    col.bullets,
                    font_name=skill.font_body, font_size=14, color_hex=palette.text, accent_hex=bar_hex
                )

        # 6. EXECUTIVE SUMMARY / RECOMMENDATIONS / DEFAULT
        else:
            _add_card(
                slide, 0.55, y_top + 0.1, w_in - 1.1, body_h - 0.15,
                fill_hex=palette.surface, border_hex=palette.border, top_bar_hex=palette.accent
            )
            _add_bullets_box(
                slide, 0.85, y_top + 0.38, w_in - 1.7, body_h - 0.55,
                spec.bullets or [spec.subtitle or "核心分析结论详见完整研报。"],
                font_name=skill.font_body, font_size=15, color_hex=palette.text, accent_hex=palette.accent
            )

        # Optional bottom callout strip
        if spec.callout:
            cy = h_in - 0.62 - callout_h
            _add_card(
                slide, 0.55, cy, w_in - 1.1, callout_h,
                fill_hex=palette.surface, border_hex=palette.accent
            )
            _add_textbox(
                slide, 0.78, cy + 0.14, w_in - 1.56, callout_h - 0.22,
                f"核心提示：{spec.callout[:130]}",
                font_name=skill.font_body, font_size=12, color_hex=palette.primary, bold=True
            )

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()
