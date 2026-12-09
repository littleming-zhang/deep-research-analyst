"""PPT presentation skill library & custom .pptx master template store.

Provides built-in consulting-grade PPT style skills (color tokens, typography, layout rhythm,
and LLM slide-scripting guidance), optional YAML skill extension from `configs/skills/ppt/`,
and persistent storage/inspection for user-uploaded custom `.pptx` master templates.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pptx import Presentation
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


class PptPalette(BaseModel):
    """60-30-10 presentation color token system (6-digit hex without '#')."""

    bg: str = "FFFFFF"
    cover_bg: str = "152B49"
    surface: str = "F4F7FB"
    primary: str = "152B49"
    accent: str = "245FA7"
    text: str = "17263B"
    muted: str = "5B6B82"
    cover_text: str = "FFFFFF"
    border: str = "D8E2EE"
    positive: str = "167A59"
    warning: str = "B45309"
    danger: str = "C83E37"

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_hex_str(cls, value: Any) -> str:
        return str(value).strip().lstrip("#")


class PptSkill(BaseModel):
    """A reusable multi-agent PPT presentation skill defining visual tokens and scripting SOP."""

    skill_id: str
    name: str
    tagline: str
    description: str
    best_for: list[str] = Field(default_factory=list)
    default_slide_count: int = 10
    font_title: str = "Microsoft YaHei"
    font_body: str = "Microsoft YaHei"
    palette: PptPalette = Field(default_factory=PptPalette)
    prompt_instructions: str = ""
    layout_highlights: list[str] = Field(default_factory=list)


class PptTemplateMeta(BaseModel):
    """Metadata for a user-uploaded custom .pptx slide master template."""

    template_id: str
    name: str
    filename: str
    path: str
    slide_width_in: float
    slide_height_in: float
    layouts: list[str] = Field(default_factory=list)
    created_at: str


BUILTIN_PPT_SKILLS: list[PptSkill] = [
    PptSkill(
        skill_id="executive_navy",
        name="高管汇报 · 深蓝商务风",
        tagline="金字塔结论先行 + KPI 仪表盘卡片",
        description="面向 CEO / CFO / 管理层的经典企业经营复盘风格，深蓝封面稳重大气，正文浅底高可读，强调红黄绿灯诊断与量化行动路线图。",
        best_for=["月度/季度经营复盘（MBR/QBR）", "高管经营例会", "财务 BP 汇报"],
        default_slide_count=10,
        palette=PptPalette(
            bg="FFFFFF",
            cover_bg="152B49",
            surface="F3F6FB",
            primary="152B49",
            accent="245FA7",
            text="17263B",
            muted="5A6B82",
            cover_text="FFFFFF",
            border="D6E0EC",
        ),
        layout_highlights=["深蓝封面与目录", "高管核心 KPI 卡片阵", "图文左右双栏归因", "行动方案与收益汇总"],
        prompt_instructions=(
            "严格遵循金字塔原理：每页标题必须是一句含核心数字的结论（Action Title），"
            "优先安排封面 → 目录 → 执行摘要 → 核心 KPI 卡片页 → 图表/归因拆解页 → 风险与根因页 → 行动方案与 What-If 测算页 → 结束页。"
            "每页要点控制在 3~5 条，单条不超过 32 字，严禁大段文字堆砌。"
        ),
    ),
    PptSkill(
        skill_id="consulting_mbb",
        name="咨询复盘 · 麦肯锡极简风",
        tagline="Action Title 结论驱动 + 高密度数据表",
        description="顶级战略咨询交付物风格：克制留白、顶部细线标题栏、高信息密度对比表与结构化双栏分析，页脚标明数据出处与口径。",
        best_for=["战略诊断报告", "行业深度研究", "董事会专题评审"],
        default_slide_count=11,
        palette=PptPalette(
            bg="FFFFFF",
            cover_bg="0D223A",
            surface="F7F8FA",
            primary="0D223A",
            accent="0067B1",
            text="1A202C",
            muted="64748B",
            cover_text="FFFFFF",
            border="CBD5E1",
        ),
        layout_highlights=["顶部 Action Title 结论条", "高密度结构化表格", "MECE 双栏拆解", "底部可审计来源脚注"],
        prompt_instructions=(
            "采用顶级咨询公司（MBB）汇报标准：每一页标题必须是可独立阅读的完整判断句（MECE 逻辑递进）；"
            "多使用 table_slide 和 two_column 展示维度对比，并在每页 source_footer 保留关键数据来源或引用编号。"
        ),
    ),
    PptSkill(
        skill_id="board_dark",
        name="董事会路演 · 暗夜科技风",
        tagline="深邃暗底高对比 + 大字核心数字",
        description="专为大屏投屏与高管路演设计的深色科技主题，靛蓝暗底配青绿荧光强调色，核心指标和关键图表拥有极强视觉聚焦力。",
        best_for=["董事会/投委会路演", "大屏汇报演示", "AI/科技行业研报"],
        default_slide_count=9,
        palette=PptPalette(
            bg="0F172A",
            cover_bg="090E1C",
            surface="1E293B",
            primary="38BDF8",
            accent="2DD4BF",
            text="F1F5F9",
            muted="94A3B8",
            cover_text="F8FAFC",
            border="334155",
            positive="34D399",
            warning="FBBF24",
            danger="F87171",
        ),
        layout_highlights=["暗夜大屏高对比", "大字号核心指标卡", "精炼短句零冗余", "高聚焦图表页"],
        prompt_instructions=(
            "面向大屏演示：语言极致凝练，每页不超过 4 条短句，优先突出最具冲击力的 3~4 个核心指标（kpi_cards）和核心图表（chart_insight），"
            "确保观众 3 秒内抓住每页核心结论。"
        ),
    ),
    PptSkill(
        skill_id="clean_editorial",
        name="行业研报 · 清雅浅色风",
        tagline="杂志级舒适留白 + 叙事双栏阅读",
        description="温暖克制的浅米白纸感配色，适合外发阅读、客户分享与跨部门传阅，兼顾专业度与阅读舒适度。",
        best_for=["外发行业白皮书", "客户分享材料", "研究专题综述"],
        default_slide_count=10,
        palette=PptPalette(
            bg="FAF8F5",
            cover_bg="2B3A4A",
            surface="FFFFFF",
            primary="2B3A4A",
            accent="C06C3E",
            text="262B31",
            muted="6B7280",
            cover_text="FAF8F5",
            border="E5DFD5",
            positive="2D7A5E",
            warning="B4691E",
            danger="B8403A",
        ),
        layout_highlights=["温暖纸感浅底", "赤陶橙强调色", "清晰叙事层次", "适合离线阅读与导出"],
        prompt_instructions=(
            "面向异步阅读与跨团队分享：每页给出清晰的背景语境（subtitle）和有温度的洞察总结（callout），"
            "保持逻辑连贯、过渡自然，图表页辅以 3 条清晰解读要点。"
        ),
    ),
    PptSkill(
        skill_id="data_story",
        name="数据洞察 · 视觉叙事风",
        tagline="图表主导 + 异常诊断对比卡",
        description="以数据可视化与指标对比为中心的现代分析风格，强调异常定位、因子归因与量化改善测算，适合业务复盘评审会。",
        best_for=["单指标异动诊断", "运营数据分析汇报", "增长/留存复盘"],
        default_slide_count=9,
        palette=PptPalette(
            bg="F8FAFC",
            cover_bg="134E4A",
            surface="FFFFFF",
            primary="0F766E",
            accent="0284C7",
            text="0F172A",
            muted="475569",
            cover_text="FFFFFF",
            border="CBD5E1",
            positive="059669",
            warning="D97706",
            danger="DC2626",
        ),
        layout_highlights=["青绿现代数据配色", "高频图表深度解读", "红黄灯异常穿透", "What-If 收益测算"],
        prompt_instructions=(
            "以数据叙事为核心：尽量将所有可用图表安排进独立的 chart_insight 页，并在左侧或下方给出直接的量化归因和业务动作；"
            "用清晰数字对比现状与目标差距。"
        ),
    ),
]


def load_ppt_skills(project_root: Path | None = None) -> list[PptSkill]:
    """Return built-in PPT skills merged with any custom YAML skills in `configs/skills/ppt/`."""
    skills_by_id: dict[str, PptSkill] = {s.skill_id: s for s in BUILTIN_PPT_SKILLS}
    if project_root is not None:
        custom_dir = project_root / "configs" / "skills" / "ppt"
        if custom_dir.is_dir():
            for path in sorted(custom_dir.glob("*.yaml")):
                try:
                    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and raw.get("skill_id"):
                        skill = PptSkill.model_validate(raw)
                        skills_by_id[skill.skill_id] = skill
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping invalid PPT skill file %s: %s", path.name, exc)
    return list(skills_by_id.values())


def get_ppt_skill(skill_id: str, project_root: Path | None = None) -> PptSkill:
    skills = load_ppt_skills(project_root)
    for s in skills:
        if s.skill_id == skill_id:
            return s
    return skills[0]


class PptTemplateStore:
    """Stores and inspects user-uploaded custom `.pptx` master templates."""

    def __init__(self, root_dir: Path) -> None:
        self.root = root_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "templates.json"

    def _read_index(self) -> list[dict[str, Any]]:
        if not self._index_path.is_file():
            return []
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []

    def _write_index(self, items: list[dict[str, Any]]) -> None:
        self._index_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def list_templates(self) -> list[PptTemplateMeta]:
        valid: list[PptTemplateMeta] = []
        for raw in self._read_index():
            try:
                meta = PptTemplateMeta.model_validate(raw)
                if Path(meta.path).is_file():
                    valid.append(meta)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid PPT template entry: %s", exc)
        return valid

    def get_template(self, template_id: str) -> PptTemplateMeta | None:
        for meta in self.list_templates():
            if meta.template_id == template_id:
                return meta
        return None

    def save_template(self, filename: str, content: bytes, *, display_name: str = "") -> PptTemplateMeta:
        clean_name = Path(filename).name
        if not clean_name.lower().endswith(".pptx"):
            raise ValueError("仅支持上传 .pptx 格式的 PowerPoint 母版文件")
        if len(content) > 30 * 1024 * 1024:
            raise ValueError("母版文件大小不能超过 30MB")

        template_id = f"tpl_{uuid.uuid4().hex[:10]}"
        dest = self.root / f"{template_id}_{clean_name}"
        dest.write_bytes(content)

        # Validate & inspect layouts with python-pptx
        try:
            prs = Presentation(str(dest))
            width_in = round(float(prs.slide_width) / 914400.0, 2)
            height_in = round(float(prs.slide_height) / 914400.0, 2)
            layouts = [str(layout.name or f"Layout {idx}") for idx, layout in enumerate(prs.slide_layouts)]
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise ValueError(f"无法解析 .pptx 母版文件，请确认文件未损坏：{exc}") from exc

        meta = PptTemplateMeta(
            template_id=template_id,
            name=(display_name or Path(clean_name).stem).strip(),
            filename=clean_name,
            path=str(dest),
            slide_width_in=width_in,
            slide_height_in=height_in,
            layouts=layouts,
            created_at=datetime.now(UTC).isoformat(),
        )
        items = [m.model_dump() for m in self.list_templates()]
        items.insert(0, meta.model_dump())
        self._write_index(items)
        return meta

    def delete_template(self, template_id: str) -> bool:
        items = self.list_templates()
        target = next((m for m in items if m.template_id == template_id), None)
        if target is None:
            return False
        Path(target.path).unlink(missing_ok=True)
        remaining = [m.model_dump() for m in items if m.template_id != template_id]
        self._write_index(remaining)
        return True
