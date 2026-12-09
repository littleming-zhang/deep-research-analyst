"""Hybrid Document Parser: PyMuPDF Layout (XY-Cut) + Table Stitching + Section Tracking + Optional VLM.

Converts PDF / Markdown / Text files into structured `ParsedDocument` objects with:
- Multi-column reading order recovery (XY-Cut)
- Header/footer noise removal & English hyphenation repair
- Table extraction to Markdown + cross-page continued-table header propagation
- Section hierarchy (`section_path`) tracking across pages (PDF TOC + heading stack)
- Page role classification (`cover`, `toc`, `front_matter`, `body`, `references`, `appendix`)
- Optional on-demand DashScope Vision (Qwen-VL) fallback for scanned pages & embedded figures
- Optional file-hash disk cache to avoid redundant parsing/VLM spend
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from deep_research.core.observability import record_tool_call
from deep_research.core.schemas import FileMeta

logger = logging.getLogger(__name__)

PageRole = Literal["cover", "toc", "front_matter", "body", "references", "appendix"]
ElementKind = Literal["heading", "text", "table", "figure", "footnote"]

DEFAULT_SKIP_PAGE_ROLES: tuple[PageRole, ...] = ("cover", "toc", "references")

_PAGE_NUM_RE = re.compile(
    r"^(?:[-—–·\s]*\d{1,4}[-—–·\s]*|\d{1,4}\s*/\s*\d{1,4}|page\s*\d+(?:\s*(?:of|/)\s*\d+)?|第\s*\d+\s*页(?:\s*共\s*\d+\s*页)?)$",
    re.IGNORECASE,
)
_CN_CHECKBOX_NOISE_RE = re.compile(
    r"^[□☑✓√×\uf052\uf0a3\s]*(?:适用|不适用)[□☑✓√×\uf052\uf0a3\s]*(?:适用|不适用)?[□☑✓√×\uf052\uf0a3\s]*$"
)
_TOC_NOISE_RE = re.compile(
    r"^(?:OLE_LINK\d+|_Toc\d+|_Ref\d+|_Hlk\d+|Bookmark\d+|\d+(?:\s*/\s*\d+)?)$",
    re.IGNORECASE,
)
_ARXIV_WATERMARK_RE = re.compile(r"^arXiv:\d{4}\.\d+(?:v\d+)?\b", re.IGNORECASE)
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_TOC_LINE_RE = re.compile(
    r"^.{2,90}?(?:[\.·…•\u2026]{3,}\s*\d{1,4}|\s{2,}\d{1,4})\s*$"
)
_TOC_TITLE_RE = re.compile(r"^(?:目\s*录|table\s+of\s+contents|contents)$", re.IGNORECASE)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:[1-9]\d{0,2}|[ivxlcdm]{1,6})$", re.IGNORECASE)
_FINANCIAL_TABLE_GUARD_RE = re.compile(
    r"(?:consolidated\s+statement|balance\s+sheet|statements?\s+of\s+(?:income|operations|cash\s+flows|equity|earnings)|"
    r"\(in\s+(?:millions|thousands|billions)|[$€£¥]\s*\d|\d{1,3},\d{3}|"
    r"合并资产负债表|合并利润表|合并现金流量表|母公司资产负债表|母公司利润表|母公司现金流量表|"
    r"主要会计数据和财务指标|分季度主要财务数据|单位\s*[:：]\s*元)",
    re.IGNORECASE,
)
_CN_H1_RE = re.compile(r"^第[一二三四五六七八九十百0-9]+[章节篇部]\s*\S*")
_CN_H2_RE = re.compile(r"^[一二三四五六七八九十]+[、.．]\s*\S+")
_ROMAN_H1_RE = re.compile(r"^[IVX]{1,4}\.\s+[A-Z][A-Za-z0-9\s\-\u2013\u2014:&/]{2,70}$")
_LETTER_H2_RE = re.compile(r"^[A-Z]\.\s+[A-Z][A-Za-z0-9\s\-\u2013\u2014:&/]{2,70}$")
_NUM_H1_RE = re.compile(r"^(?:\d{1,2}[.、．]\s*[A-Z\u4e00-\u9fff]\S*|\d{1,2}\s+[A-Z][A-Za-z]\S*)")
_NUM_H2_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.?\s+\S+")
_NUM_H3_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{1,2}\.?\s+\S+")
_KNOWN_H1_RE = re.compile(
    r"^(?:abstract|introduction|related\s+work|background|methodology|methods?|experiments?|"
    r"evaluation|results?|discussion|limitations?|conclusion[s]?|references|bibliography|"
    r"acknowledgements?|appendix(?:\s+[a-z0-9]+)?|摘要|引言|绪论|相关工作|方法|实验|结论|参考文献|致谢|附录)\b",
    re.IGNORECASE,
)
_REFERENCES_RE = re.compile(
    r"^(?:(?:\d+|[IVX]{1,4})\.?\s*)?(?:references|bibliography|参考文献|acknowledgements?|致谢)\b",
    re.IGNORECASE,
)
_APPENDIX_RE = re.compile(r"^(?:appendix(?:\s+[a-z0-9]+)?|附录)\b", re.IGNORECASE)
_FRONT_MATTER_RE = re.compile(
    r"(?:重要提示|释义|董事长致辞|总裁致辞|致辞|公司简介|公司概况|基本情况|"
    r"董事[、,，]?监事|高级管理人员|人物介绍|免责声明|声明与承诺|前言|序言|引言|"
    r"preface|foreword|disclaimer|executive\s+summary|letter\s+to\s+shareholders)",
    re.IGNORECASE,
)
_FIGURE_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?\.?\s*\d+|图\s*\d+)\s*[:.：]?", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^(?:tab(?:le)?\.?\s*\d+|表\s*\d+)\s*[:.：]?", re.IGNORECASE)
_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?\.?\s*\d+|图\s*\d+|表\s*\d+|tab(?:le)?\.?\s*\d+)", re.IGNORECASE)
_HAS_WORD_RE = re.compile(r"[A-Za-z]{2,}|[\u4e00-\u9fff]{2,}")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_FOOTNOTE_START_RE = re.compile(r"^(?:[∗*†‡§]|\d{1,2}\s*(?=[A-Z\u4e00-\u9fff])|注\s*[:：]|note\s*:)", re.IGNORECASE)
_FOOTNOTE_HINT_RE = re.compile(
    r"(?:corresponding\s+author|is\s+with|university|institute|department|email|@|https?://|equal\s+contribution|通讯作者|注[:：])",
    re.IGNORECASE,
)
_LOWER_CONT_RE = re.compile(r"^[a-z]{2,}(?:\b|-)")
_HYPHEN_END_RE = re.compile(r"[A-Za-z]{2,}-$")
_EQ_NUM_END_RE = re.compile(r"\(\d+\)\s*$")
_LIST_START_RE = re.compile(r"^(?:[•●▪◦\-–—*]|\(?[0-9a-zA-Z]{1,2}\)|[0-9]{1,2}\.)\s+")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


# ---------------------------------------------------------------------------
# Structured Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedElement:
    """Single layout-ordered semantic unit extracted from a document page."""

    kind: ElementKind
    content: str
    page: int
    section_path: tuple[str, ...] = ()
    page_role: PageRole = "body"
    bbox: tuple[float, float, float, float] | None = None
    heading_level: int | None = None
    table_headers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "content": self.content,
            "page": self.page,
            "section_path": list(self.section_path),
            "page_role": self.page_role,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "heading_level": self.heading_level,
            "table_headers": list(self.table_headers),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedElement:
        raw_bbox = data.get("bbox")
        bbox = (
            (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if isinstance(raw_bbox, list) and len(raw_bbox) == 4
            else None
        )
        return cls(
            kind=data["kind"],
            content=str(data["content"]),
            page=int(data["page"]),
            section_path=tuple(str(s) for s in data.get("section_path", [])),
            page_role=data.get("page_role", "body"),
            bbox=bbox,
            heading_level=data.get("heading_level"),
            table_headers=tuple(str(h) for h in data.get("table_headers", [])),
        )


@dataclass(frozen=True)
class ParsedPage:
    """Structured representation of one document page."""

    page_num: int
    elements: list[ParsedElement]
    markdown: str
    page_role: PageRole = "body"
    skip_indexing: bool = False
    used_vision: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_num": self.page_num,
            "elements": [el.to_dict() for el in self.elements],
            "markdown": self.markdown,
            "page_role": self.page_role,
            "skip_indexing": self.skip_indexing,
            "used_vision": self.used_vision,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedPage:
        return cls(
            page_num=int(data["page_num"]),
            elements=[ParsedElement.from_dict(e) for e in data.get("elements", [])],
            markdown=str(data.get("markdown", "")),
            page_role=data.get("page_role", "body"),
            skip_indexing=bool(data.get("skip_indexing", False)),
            used_vision=bool(data.get("used_vision", False)),
        )


@dataclass(frozen=True)
class ParsedDocument:
    """Complete parsed document with chapter outline and skipped noise-page telemetry."""

    file_id: str
    filename: str
    file_hash: str
    pages: list[ParsedPage]
    toc_outline: list[tuple[int, str, int]] = field(default_factory=list)
    skipped_pages: list[tuple[int, PageRole]] = field(default_factory=list)

    def indexable_pages(self) -> list[ParsedPage]:
        return [p for p in self.pages if not p.skip_indexing and (p.elements or p.markdown.strip())]

    def to_page_tuples(self) -> list[tuple[int | None, str]]:
        return [(p.page_num, p.markdown) for p in self.indexable_pages()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "file_hash": self.file_hash,
            "pages": [p.to_dict() for p in self.pages],
            "toc_outline": [list(item) for item in self.toc_outline],
            "skipped_pages": [list(item) for item in self.skipped_pages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedDocument:
        return cls(
            file_id=str(data.get("file_id", "")),
            filename=str(data.get("filename", "")),
            file_hash=str(data.get("file_hash", "")),
            pages=[ParsedPage.from_dict(p) for p in data.get("pages", [])],
            toc_outline=[
                (int(item[0]), str(item[1]), int(item[2]))
                for item in data.get("toc_outline", [])
                if len(item) == 3
            ],
            skipped_pages=[
                (int(item[0]), item[1])
                for item in data.get("skipped_pages", [])
                if len(item) == 2
            ],
        )


# ---------------------------------------------------------------------------
# Pluggable Vision Provider (Alibaba Cloud Bailian / Qwen-VL)
# ---------------------------------------------------------------------------


class VisionParserProvider(Protocol):
    """Protocol for VLM-assisted scanned page OCR and embedded figure understanding."""

    def parse_page_image(self, image_bytes: bytes, page_num: int) -> str: ...

    def describe_figure(self, image_bytes: bytes, caption: str = "") -> str: ...


class DashScopeVisionParser:
    """OpenAI-compatible Qwen-VL client via Alibaba Cloud Bailian (DashScope)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-vl-plus",
        timeout_seconds: int = 45,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client

    def _call_vision(self, image_bytes: bytes, prompt: str) -> str:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        last_exc: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.endpoint,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(self.endpoint, headers=headers, json=payload)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"DashScope Vision transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                record_tool_call(
                    "rag.vision",
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    units=1,
                )
                choices = resp.json().get("choices", [])
                if not choices:
                    return ""
                content = choices[0].get("message", {}).get("content", "")
                if isinstance(content, list):
                    return "\n".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("text")
                    ).strip()
                return str(content).strip()
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(0.5 * (2**attempt))

        raise RuntimeError(f"阿里云百炼 Vision 解析失败: {last_exc}") from last_exc

    def parse_page_image(self, image_bytes: bytes, page_num: int) -> str:
        prompt = (
            f"请将这第 {page_num} 页文档/幻灯片图片忠实转换为干净的 Markdown：\n"
            "1. 保留原有的标题层级（用 # / ## / ###）；\n"
            "2. 所有表格必须还原为规范的 Markdown 表格，确保行列与数字精确；\n"
            "3. 若包含折线图/柱状图/架构图，请用 `[图表解读]` 段落提炼关键数值、趋势与核心结论；\n"
            "4. 忽略页眉、页脚和页码，不要编造图片中不存在的内容。"
        )
        return self._call_vision(image_bytes, prompt)

    def describe_figure(self, image_bytes: bytes, caption: str = "") -> str:
        caption_hint = f"\n图注参考：{caption}" if caption else ""
        prompt = (
            "请简明、准确地解读这张文档插图/图表（如折线图、柱状图、饼图、架构图）：\n"
            "1. 提取坐标轴/维度名称、关键数据点、最大值/最小值与变化趋势；\n"
            "2. 若是架构图/流程图，按逻辑顺序概括核心模块与数据流向；\n"
            "3. 用 2-5 句中文客观陈述，不要编造看不清的数据。"
            f"{caption_hint}"
        )
        return self._call_vision(image_bytes, prompt)


# ---------------------------------------------------------------------------
# Pure Layout, Table, Heading & Page-Role Helpers
# ---------------------------------------------------------------------------


@dataclass
class _RawBlock:
    """Internal mutable block before cross-page table stitching & heading stacking."""

    kind: ElementKind
    bbox: tuple[float, float, float, float]
    text: str = ""
    heading_level: int | None = None
    table_rows: list[list[str]] | None = None


def _compute_file_hash(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _fix_hyphenation(text: str) -> str:
    """Rejoin academic paper line-break hyphens (e.g. 'opti-\\nmization' -> 'optimization')."""
    return _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)


def _normalize_cell(val: Any) -> str:
    if val is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(val)).strip()
    return cleaned.replace("|", "\\|")


_PREFIX_SYMBOL_CELL_RE = re.compile(r"^[\$€£¥(]+$")
_SUFFIX_SYMBOL_CELL_RE = re.compile(r"^[%\u2030)]+$")


def _compact_symbol_columns(rows: list[list[str]]) -> list[list[str]]:
    """Merge standalone currency/percent/paren symbol columns into adjacent value cells.

    Financial PDFs (especially SEC 10-K tables) frequently split '$' and '%' into dedicated
    narrow columns separated by blank spacer columns (e.g. `| 21.6 |  | % |` or `| $ | 52,862 |`).
    Merging symbol-only columns preserves alignment while cutting table token noise by 25-40%.
    """
    if not rows or len(rows[0]) < 2:
        return rows

    grid = [list(r) for r in rows]
    ncols = len(grid[0])

    # 1. Merge prefix symbol columns (e.g. '$', '€', '£', '¥', '(') into the next value cell
    for j in range(ncols - 1):
        non_empty = [r[j] for r in grid if r[j]]
        if not non_empty or not all(_PREFIX_SYMBOL_CELL_RE.match(c) for c in non_empty):
            continue
        for r in grid:
            sym = r[j]
            if not sym:
                continue
            for k in range(j + 1, min(ncols, j + 3)):
                if r[k]:
                    if not r[k].startswith(sym):
                        r[k] = f"{sym}{r[k]}"
                    r[j] = ""
                    break

    # 2. Merge suffix symbol columns (e.g. '%', ')') into the nearest preceding value cell
    for j in range(1, ncols):
        non_empty = [r[j] for r in grid if r[j]]
        if not non_empty or not all(_SUFFIX_SYMBOL_CELL_RE.match(c) for c in non_empty):
            continue
        for r in grid:
            sym = r[j]
            if not sym:
                continue
            for k in range(j - 1, max(-1, j - 3), -1):
                if r[k]:
                    if not r[k].endswith(sym):
                        r[k] = f"{r[k]}{sym}"
                    r[j] = ""
                    break

    # 3. Drop any columns emptied by merging
    keep_cols = [col for col in range(ncols) if any(r[col] for r in grid)]
    if not keep_cols:
        return []
    return [[r[col] for col in keep_cols] for r in grid]


def _clean_table_rows(raw_rows: list[list[Any]]) -> list[list[str]]:
    """Normalize raw PyMuPDF table matrix, removing empty rows/columns and compacting unit cells."""
    if not raw_rows:
        return []
    norm_rows = [[_normalize_cell(cell) for cell in row] for row in raw_rows]
    # Remove fully empty rows
    norm_rows = [row for row in norm_rows if any(cell for cell in row)]
    if not norm_rows:
        return []

    max_cols = max(len(r) for r in norm_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in norm_rows]

    # Remove fully empty columns
    keep_cols = [col for col in range(max_cols) if any(row[col] for row in padded)]
    if not keep_cols:
        return []
    pruned = [[row[col] for col in keep_cols] for row in padded]
    pruned = _compact_symbol_columns(pruned)

    # Filter trivial 1x1 fake border boxes
    if len(pruned) < 2 or len(pruned[0]) < 2:
        return []
    return pruned


def _format_markdown_table(rows: list[list[str]]) -> tuple[str, tuple[str, ...]]:
    """Render cleaned 2D table rows into standard Markdown table + header tuple."""
    if not rows:
        return "", ()
    headers = tuple(rows[0])
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows[1:]]
    md = "\n".join([header_line, sep_line, *body_lines])
    return md, headers


def _row_looks_like_data(row: list[str], prev_headers: tuple[str, ...]) -> bool:
    """Heuristic checking whether the first row of a continued table is data rather than a repeated header."""
    if tuple(row) == prev_headers:
        return False
    # If >= 40% of non-empty cells contain digits/percentages/currency, strongly indicates data
    non_empty = [c for c in row if c]
    if not non_empty:
        return False
    numeric_cells = sum(1 for c in non_empty if re.search(r"\d", c))
    if numeric_cells / len(non_empty) >= 0.4:
        return True
    # Otherwise if it shares < 50% token overlap with previous headers, likely continuation data
    prev_set = {h.lower() for h in prev_headers if h}
    curr_set = {c.lower() for c in non_empty}
    return not (prev_set and len(prev_set & curr_set) / len(prev_set) >= 0.6)


def _bbox_overlap_ratio(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    """Fraction of `inner` area overlapping `outer`."""
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    inner_area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-6)
    return inter_area / inner_area


def _is_page_number_line(text: str) -> bool:
    return bool(_PAGE_NUM_RE.match(text.strip()))


def _is_horizontal_line(line: dict[str, Any]) -> bool:
    """Reject 90-degree rotated text (e.g. arXiv left-margin stamps or vertical plot axis labels)."""
    direction = line.get("dir")
    if isinstance(direction, (list, tuple)) and len(direction) == 2:
        return abs(float(direction[0])) >= 0.7
    return True


def _join_line_spans(
    spans: list[dict[str, Any]],
    default_size: float,
) -> tuple[str, float, int, int]:
    """Reconstruct one PDF line preserving spaces and inferring missing inter-word gaps from span bboxes."""
    if not spans:
        return "", default_size, 0, 0

    ordered_spans = sorted(
        spans,
        key=lambda s: float((s.get("bbox") or (0.0, 0.0, 0.0, 0.0))[0]),
    )
    parts: list[str] = []
    max_size = 0.0
    bold_chars = 0
    total_chars = 0
    prev_x1: float | None = None
    prev_size = default_size
    prev_last_char = ""
    pending_space = False

    for span in ordered_spans:
        raw_txt = str(span.get("text", ""))
        if not raw_txt:
            continue
        if not raw_txt.strip():
            pending_space = True
            continue

        size = float(span.get("size", default_size))
        flags = int(span.get("flags", 0))
        font_name = str(span.get("font", "")).lower()
        is_span_bold = bool(flags & 16) or "bold" in font_name or "black" in font_name

        stripped = raw_txt.strip()
        n = len(stripped)
        max_size = max(max_size, size)
        total_chars += n
        if is_span_bold:
            bold_chars += n

        sbbox = span.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        curr_x0 = float(sbbox[0])
        curr_x1 = float(sbbox[2])
        curr_first_char = stripped[0]

        if parts:
            has_explicit_space = pending_space or raw_txt[0].isspace()
            gap = (curr_x0 - prev_x1) if prev_x1 is not None else 0.0
            ref_size = min(size, prev_size) if prev_size > 0 else size
            both_cjk = bool(_CJK_CHAR_RE.match(prev_last_char) and _CJK_CHAR_RE.match(curr_first_char))
            closing_punct = curr_first_char in ".,;:!?)]}%"
            gap_implies_space = (
                gap > max(0.8, ref_size * 0.14)
                and not both_cjk
                and (not closing_punct or gap > ref_size * 0.35)
            )
            if (has_explicit_space or gap_implies_space) and not parts[-1].endswith(" "):
                parts.append(" ")

        parts.append(stripped)
        pending_space = raw_txt[-1].isspace()
        prev_x1 = curr_x1
        prev_size = size
        prev_last_char = stripped[-1]

    joined = re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
    return joined, (max_size or default_size), bold_chars, total_chars


def _unwrap_paragraph_lines(lines: list[str]) -> str:
    """Fix academic line-break hyphenation and smoothly join soft-wrapped lines inside one paragraph."""
    if not lines:
        return ""
    fixed = _fix_hyphenation("\n".join(lines)).strip()
    repaired_lines = [ln.strip() for ln in fixed.splitlines() if ln.strip()]
    if len(repaired_lines) <= 1:
        return repaired_lines[0] if repaired_lines else ""

    out = repaired_lines[0]
    for nxt in repaired_lines[1:]:
        if _CJK_CHAR_RE.match(out[-1]) and _CJK_CHAR_RE.match(nxt[0]):
            out += nxt
        else:
            out += " " + nxt
    return re.sub(r"[ \t]{2,}", " ", out).strip()


_SEC_PART_RE = re.compile(r"^PART\s+[IVX]+\b", re.IGNORECASE)
_SEC_ITEM_RE = re.compile(r"^ITEM\s+\d+[A-Z]?\s*[.:—–-]", re.IGNORECASE)
_NOTE_HEADING_RE = re.compile(r"^NOTE\s+\d+\b(?:\s*[.:—–-]|\s+[A-Z])", re.IGNORECASE)
_FINANCIAL_STMT_HEADING_RE = re.compile(
    r"^(?:CONSOLIDATED\s+STATEMENTS?\s+OF\s+"
    r"(?:INCOME|OPERATIONS|EARNINGS|CASH\s+FLOWS|COMPREHENSIVE\s+INCOME|"
    r"EQUITY|SHAREHOLDERS.?\s+EQUITY|STOCKHOLDERS.?\s+EQUITY)|"
    r"CONSOLIDATED\s+BALANCE\s+SHEETS?|"
    r"(?:[一二三四五六七八九十\d]+[、.．]\s*)?(?:合并|母公司)(?:资产负债表|利润表|现金流量表|所有者权益变动表))\b",
    re.IGNORECASE,
)
_CN_DATE_OR_AMOUNT_RE = re.compile(
    r"^(?:\d{1,2}\s*月\s*\d{1,2}\s*日|\d{4}\s*年\s*\d{1,2}\s*月|\d{1,3}(?:,\d{3})+)"
)
_EXPLICIT_STRUCT_HEADING_RE = re.compile(
    r"^(?:ARTICLE|CHAPTER|SECTION|APPENDIX)\s+[A-Z0-9]+(?:\.[0-9]+)?\b",
    re.IGNORECASE,
)
_NON_HEADING_TABLE_LABEL_RE = re.compile(
    r"^(?:years?\s+ended|fiscal\s+years?\s+ended|as\s+of\s+|three\s+months\s+ended|"
    r"december\s+\d+|january\s+\d+|total\b|subtotal\b|assets\b|liabilities\b|"
    r"revenues?\b|expenses?\b|operating\s+activities\b|investing\s+activities\b|"
    r"financing\s+activities\b|in\s+millions|in\s+thousands|in\s+billions)",
    re.IGNORECASE,
)


def _detect_heading_level(
    text: str,
    font_size: float,
    is_bold: bool,
    body_font_size: float,
) -> int | None:
    """Classify whether a short block is a heading (H1/H2/H3) using typography + section patterns."""
    single_line = re.sub(r"\s+", " ", text).strip()
    if not single_line or len(single_line) > 120:
        return None
    if _ARXIV_WATERMARK_RE.match(single_line) or _CN_DATE_OR_AMOUNT_RE.match(single_line):
        return None
    # Reject wrapped prose lines containing internal sentence breaks or multiple commas
    if any(ch in single_line[:-1] for ch in ("。", "！", "？", "；")) or (
        single_line.count("，") + single_line.count(",") >= 2
    ):
        return None
    # Reject numeric-only or symbol-heavy rows (e.g. bold metric values inside three-line tables or '…')
    if not _HAS_WORD_RE.search(single_line):
        return None
    non_space = re.sub(r"\s+", "", single_line)
    alpha_cjk_chars = len(re.findall(r"[A-Za-z\u4e00-\u9fff]", non_space))
    if non_space and alpha_cjk_chars / len(non_space) < 0.45:
        return None

    ratio = font_size / max(body_font_size, 1.0)
    is_sec_part = bool(_SEC_PART_RE.match(single_line))
    is_sec_item = bool(_SEC_ITEM_RE.match(single_line))
    is_note_heading = bool(_NOTE_HEADING_RE.match(single_line))
    is_fin_stmt = bool(_FINANCIAL_STMT_HEADING_RE.match(single_line))
    is_explicit_struct = bool(_EXPLICIT_STRUCT_HEADING_RE.match(single_line))

    # Allow trailing period on canonical SEC/Note/CN headings like "Item 3. Legal Proceedings."
    allow_trailing_dot = bool(
        _CN_H1_RE.match(single_line)
        or (
            (is_sec_item or is_note_heading or is_sec_part)
            and (is_bold or ratio >= 1.0)
            and len(single_line) <= 95
            and single_line.count(". ") <= 1
        )
    )
    # Normal prose sentences ending with full stop / semicolon / comma are not headings
    if single_line[-1] in {"。", ".", "；", ";", "，", ",", "！", "!"} and not allow_trailing_dot:
        return None
    if _is_page_number_line(single_line) or _CAPTION_RE.match(single_line):
        return None

    # Layer 2: Cross-domain explicit numbered/canonical headings (even when same font size as body!)
    if is_sec_part and (is_bold or ratio >= 1.0) and len(single_line) <= 60:
        return 1
    if is_sec_item and (is_bold or ratio >= 1.0) and len(single_line) <= 100:
        return 1
    if is_fin_stmt and (is_bold or ratio >= 1.0) and len(single_line) <= 105:
        return 2
    if is_note_heading and (is_bold or ratio >= 1.02) and len(single_line) <= 110:
        return 2
    if is_explicit_struct and (is_bold or ratio >= 1.05) and len(single_line) <= 95:
        return 1 if ratio >= 1.15 else 2

    # Strong structural regex signals (IEEE Roman numerals, numbered sections, Chinese chapters, standard sections)
    if _ROMAN_H1_RE.match(single_line):
        return 1
    if (_CN_H1_RE.match(single_line) and len(single_line) <= 45) or (
        _KNOWN_H1_RE.match(single_line) and len(single_line) <= 45
    ):
        return 1 if ratio >= 1.15 or is_bold or len(single_line) <= 35 else 2
    if _NUM_H3_RE.match(single_line) and (is_bold or ratio >= 1.02) and len(single_line) <= 65:
        return 3
    if _NUM_H2_RE.match(single_line) and (is_bold or ratio >= 1.02) and len(single_line) <= 65:
        return 2
    if _LETTER_H2_RE.match(single_line) and (is_bold or ratio >= 0.98):
        return 2
    if _CN_H2_RE.match(single_line) and (is_bold or ratio >= 1.05) and len(single_line) <= 48:
        return 2
    if _NUM_H1_RE.match(single_line) and (is_bold or ratio >= 1.08) and len(single_line) <= 65:
        return 1

    # Layer 3: Pure typographic hierarchy (font size jump or standalone bold ALL-CAPS section header)
    if ratio >= 1.38:
        return 1
    if ratio >= 1.18:
        return 2
    if is_bold and ratio >= 1.08 and len(single_line) <= 65:
        return 3
    if (
        is_bold
        and ratio >= 0.96
        and 6 <= len(single_line) <= 65
        and not single_line.endswith((":", "："))
        and not single_line.startswith(("(", "（", "$", "€", "£", "¥"))
        and "$" not in single_line
        and "%" not in single_line
        and not _NON_HEADING_TABLE_LABEL_RE.match(single_line)
        and single_line.isupper()
        and len(single_line.split()) >= 2
    ):
        return 3
    return None


def _find_vertical_gutter(blocks: list[_RawBlock], page_width: float) -> float | None:
    """Detect a vertical column gutter inside [30%, 70%] of page width (tolerant of tight IEEE gutters)."""
    if len(blocks) < 2 or page_width <= 0:
        return None

    min_x = page_width * 0.30
    max_x = page_width * 0.70
    edge_tol = 3.0  # Allow minor 3pt overhang from justified punctuation/superscripts

    best_zero_x: float | None = None
    best_zero_clearance = -1e9
    best_soft_x: float | None = None
    best_soft_score = -1e9

    x = min_x
    step = 2.0
    while x <= max_x:
        n_left = 0
        n_right = 0
        n_cross = 0
        nearest_left_dist = 1e9
        nearest_right_dist = 1e9

        for b in blocks:
            x0, _, x1, _ = b.bbox
            if x1 <= x + edge_tol:
                n_left += 1
                nearest_left_dist = min(nearest_left_dist, x - x1)
            elif x0 >= x - edge_tol:
                n_right += 1
                nearest_right_dist = min(nearest_right_dist, x0 - x)
            else:
                n_cross += 1

        if n_left >= 1 and n_right >= 1:
            clearance = min(nearest_left_dist, nearest_right_dist)
            if n_cross == 0:
                if clearance > best_zero_clearance:
                    best_zero_clearance = clearance
                    best_zero_x = x
            elif n_left >= 2 and n_right >= 2 and n_cross <= 1 and (n_cross / len(blocks)) <= 0.15:
                # Tolerate 1 stray overhanging block so a single outlier never collapses 2-column order
                score = clearance - n_cross * 20.0
                if score > best_soft_score:
                    best_soft_score = score
                    best_soft_x = x
        x += step

    return best_zero_x if best_zero_x is not None else best_soft_x


def _is_center_straddling(blk: _RawBlock, page_width: float) -> bool:
    """Return True if a block spans across the vertical center zone (titles, centered authors, wide tables)."""
    x0, _, x1, _ = blk.bbox
    width = x1 - x0
    return width >= page_width * 0.56 or (x0 < page_width * 0.44 and x1 > page_width * 0.56)


def _sort_blocks_xy_cut(blocks: list[_RawBlock], page_width: float, depth: int = 0) -> list[_RawBlock]:
    """Recursively sort page blocks in natural reading order (handles single, dual, and mixed columns).

    Strategy:
    1. Partition along Y-axis around center-straddling blocks (full-width titles, narrow centered
       author lines, or spanning tables/figures) so they cleanly separate top/middle/bottom bands.
    2. Within each non-straddling band, search for a vertical column gutter (X-Cut) first, so
       two-column regions are NEVER accidentally chopped horizontally by aligned paragraph gaps.
    3. Otherwise sort top-to-bottom, left-to-right.
    """
    if len(blocks) <= 1 or depth > 8:
        return sorted(blocks, key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))

    # 1. Partition along Y around center-straddling elements (titles, centered authors, wide tables/figures)
    straddling = sorted(
        [b for b in blocks if _is_center_straddling(b, page_width)],
        key=lambda b: (b.bbox[1], b.bbox[0]),
    )
    non_straddling = [b for b in blocks if not _is_center_straddling(b, page_width)]

    if straddling and non_straddling:
        ordered: list[_RawBlock] = []
        remaining = list(non_straddling)
        for sb in straddling:
            sb_mid_y = (sb.bbox[1] + sb.bbox[3]) / 2.0
            above = [b for b in remaining if (b.bbox[1] + b.bbox[3]) / 2.0 < sb_mid_y]
            remaining = [b for b in remaining if (b.bbox[1] + b.bbox[3]) / 2.0 >= sb_mid_y]
            if above:
                ordered.extend(_sort_blocks_xy_cut(above, page_width, depth + 1))
            ordered.append(sb)
        if remaining:
            ordered.extend(_sort_blocks_xy_cut(remaining, page_width, depth + 1))
        return ordered

    # 2. Inside a uniform horizontal band, look for a vertical column split (X-Cut)
    split_x = _find_vertical_gutter(blocks, page_width)
    if split_x is not None:
        left = [b for b in blocks if (b.bbox[0] + b.bbox[2]) / 2.0 < split_x]
        right = [b for b in blocks if (b.bbox[0] + b.bbox[2]) / 2.0 >= split_x]
        if left and right:
            return _sort_blocks_xy_cut(left, page_width, depth + 1) + _sort_blocks_xy_cut(
                right, page_width, depth + 1
            )

    # 3. Single column: sort top-to-bottom, then left-to-right
    return sorted(blocks, key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))


def _is_footnote_block(
    text: str,
    bbox: tuple[float, float, float, float],
    page_height: float,
    max_font_size: float,
    body_font_size: float,
) -> bool:
    """Detect bottom-of-column/page footnotes (e.g. '∗Corresponding author...', small-font notes)."""
    stripped = text.strip()
    if not stripped or len(stripped) > 450:
        return False
    in_bottom_zone = bbox[1] >= page_height * 0.72
    if not in_bottom_zone:
        return False

    ratio = max_font_size / max(body_font_size, 1.0)
    has_start_marker = bool(_FOOTNOTE_START_RE.match(stripped))
    has_hint = bool(_FOOTNOTE_HINT_RE.search(stripped))

    if has_start_marker and has_hint and ratio <= 0.98:
        return True
    return ratio <= 0.90 and (has_start_marker or has_hint)


def _is_continuation_pair(prev_text: str, next_text: str) -> bool:
    """Return True when `next_text` continues an unfinished sentence from `prev_text`."""
    prev = prev_text.rstrip()
    nxt = next_text.lstrip()
    if not prev or not nxt:
        return False
    if _LIST_START_RE.match(nxt) or _CAPTION_RE.match(nxt):
        return False
    if _EQ_NUM_END_RE.search(prev):
        return False

    # Case 1: Hyphenated English word broken across column/page boundary (e.g. 'Re-' + 'cent')
    if _HYPHEN_END_RE.search(prev) and re.match(r"^[a-z]{2,}", nxt):
        return True

    # Reject if previous paragraph already finished a sentence/clause cleanly
    if prev[-1] in {".", "?", "!", "。", "？", "！", ":", "：", ";", "；"}:
        return False

    # Case 2: Unfinished English sentence continuing in lowercase (e.g. '...[15], they' + 'do not...')
    if _LOWER_CONT_RE.match(nxt):
        return True

    # Case 3: Unfinished Chinese sentence continuing directly in Chinese
    return bool(
        len(prev) >= 20
        and len(nxt) >= 10
        and (_CJK_CHAR_RE.match(prev[-1]) or prev[-1] in {"，", "、", ","})
        and _CJK_CHAR_RE.match(nxt[0])
    )


def _stitch_texts(prev_text: str, next_text: str) -> str:
    """Join two broken prose fragments cleanly (repairing cross-column hyphenation if present)."""
    prev = prev_text.rstrip()
    nxt = next_text.lstrip()
    if _HYPHEN_END_RE.search(prev) and re.match(r"^[a-z]{2,}", nxt):
        return prev[:-1] + nxt
    if _CJK_CHAR_RE.match(prev[-1]) and _CJK_CHAR_RE.match(nxt[0]):
        return prev + nxt
    return f"{prev} {nxt}"


def _stitch_prose_and_floats_in_page(blocks: list[_RawBlock]) -> list[_RawBlock]:
    """Relocate footnotes to page end and stitch prose interrupted by column breaks or floating figures/tables."""
    if len(blocks) <= 1:
        return blocks

    footnotes = [b for b in blocks if b.kind == "footnote"]
    main = [b for b in blocks if b.kind != "footnote"]

    i = 0
    while i < len(main):
        if main[i].kind != "text":
            i += 1
            continue

        # Look past any contiguous floating figures/tables (never across a heading)
        j = i + 1
        while j < len(main) and main[j].kind in {"figure", "table"}:
            j += 1

        if j < len(main) and main[j].kind == "text" and _is_continuation_pair(main[i].text, main[j].text):
            main[i] = _RawBlock(
                kind="text",
                bbox=main[i].bbox,
                text=_stitch_texts(main[i].text, main[j].text),
            )
            del main[j]
            # Keep `i` unchanged in case the stitched paragraph was interrupted by a second float
            continue

        i += 1

    return main + footnotes


def _is_toc_page(
    raw_text: str,
    *,
    hf_blacklist: set[str] | frozenset[str] | None = None,
    page_num: int | None = None,
    total_pages: int | None = None,
) -> bool:
    """Detect Table-of-Contents pages while guarding against running headers and prose body pages."""
    # Real TOC pages appear near the front of long documents (e.g. first 15% or first 15 pages).
    if (
        page_num is not None
        and total_pages is not None
        and total_pages >= 20
        and page_num > max(15, int(total_pages * 0.15))
    ):
        return False

    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not raw_lines:
        return False

    # Strip repeated running headers/footers (e.g. SEC 10-K's top-of-page "Table of Contents" nav link)
    if hf_blacklist:
        lines = [
            ln for ln in raw_lines if re.sub(r"\s+", " ", ln).strip() not in hf_blacklist
        ]
    else:
        lines = raw_lines

    if not lines:
        return False

    # Financial-statement / numeric-table guard: pages containing consolidated financial
    # statements or dense currency/comma-formatted numbers are NEVER Table-of-Contents pages.
    joined_page = "\n".join(lines)
    if _FINANCIAL_TABLE_GUARD_RE.search(joined_page):
        fin_hits = len(_FINANCIAL_TABLE_GUARD_RE.findall(joined_page))
        if fin_hits >= 3:
            return False

    first_lines = lines[:4]
    has_toc_title = any(_TOC_TITLE_RE.match(ln) for ln in first_lines)
    toc_like_count = sum(1 for ln in lines if _TOC_LINE_RE.match(ln))

    # Anti-prose guard: pages dominated by continuous prose sentences are body pages, not TOCs.
    prose_lines = [
        ln
        for ln in lines
        if len(ln) >= 75
        and any(p in ln for p in (". ", "。", "; ", "；"))
        and not _TOC_LINE_RE.match(ln)
    ]
    total_chars = sum(len(ln) for ln in lines)
    prose_chars = sum(len(ln) for ln in prose_lines)
    if len(prose_lines) >= 2 and prose_chars / max(total_chars, 1) >= 0.35:
        return False

    if has_toc_title and toc_like_count >= 2:
        return True
    # Support tabular TOCs where titles and page numbers are extracted on separate lines (no dot leaders)
    standalone_page_nums = sum(1 for ln in lines if _STANDALONE_PAGE_NUM_RE.match(ln))
    if has_toc_title and len(lines) >= 5 and standalone_page_nums >= 3 and not prose_lines:
        return True
    return toc_like_count >= 4 and toc_like_count / len(lines) >= 0.35


def _is_cover_page(
    page_num: int,
    total_pages: int,
    elements: list[ParsedElement],
    raw_text: str,
) -> bool:
    """Detect title/cover pages on multi-page documents (only evaluated for pages 1-2)."""
    if page_num > 2 or total_pages < 3:
        return False
    if any(el.kind == "table" for el in elements):
        return False

    stripped = raw_text.strip()
    if not stripped:
        return True
    if len(stripped) > 260:
        return False

    # If there is substantial sentence prose, do not mark as cover (e.g. page 1 of a paper with Abstract)
    lower = stripped.lower()
    if "abstract" in lower or "摘要" in stripped:
        return False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    has_long_prose = any(len(ln) > 75 and any(p in ln for p in ("。", ". ")) for ln in lines)
    return not has_long_prose


def _classify_page_role(
    page_num: int,
    total_pages: int,
    elements: list[ParsedElement],
    raw_text: str,
    active_section_path: tuple[str, ...],
    in_references: bool,
    in_appendix: bool,
    hf_blacklist: set[str] | frozenset[str] | None = None,
) -> tuple[PageRole, bool, bool]:
    """Determine page role plus sticky `(in_references, in_appendix)` state across pages."""
    if _is_toc_page(
        raw_text,
        hf_blacklist=hf_blacklist,
        page_num=page_num,
        total_pages=total_pages,
    ):
        return "toc", in_references, in_appendix
    if _is_cover_page(page_num, total_pages, elements, raw_text):
        return "cover", in_references, in_appendix

    headings = [el.content.lstrip("#").strip() for el in elements if el.kind == "heading"]
    section_joined = " ".join((*active_section_path, *headings))

    # Check transitions into Appendix
    if any(_APPENDIX_RE.match(h) for h in headings) or (
        active_section_path and _APPENDIX_RE.match(active_section_path[0])
    ):
        return "appendix", False, True

    # Check transitions into References (guarding mixed body+trailing-references pages)
    ref_heading_idx: int | None = None
    for el_idx, el in enumerate(elements):
        if el.kind == "heading" and _REFERENCES_RE.match(el.content.lstrip("#").strip()):
            ref_heading_idx = el_idx
            break

    if ref_heading_idx is not None and (
        total_pages <= 2 or page_num >= max(2, int(total_pages * 0.45))
    ):
        has_prior_body_section = any(
            (el.kind == "heading" and not _REFERENCES_RE.match(el.content.lstrip("#").strip()))
            or el.kind == "table"
            for el in elements[:ref_heading_idx]
        )
        has_following_body_heading = any(
            el.kind == "heading" and not _REFERENCES_RE.match(el.content.lstrip("#").strip())
            for el in elements[ref_heading_idx + 1 :]
        )
        if not has_prior_body_section:
            return "references", not has_following_body_heading, False
        # Mixed page (substantive body section/table before trailing References): keep as body!
        return "body", not has_following_body_heading, False

    if in_appendix:
        return "appendix", False, True
    if in_references:
        # Break out of sticky references state if a new substantive body chapter or table starts
        # (e.g., per-chapter "References" in technical standards/manuals like OWASP ASVS).
        has_new_body_heading = any(
            el.kind == "heading" and not _REFERENCES_RE.match(el.content.lstrip("#").strip())
            for el in elements
        )
        has_table = any(el.kind == "table" for el in elements)
        if not has_new_body_heading and not has_table:
            return "references", True, False
        in_references = False

    # Check front-matter (chairman letter, executives intro, disclaimer, definitions, preface)
    early_limit = max(5, int(total_pages * 0.25))
    first_lines = " ".join(ln.strip() for ln in raw_text.splitlines()[:5] if ln.strip())
    if page_num <= early_limit and (
        _FRONT_MATTER_RE.search(section_joined) or _FRONT_MATTER_RE.search(first_lines)
    ):
        return "front_matter", False, False

    return "body", False, False


def _render_page_markdown(elements: list[ParsedElement]) -> str:
    """Combine ordered elements on one page into clean Markdown."""
    blocks: list[str] = []
    for el in elements:
        text = el.content.strip()
        if not text:
            continue
        blocks.append(text)
    return "\n\n".join(blocks).strip()


# ---------------------------------------------------------------------------
# Main Hybrid Document Parser
# ---------------------------------------------------------------------------


class DocumentParser:
    """Hybrid document parser combining fast layout/table extraction with optional VLM fallback."""

    CACHE_SCHEMA_VERSION = "v5"

    def __init__(
        self,
        vision_provider: VisionParserProvider | None = None,
        enable_advanced_pdf: bool = True,
        enable_vision: bool = False,
        vision_max_calls_per_doc: int = 15,
        skip_page_roles: tuple[PageRole, ...] | list[str] = DEFAULT_SKIP_PAGE_ROLES,
        cache_dir: str | Path | None = "data/parsed_cache",
        min_text_chars_for_fast_path: int = 50,
        min_figure_px: int = 160,
        render_dpi: int = 150,
    ) -> None:
        self.vision_provider = vision_provider
        self.enable_advanced_pdf = enable_advanced_pdf
        self.enable_vision = enable_vision and vision_provider is not None
        self.vision_max_calls_per_doc = max(0, vision_max_calls_per_doc)
        self.skip_page_roles: frozenset[str] = frozenset(skip_page_roles)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.min_text_chars_for_fast_path = min_text_chars_for_fast_path
        self.min_figure_px = min_figure_px
        self.render_dpi = render_dpi

    def _cache_path(self, file_hash: str) -> Path | None:
        if self.cache_dir is None or not file_hash:
            return None
        cfg_sig = hashlib.sha256(
            json.dumps(
                {
                    "v": self.CACHE_SCHEMA_VERSION,
                    "adv": self.enable_advanced_pdf,
                    "vis": self.enable_vision,
                    "max_vis": self.vision_max_calls_per_doc,
                    "skip": sorted(self.skip_page_roles),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:8]
        return self.cache_dir / f"{file_hash}_{cfg_sig}.json"

    def _load_cache(self, file_hash: str) -> ParsedDocument | None:
        cpath = self._cache_path(file_hash)
        if cpath is None or not cpath.is_file():
            return None
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            return ParsedDocument.from_dict(data)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring corrupted parse cache %s: %s", cpath, exc)
            return None

    def _save_cache(self, parsed: ParsedDocument) -> None:
        cpath = self._cache_path(parsed.file_hash)
        if cpath is None:
            return
        try:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(
                json.dumps(parsed.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to save parse cache %s: %s", cpath, exc)

    def parse_file(self, file_meta: FileMeta) -> ParsedDocument:
        """Parse a PDF, Markdown, or Text file into a structured `ParsedDocument`."""
        path = Path(file_meta.file_path)
        if not path.is_file():
            logger.warning("DocumentParser skipped missing file: %s", file_meta.file_path)
            return ParsedDocument(
                file_id=file_meta.file_id,
                filename=file_meta.filename,
                file_hash="",
                pages=[],
            )

        file_hash = _compute_file_hash(path)
        cached = self._load_cache(file_hash)
        if cached is not None:
            # Refresh file_id/filename in case the same content was registered under another ID
            return ParsedDocument(
                file_id=file_meta.file_id,
                filename=file_meta.filename,
                file_hash=file_hash,
                pages=cached.pages,
                toc_outline=cached.toc_outline,
                skipped_pages=cached.skipped_pages,
            )

        if file_meta.file_type == "pdf":
            parsed = self._parse_pdf(path, file_meta, file_hash)
        else:
            parsed = self._parse_markdown_or_text(path, file_meta, file_hash)

        self._save_cache(parsed)
        return parsed

    # ------------------------------------------------------------------
    # Markdown / Plain-Text Parsing (with Heading & Table Structure)
    # ------------------------------------------------------------------

    def _parse_markdown_or_text(
        self,
        path: Path,
        file_meta: FileMeta,
        file_hash: str,
    ) -> ParsedDocument:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return ParsedDocument(
                file_id=file_meta.file_id,
                filename=file_meta.filename,
                file_hash=file_hash,
                pages=[],
            )

        elements: list[ParsedElement] = []
        heading_stack: list[tuple[int, str]] = []
        toc_outline: list[tuple[int, str, int]] = []

        lines = raw.splitlines()
        i = 0
        para_buf: list[str] = []

        def flush_para() -> None:
            if not para_buf:
                return
            text = "\n".join(para_buf).strip()
            para_buf.clear()
            if text:
                elements.append(
                    ParsedElement(
                        kind="text",
                        content=text,
                        page=1,
                        section_path=tuple(t for _, t in heading_stack),
                        page_role="body",
                    )
                )

        while i < len(lines):
            line = lines[i]
            h_match = _MD_HEADING_RE.match(line)
            if h_match:
                flush_para()
                level = min(len(h_match.group(1)), 3)
                title = h_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                toc_outline.append((level, title, 1))
                elements.append(
                    ParsedElement(
                        kind="heading",
                        content=f"{'#' * level} {title}",
                        page=1,
                        section_path=tuple(t for _, t in heading_stack),
                        page_role="body",
                        heading_level=level,
                    )
                )
                i += 1
                continue

            # Detect Markdown table block
            if (
                "|" in line
                and i + 1 < len(lines)
                and _MD_TABLE_SEP_RE.match(lines[i + 1])
            ):
                flush_para()
                tbl_lines = [line.strip(), lines[i + 1].strip()]
                i += 2
                while i < len(lines) and "|" in lines[i] and lines[i].strip():
                    tbl_lines.append(lines[i].strip())
                    i += 1
                raw_headers = tuple(
                    c.strip() for c in tbl_lines[0].strip("|").split("|") if c.strip()
                )
                elements.append(
                    ParsedElement(
                        kind="table",
                        content="\n".join(tbl_lines),
                        page=1,
                        section_path=tuple(t for _, t in heading_stack),
                        page_role="body",
                        table_headers=raw_headers,
                    )
                )
                continue

            if not line.strip():
                flush_para()
                i += 1
                continue

            para_buf.append(line)
            i += 1

        flush_para()

        page = ParsedPage(
            page_num=1,
            elements=elements,
            markdown=_render_page_markdown(elements) or raw,
            page_role="body",
            skip_indexing=False,
            used_vision=False,
        )
        return ParsedDocument(
            file_id=file_meta.file_id,
            filename=file_meta.filename,
            file_hash=file_hash,
            pages=[page],
            toc_outline=toc_outline,
            skipped_pages=[],
        )

    # ------------------------------------------------------------------
    # PDF Parsing (Fast Layout Path + Cross-Page Stitching + VLM Path)
    # ------------------------------------------------------------------

    def _collect_pdf_stats(self, doc: Any) -> tuple[float, set[str], set[int]]:
        """Pass 1: Estimate modal body font size, header/footer text blacklist, and repeated image xrefs."""
        font_weights: Counter[float] = Counter()
        edge_line_pages: dict[str, set[int]] = {}
        image_xref_pages: dict[int, set[int]] = {}
        total_pages = len(doc)

        for page_idx, page in enumerate(doc, start=1):
            page_height = float(page.rect.height) or 1.0
            top_cut = page_height * 0.105
            bottom_cut = page_height * 0.90

            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox", (0, 0, 0, 0))
                block_lines: list[str] = []
                for line in block.get("lines", []):
                    if not _is_horizontal_line(line):
                        continue
                    line_txt, _, _, _ = _join_line_spans(line.get("spans", []), 10.0)
                    for span in line.get("spans", []):
                        txt = str(span.get("text", "")).strip()
                        if not txt:
                            continue
                        size = round(float(span.get("size", 10.0)), 1)
                        font_weights[size] += len(txt)
                    if line_txt:
                        block_lines.append(line_txt)

                if bbox[3] <= top_cut or bbox[1] >= bottom_cut:
                    edge_text = re.sub(r"\s+", " ", " ".join(block_lines)).strip()
                    if 1 <= len(edge_text) <= 80:
                        edge_line_pages.setdefault(edge_text, set()).add(page_idx)

            for img in page.get_images(full=False):
                xref = int(img[0])
                image_xref_pages.setdefault(xref, set()).add(page_idx)

        body_font_size = font_weights.most_common(1)[0][0] if font_weights else 10.5
        # Cap repeat_threshold at 10 pages so running headers on the first 100+ pages of a
        # 500-page exhibit-heavy SEC 10-K (e.g. "Table of Contents") are still cleanly stripped.
        repeat_threshold = max(2, min(10, int(total_pages * 0.30)))
        hf_blacklist = {
            txt for txt, pages in edge_line_pages.items() if len(pages) >= repeat_threshold
        }
        repeated_img_xrefs = {
            xref for xref, pages in image_xref_pages.items() if len(pages) >= repeat_threshold
        }
        return body_font_size, hf_blacklist, repeated_img_xrefs

    def _extract_ruled_tables_fast(
        self,
        page: Any,
        text_dict: dict[str, Any],
        drawings: list[dict[str, Any]],
    ) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
        """Pure-geometry fast ruled-table extractor (~5ms/page vs ~2.5s for PyMuPDF find_tables on CJK PDFs).

        Extracts horizontal & vertical grid segments from `page.get_drawings()`, groups connected
        table bounding boxes, snaps row/column gridlines, and assigns text spans from `text_dict`
        directly into cells.
        """
        total_items = sum(len(d.get("items") or []) for d in drawings)
        if total_items < 4:
            return []

        page_w = float(page.rect.width) or 600.0
        page_h = float(page.rect.height) or 800.0
        h_segs: list[tuple[float, float, float]] = []  # (x0, x1, y)
        v_segs: list[tuple[float, float, float]] = []  # (x, y0, y1)

        for d in drawings:
            items = d.get("items") or []
            for it in items:
                op = it[0]
                if op == "l":
                    p1, p2 = it[1], it[2]
                    x0, y0, x1, y1 = float(p1.x), float(p1.y), float(p2.x), float(p2.y)
                    if abs(y1 - y0) <= 2.0 and abs(x1 - x0) >= 18.0:
                        h_segs.append((min(x0, x1), max(x0, x1), (y0 + y1) / 2.0))
                    elif abs(x1 - x0) <= 2.0 and abs(y1 - y0) >= 8.0:
                        v_segs.append(((x0 + x1) / 2.0, min(y0, y1), max(y0, y1)))
                elif op == "re":
                    r = it[1]
                    x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                    rw, rh = x1 - x0, y1 - y0
                    # Skip full-page decorative frames or tiny dots
                    if rw >= page_w * 0.95 and rh >= page_h * 0.85:
                        continue
                    if rh <= 2.5 and rw >= 18.0:
                        h_segs.append((x0, x1, (y0 + y1) / 2.0))
                    elif rw <= 2.5 and rh >= 8.0:
                        v_segs.append(((x0 + x1) / 2.0, y0, y1))
                    elif rw >= 18.0 and rh >= 8.0:
                        # Cell or table box rectangle -> contribute all 4 border edges
                        h_segs.append((x0, x1, y0))
                        h_segs.append((x0, x1, y1))
                        v_segs.append((x0, y0, y1))
                        v_segs.append((x1, y0, y1))

        # Need at least 3 horizontal lines and 3 vertical lines for a closed ruled table
        if len(h_segs) < 3 or len(v_segs) < 3:
            return []

        # Group overlapping/adjacent grid segments into distinct table Y-intervals
        # (Vertical segments define contiguous vertical extent of each ruled table on the page)
        v_segs.sort(key=lambda s: (s[1], s[2]))
        y_bands: list[list[float]] = []
        for _vx, vy0, vy1 in v_segs:
            if not y_bands or vy0 > y_bands[-1][1] + 4.0:
                y_bands.append([vy0, vy1])
            else:
                y_bands[-1][1] = max(y_bands[-1][1], vy1)

        def _cluster_coords(vals: list[float], tol: float = 3.0) -> list[float]:
            if not vals:
                return []
            s = sorted(vals)
            groups: list[list[float]] = [[s[0]]]
            for v in s[1:]:
                if v - groups[-1][-1] <= tol:
                    groups[-1].append(v)
                else:
                    groups.append([v])
            return [sum(g) / len(g) for g in groups]

        # Pre-collect horizontal text spans once
        spans_xy: list[tuple[float, float, str]] = []
        for blk in text_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                if not _is_horizontal_line(line):
                    continue
                for sp in line.get("spans", []):
                    txt = str(sp.get("text") or "").strip()
                    if not txt:
                        continue
                    sb = sp.get("bbox", (0, 0, 0, 0))
                    cx = (float(sb[0]) + float(sb[2])) / 2.0
                    cy = (float(sb[1]) + float(sb[3])) / 2.0
                    spans_xy.append((cx, cy, txt))

        results: list[tuple[tuple[float, float, float, float], list[list[str]]]] = []
        for band_y0, band_y1 in y_bands:
            if band_y1 - band_y0 < 18.0:
                continue
            band_h = [s for s in h_segs if band_y0 - 3.0 <= s[2] <= band_y1 + 3.0]
            band_v = [s for s in v_segs if s[2] >= band_y0 - 3.0 and s[1] <= band_y1 + 3.0]
            if len(band_h) < 3 or len(band_v) < 3:
                continue

            xs = _cluster_coords([s[0] for s in band_v], tol=3.5)
            ys = _cluster_coords([s[2] for s in band_h], tol=3.0)
            # Filter tiny slivers
            xs = [x for i, x in enumerate(xs) if i == 0 or (x - xs[i - 1]) >= 10.0]
            ys = [y for i, y in enumerate(ys) if i == 0 or (y - ys[i - 1]) >= 7.0]
            n_rows = len(ys) - 1
            n_cols = len(xs) - 1
            if n_rows < 2 or n_cols < 2 or n_cols > 24 or n_rows > 120:
                continue

            tx0, tx1, ty0, ty1 = xs[0], xs[-1], ys[0], ys[-1]
            if (tx1 - tx0) < page_w * 0.25:
                continue

            # Populate cells from pre-collected spans
            grid: list[list[list[tuple[float, float, str]]]] = [
                [[] for _ in range(n_cols)] for _ in range(n_rows)
            ]
            hit_spans = 0
            for cx, cy, txt in spans_xy:
                if not (tx0 - 2.0 <= cx <= tx1 + 2.0 and ty0 - 2.0 <= cy <= ty1 + 2.0):
                    continue
                # Find row & col index
                r_idx = -1
                for ri in range(n_rows):
                    if ys[ri] - 2.0 <= cy <= ys[ri + 1] + 2.0:
                        r_idx = ri
                        break
                c_idx = -1
                for ci in range(n_cols):
                    if xs[ci] - 2.0 <= cx <= xs[ci + 1] + 2.0:
                        c_idx = ci
                        break
                if r_idx >= 0 and c_idx >= 0:
                    grid[r_idx][c_idx].append((cy, cx, txt))
                    hit_spans += 1

            if hit_spans < 4:
                continue

            raw_rows: list[list[str]] = []
            for r_cells in grid:
                row_strs: list[str] = []
                for cell_spans in r_cells:
                    if not cell_spans:
                        row_strs.append("")
                    else:
                        cell_spans.sort(key=lambda t: (round(t[0] / 4.0), t[1]))
                        merged_parts: list[str] = [cell_spans[0][2]]
                        for prev_s, cur_s in itertools.pairwise(cell_spans):
                            prev_txt = prev_s[2]
                            cur_txt = cur_s[2]
                            # Insert space between ASCII words, keep CJK characters tight
                            if (
                                prev_txt
                                and cur_txt
                                and prev_txt[-1].isascii()
                                and cur_txt[0].isascii()
                                and prev_txt[-1].isalnum()
                                and cur_txt[0].isalnum()
                            ):
                                merged_parts.append(" ")
                            merged_parts.append(cur_txt)
                        row_strs.append("".join(merged_parts))
                raw_rows.append(row_strs)

            cleaned = _clean_table_rows(raw_rows)
            if cleaned and len(cleaned) >= 2:
                results.append(((tx0, ty0, tx1, ty1), cleaned))

        return results

    def _extract_tables_from_page(
        self,
        page: Any,
        text_dict: dict[str, Any] | None = None,
    ) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
        """Extract cleaned tables and their bboxes (fast ruled-grid first, PyMuPDF fallback)."""
        try:
            drawings = page.get_drawings() or []
        except Exception:  # noqa: BLE001
            drawings = []

        total_items = sum(len(d.get("items") or []) for d in drawings)

        # 1. Fast pure-geometry ruled-table extractor (~5ms/page; avoids 2.5s/page CJK find_tables lag)
        if text_dict is not None and total_items >= 4:
            fast_tables = self._extract_ruled_tables_fast(page, text_dict, drawings)
            if fast_tables:
                return fast_tables

        # 2. Skip slow PyMuPDF find_tables() on pure-prose pages with almost no vector lines
        if total_items < 3:
            return []

        results: list[tuple[tuple[float, float, float, float], list[list[str]]]] = []
        try:
            finder = page.find_tables()
            tables = finder.tables if finder is not None else []
        except Exception as exc:  # noqa: BLE001
            logger.debug("PyMuPDF find_tables failed on page %s: %s", page.number + 1, exc)
            return results

        for tbl in tables:
            raw_rows = tbl.extract()
            cleaned = _clean_table_rows(raw_rows)
            if not cleaned:
                continue
            b = tbl.bbox
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            results.append((bbox, cleaned))
        return results

    def _extract_fast_blocks(
        self,
        page: Any,
        body_font_size: float,
        hf_blacklist: set[str],
        repeated_img_xrefs: set[int],
        vision_budget: list[int],
    ) -> list[_RawBlock]:
        """Extract tables, layout-cleaned text blocks, headings, and optional figure descriptions."""
        page_width = float(page.rect.width) or 600.0
        page_height = float(page.rect.height) or 800.0
        top_cut = page_height * 0.105
        bottom_cut = page_height * 0.90

        raw_blocks: list[_RawBlock] = []
        text_dict = page.get_text("dict")

        # 1. Tables first so we can exclude their text from prose extraction
        extracted_tables = self._extract_tables_from_page(page, text_dict=text_dict)
        table_bboxes: list[tuple[float, float, float, float]] = []
        for bbox, rows in extracted_tables:
            table_bboxes.append(bbox)
            raw_blocks.append(_RawBlock(kind="table", bbox=bbox, table_rows=rows))

        # 2. Text blocks (with rotated watermark removal, span-gap spacing, table dedup & heading detection)
        caption_candidates: list[tuple[tuple[float, float, float, float], str]] = []

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            b = block.get("bbox", (0, 0, 0, 0))
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

            # Skip text already captured inside an extracted table
            if any(_bbox_overlap_ratio(bbox, tb) > 0.5 for tb in table_bboxes):
                continue

            lines_out: list[str] = []
            max_size = 0.0
            bold_chars = 0
            total_chars = 0

            for line in block.get("lines", []):
                # Drop 90-degree rotated margin stamps (e.g. arXiv IDs) and vertical axis labels
                if not _is_horizontal_line(line):
                    continue
                line_text, line_max_size, line_bold, line_total = _join_line_spans(
                    line.get("spans", []),
                    body_font_size,
                )
                if line_text:
                    lines_out.append(line_text)
                    max_size = max(max_size, line_max_size)
                    bold_chars += line_bold
                    total_chars += line_total

            if not lines_out:
                continue

            joined_flat = re.sub(r"\s+", " ", " ".join(lines_out)).strip()
            if _ARXIV_WATERMARK_RE.match(joined_flat):
                continue
            # Filter page numbers & repeated header/footer edges
            if (bbox[3] <= top_cut or bbox[1] >= bottom_cut) and (
                joined_flat in hf_blacklist or _is_page_number_line(joined_flat)
            ):
                continue
            if _is_page_number_line(joined_flat) or _CN_CHECKBOX_NOISE_RE.match(joined_flat):
                continue

            fixed_text = _unwrap_paragraph_lines(lines_out)
            is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
            heading_level = _detect_heading_level(joined_flat, max_size, is_bold, body_font_size)

            if _CAPTION_RE.match(joined_flat):
                caption_candidates.append((bbox, fixed_text))

            if heading_level is not None:
                raw_blocks.append(
                    _RawBlock(
                        kind="heading",
                        bbox=bbox,
                        text=f"{'#' * heading_level} {fixed_text}",
                        heading_level=heading_level,
                    )
                )
            elif _is_footnote_block(fixed_text, bbox, page_height, max_size, body_font_size):
                raw_blocks.append(_RawBlock(kind="footnote", bbox=bbox, text=fixed_text))
            else:
                raw_blocks.append(_RawBlock(kind="text", bbox=bbox, text=fixed_text))

        # 3. Group composite vector/image figures anchored by "Fig. N / Figure N / 图 N" captions:
        #    absorbs scattered diagram labels inside the figure box & binds figure + caption together.
        grouped_figure_bboxes = self._group_caption_figures(
            page=page,
            raw_blocks=raw_blocks,
            repeated_img_xrefs=repeated_img_xrefs,
            vision_budget=vision_budget,
        )

        # 4. Any remaining standalone large uncaptioned images -> optional VLM description
        if self.enable_vision and self.vision_provider is not None and vision_budget[0] > 0:
            self._append_figure_blocks(
                page=page,
                raw_blocks=raw_blocks,
                repeated_img_xrefs=repeated_img_xrefs,
                caption_candidates=caption_candidates,
                existing_figure_bboxes=grouped_figure_bboxes,
                vision_budget=vision_budget,
            )

        # 5. Recover reading order via XY-Cut, merge multi-line headings, isolate footnotes & stitch prose across floats
        ordered = _sort_blocks_xy_cut(raw_blocks, page_width)
        ordered = self._merge_adjacent_headings(ordered)
        return _stitch_prose_and_floats_in_page(ordered)

    def _collect_visual_primitives(
        self,
        page: Any,
        repeated_img_xrefs: set[int],
    ) -> list[tuple[float, float, float, float]]:
        """Collect bounding boxes of embedded images and non-trivial vector drawings on a page."""
        page_w = float(page.rect.width) or 600.0
        page_h = float(page.rect.height) or 800.0
        rects: list[tuple[float, float, float, float]] = []

        try:
            for info in page.get_image_info(xrefs=True):
                xref = int(info.get("xref", 0))
                if xref in repeated_img_xrefs:
                    continue
                b = info.get("bbox", (0, 0, 0, 0))
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                    rects.append((x0, y0, x1, y1))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to inspect page images: %s", exc)

        try:
            for d in page.get_drawings():
                r = d.get("rect")
                if r is None:
                    continue
                x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                w, h = x1 - x0, y1 - y0
                # Ignore microscopic dots, thin horizontal divider rules, or full-page borders
                if w < 4 and h < 4:
                    continue
                if w > page_w * 0.92 and h > page_h * 0.85:
                    continue
                if h <= 2.0 and w > page_w * 0.25:
                    continue
                rects.append((x0, y0, x1, y1))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to inspect page drawings: %s", exc)

        return rects

    def _group_caption_figures(
        self,
        page: Any,
        raw_blocks: list[_RawBlock],
        repeated_img_xrefs: set[int],
        vision_budget: list[int],
    ) -> list[tuple[float, float, float, float]]:
        """Bind composite vector/raster figures above `Fig. N` captions into unified figure blocks.

        Suppresses scattered internal diagram text labels (e.g. flowchart boxes, plot ticks) from
        polluting prose paragraphs, and optionally renders the entire composite figure for VLM.
        """
        import pymupdf as fitz

        page_w = float(page.rect.width) or 600.0
        caption_indices = [
            idx
            for idx, blk in enumerate(raw_blocks)
            if blk.kind == "text" and _FIGURE_CAPTION_RE.match(blk.text)
        ]
        if not caption_indices:
            return []

        visual_rects = self._collect_visual_primitives(page, repeated_img_xrefs)
        if not visual_rects:
            return []

        # Process figure captions top-to-bottom so stacked figures never absorb each other
        caption_indices.sort(key=lambda idx: raw_blocks[idx].bbox[1])

        grouped_bboxes: list[tuple[float, float, float, float]] = []
        blocks_to_remove: set[int] = set()
        col_floors: dict[str, float] = {"left": 0.0, "right": 0.0, "wide": 0.0}

        for cap_idx in caption_indices:
            cap_blk = raw_blocks[cap_idx]
            cx0, cy0, cx1, cy1 = cap_blk.bbox
            cap_w = cx1 - cx0
            cap_mid_x = (cx0 + cx1) / 2.0

            if cap_w >= page_w * 0.55:
                col_key = "wide"
                col_x0, col_x1 = 0.0, page_w
                floor_y = max(col_floors["wide"], col_floors["left"], col_floors["right"])
            elif cap_mid_x < page_w * 0.50:
                col_key = "left"
                col_x0, col_x1 = 0.0, page_w * 0.52
                floor_y = max(col_floors["left"], col_floors["wide"])
            else:
                col_key = "right"
                col_x0, col_x1 = page_w * 0.48, page_w
                floor_y = max(col_floors["right"], col_floors["wide"])

            # Find any substantial prose block above the caption in the same column to act as a ceiling
            prose_ceilings = [
                blk.bbox[3]
                for i, blk in enumerate(raw_blocks)
                if i != cap_idx
                and i not in blocks_to_remove
                and blk.kind == "text"
                and len(blk.text) >= 150
                and blk.bbox[3] <= cy0 - 20.0
                and blk.bbox[1] >= floor_y
                and ((blk.bbox[0] + blk.bbox[2]) / 2.0) >= col_x0 - 10.0
                and ((blk.bbox[0] + blk.bbox[2]) / 2.0) <= col_x1 + 10.0
            ]
            # Filter visual primitives lying inside this column above the caption
            col_visuals = [
                r
                for r in visual_rects
                if r[3] <= cy0 + 15.0
                and r[1] >= floor_y - 5.0
                and ((r[0] + r[2]) / 2.0) >= col_x0 - 15.0
                and ((r[0] + r[2]) / 2.0) <= col_x1 + 15.0
            ]
            if not col_visuals:
                col_floors[col_key] = max(col_floors[col_key], cy1)
                continue

            # Grow contiguous figure bounding box upward from the caption
            fig_top = cy0
            fig_bottom = cy0
            fig_left = cx0
            fig_right = cx1
            used_visuals: set[int] = set()
            max_vertical_gap = 65.0

            changed = True
            while changed:
                changed = False
                for v_idx, vr in enumerate(col_visuals):
                    if v_idx in used_visuals:
                        continue
                    if vr[3] >= fig_top - max_vertical_gap and vr[1] <= fig_bottom + 10.0:
                        # Do not cross above a long prose paragraph separating an earlier figure
                        crossed_prose = any(
                            vr[3] <= py <= fig_top for py in prose_ceilings
                        )
                        if crossed_prose:
                            continue
                        used_visuals.add(v_idx)
                        fig_top = min(fig_top, vr[1])
                        fig_bottom = max(fig_bottom, vr[3])
                        fig_left = min(fig_left, vr[0])
                        fig_right = max(fig_right, vr[2])
                        changed = True

            fig_h = cy0 - fig_top
            fig_w = fig_right - fig_left
            if not used_visuals or fig_h < 35.0 or fig_w < 60.0:
                col_floors[col_key] = max(col_floors[col_key], cy1)
                continue

            fig_bbox = (fig_left, fig_top, fig_right, cy0)
            grouped_bboxes.append(fig_bbox)
            col_floors[col_key] = max(col_floors[col_key], cy1)

            # Absorb scattered internal diagram labels/sub-captions lying inside the composite figure box
            pad = 8.0
            for i, blk in enumerate(raw_blocks):
                if i == cap_idx or i in blocks_to_remove or blk.kind == "table":
                    continue
                bx0, by0, bx1, by1 = blk.bbox
                bmx = (bx0 + bx1) / 2.0
                bmy = (by0 + by1) / 2.0
                if (
                    (fig_left - pad) <= bmx <= (fig_right + pad)
                    and (fig_top - pad) <= bmy <= (cy0 + 2.0)
                    and len(blk.text) < 260
                ):
                    blocks_to_remove.add(i)

            # Build unified figure block (with optional VLM description of the full composite diagram)
            cap_text = cap_blk.text.strip()
            figure_md = f"[图表 | {cap_text}]"
            if self.enable_vision and self.vision_provider is not None and vision_budget[0] > 0:
                try:
                    clip = fitz.Rect(
                        max(0.0, fig_left - 4.0),
                        max(0.0, fig_top - 4.0),
                        min(page_w, fig_right + 4.0),
                        cy0,
                    )
                    pix = page.get_pixmap(clip=clip, dpi=self.render_dpi)
                    vision_budget[0] -= 1
                    desc = self.vision_provider.describe_figure(pix.tobytes("png"), caption=cap_text)
                    if desc:
                        figure_md = f"[图表 | {cap_text}]\n\n[图表解读]\n{desc}"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("复合图表 VLM 解读失败，已保留结构化图注: %s", exc)

            # Replace caption block in-place with unified figure+caption element
            raw_blocks[cap_idx] = _RawBlock(
                kind="figure",
                bbox=(min(fig_left, cx0), fig_top, max(fig_right, cx1), cy1),
                text=figure_md,
            )

        if blocks_to_remove:
            kept = [blk for i, blk in enumerate(raw_blocks) if i not in blocks_to_remove]
            raw_blocks[:] = kept

        return grouped_bboxes

    @staticmethod
    def _merge_adjacent_headings(blocks: list[_RawBlock]) -> list[_RawBlock]:
        """Merge wrapped multi-line headings of the same level (e.g. a 2-line paper title)."""
        if len(blocks) <= 1:
            return blocks
        merged: list[_RawBlock] = [blocks[0]]
        for blk in blocks[1:]:
            prev = merged[-1]
            same_heading = (
                prev.kind == "heading"
                and blk.kind == "heading"
                and prev.heading_level == blk.heading_level
                and prev.heading_level in {1, 2}
            )
            if same_heading:
                v_gap = blk.bbox[1] - prev.bbox[3]
                prev_h = max(prev.bbox[3] - prev.bbox[1], 10.0)
                horiz_overlap = min(prev.bbox[2], blk.bbox[2]) > max(prev.bbox[0], blk.bbox[0])
                next_clean = blk.text.lstrip("#").strip()
                starts_new_section = bool(
                    _ROMAN_H1_RE.match(next_clean)
                    or _NUM_H1_RE.match(next_clean)
                    or _CN_H1_RE.match(next_clean)
                )
                if -prev_h * 0.4 <= v_gap <= prev_h * 1.2 and horiz_overlap and not starts_new_section:
                    prev_clean = prev.text.lstrip("#").strip()
                    level = prev.heading_level or 1
                    merged[-1] = _RawBlock(
                        kind="heading",
                        bbox=(
                            min(prev.bbox[0], blk.bbox[0]),
                            min(prev.bbox[1], blk.bbox[1]),
                            max(prev.bbox[2], blk.bbox[2]),
                            max(prev.bbox[3], blk.bbox[3]),
                        ),
                        text=f"{'#' * level} {prev_clean} {next_clean}",
                        heading_level=level,
                    )
                    continue
            merged.append(blk)
        return merged

    def _append_figure_blocks(
        self,
        page: Any,
        raw_blocks: list[_RawBlock],
        repeated_img_xrefs: set[int],
        caption_candidates: list[tuple[tuple[float, float, float, float], str]],
        existing_figure_bboxes: list[tuple[float, float, float, float]],
        vision_budget: list[int],
    ) -> None:
        import pymupdf as fitz

        try:
            image_infos = page.get_image_info(xrefs=True)
        except Exception:  # noqa: BLE001
            return

        seen_rects: list[tuple[float, float, float, float]] = list(existing_figure_bboxes)
        for info in image_infos:
            if vision_budget[0] <= 0:
                break
            xref = int(info.get("xref", 0))
            if xref in repeated_img_xrefs:
                continue
            width_px = int(info.get("width", 0))
            height_px = int(info.get("height", 0))
            if width_px < self.min_figure_px or height_px < self.min_figure_px:
                continue

            b = info.get("bbox", (0, 0, 0, 0))
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            if (bbox[2] - bbox[0]) < 80 or (bbox[3] - bbox[1]) < 60:
                continue
            if any(_bbox_overlap_ratio(bbox, prev) > 0.5 for prev in seen_rects):
                continue
            seen_rects.append(bbox)

            # Find closest figure caption below or above the image
            caption = ""
            best_dist = 90.0
            for cbbox, ctext in caption_candidates:
                dist = min(abs(cbbox[1] - bbox[3]), abs(bbox[1] - cbbox[3]))
                if dist < best_dist:
                    best_dist = dist
                    caption = ctext

            try:
                clip = fitz.Rect(*bbox)
                pix = page.get_pixmap(clip=clip, dpi=self.render_dpi)
                vision_budget[0] -= 1
                desc = self.vision_provider.describe_figure(pix.tobytes("png"), caption=caption)  # type: ignore[union-attr]
                if desc:
                    prefix = f"[图表解读 | {caption}]" if caption else "[图表解读]"
                    raw_blocks.append(
                        _RawBlock(kind="figure", bbox=bbox, text=f"{prefix}\n{desc}")
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("内嵌图表 VLM 解读失败，已跳过: %s", exc)

    def _stitch_cross_page_tables(self, per_page_blocks: list[list[_RawBlock]], page_heights: list[float]) -> None:
        """Propagate table headers across page boundaries for split multi-page tables."""
        for i in range(len(per_page_blocks) - 1):
            curr_blocks = per_page_blocks[i]
            next_blocks = per_page_blocks[i + 1]
            if not curr_blocks or not next_blocks:
                continue

            last_blk = curr_blocks[-1]
            first_next = next_blocks[0]
            if last_blk.kind != "table" or first_next.kind != "table":
                continue
            if not last_blk.table_rows or not first_next.table_rows:
                continue

            # Check spatial proximity to bottom of page N and top of page N+1
            curr_h = max(page_heights[i], 1.0)
            next_h = max(page_heights[i + 1], 1.0)
            near_bottom = last_blk.bbox[3] >= curr_h * 0.60
            near_top = first_next.bbox[1] <= next_h * 0.35
            same_cols = len(last_blk.table_rows[0]) == len(first_next.table_rows[0])

            if near_bottom and near_top and same_cols:
                prev_headers = tuple(last_blk.table_rows[0])
                if _row_looks_like_data(first_next.table_rows[0], prev_headers):
                    first_next.table_rows = [list(prev_headers), *first_next.table_rows]

    def _stitch_cross_page_prose(
        self,
        per_page_blocks: list[list[_RawBlock]],
        page_raw_texts: list[str],
        hf_blacklist: set[str] | None = None,
    ) -> None:
        """Stitch unfinished sentences broken across page boundaries (skipping floating figures/tables/footnotes)."""
        total_pages = len(per_page_blocks)
        for i in range(total_pages - 1):
            curr_blocks = per_page_blocks[i]
            next_blocks = per_page_blocks[i + 1]
            if not curr_blocks or not next_blocks:
                continue
            if _is_toc_page(
                page_raw_texts[i],
                hf_blacklist=hf_blacklist,
                page_num=i + 1,
                total_pages=total_pages,
            ) or _is_toc_page(
                page_raw_texts[i + 1],
                hf_blacklist=hf_blacklist,
                page_num=i + 2,
                total_pages=total_pages,
            ):
                continue

            # Find last prose block on page N (skip trailing footnotes/floats at bottom of page N)
            last_text_idx: int | None = None
            for idx in range(len(curr_blocks) - 1, -1, -1):
                if curr_blocks[idx].kind in {"footnote", "figure", "table"}:
                    continue
                if curr_blocks[idx].kind == "text":
                    last_text_idx = idx
                break
            if last_text_idx is None:
                continue

            # Find first prose block on page N+1 (skip leading floating figures/tables like top-of-page Fig. 2)
            first_text_idx: int | None = None
            for idx, blk in enumerate(next_blocks):
                if blk.kind in {"figure", "table"}:
                    continue
                if blk.kind == "text":
                    first_text_idx = idx
                break
            if first_text_idx is None:
                continue

            prev_blk = curr_blocks[last_text_idx]
            next_blk = next_blocks[first_text_idx]
            if _is_continuation_pair(prev_blk.text, next_blk.text):
                curr_blocks[last_text_idx] = _RawBlock(
                    kind="text",
                    bbox=prev_blk.bbox,
                    text=_stitch_texts(prev_blk.text, next_blk.text),
                )
                del next_blocks[first_text_idx]

    def _parse_pdf(
        self,
        path: Path,
        file_meta: FileMeta,
        file_hash: str,
    ) -> ParsedDocument:
        import pymupdf as fitz

        pages_out: list[ParsedPage] = []
        skipped_pages: list[tuple[int, PageRole]] = []

        with fitz.open(path) as doc:
            total_pages = len(doc)
            if total_pages == 0:
                return ParsedDocument(
                    file_id=file_meta.file_id,
                    filename=file_meta.filename,
                    file_hash=file_hash,
                    pages=[],
                )

            # Simple fallback mode when advanced layout parsing is explicitly disabled
            if not self.enable_advanced_pdf:
                for page_idx, page in enumerate(doc, start=1):
                    txt = page.get_text("text").strip()
                    if not txt:
                        continue
                    el = ParsedElement(kind="text", content=txt, page=page_idx)
                    pages_out.append(
                        ParsedPage(page_num=page_idx, elements=[el], markdown=txt)
                    )
                return ParsedDocument(
                    file_id=file_meta.file_id,
                    filename=file_meta.filename,
                    file_hash=file_hash,
                    pages=pages_out,
                )

            # Extract embedded PDF TOC bookmarks if present (filtering noisy Word/OLE boilerplate)
            raw_toc = doc.get_toc(simple=True) or []
            toc_by_page: dict[int, list[tuple[int, str]]] = {}
            embedded_outline: list[tuple[int, str, int]] = []
            for entry in raw_toc:
                if len(entry) >= 3:
                    lvl, title, pno = int(entry[0]), str(entry[1]).strip(), int(entry[2])
                    if (
                        not title
                        or pno < 1
                        or len(title) > 48
                        or title.endswith(("。", ".", "；", ";"))
                        or _TOC_NOISE_RE.match(title)
                        or _CN_CHECKBOX_NOISE_RE.match(title)
                        or "保证年度报告内容" in title
                    ):
                        continue
                    embedded_outline.append((lvl, title, pno))
                    toc_by_page.setdefault(pno, []).append((lvl, title))

            body_font_size, hf_blacklist, repeated_img_xrefs = self._collect_pdf_stats(doc)
            vision_budget = [self.vision_max_calls_per_doc]

            per_page_blocks: list[list[_RawBlock]] = []
            page_heights: list[float] = []
            page_raw_texts: list[str] = []
            page_used_vision: list[bool] = []

            # Pass 2: Per-page triage -> Vision slow path or PyMuPDF fast path
            for page_idx, page in enumerate(doc, start=1):
                page_heights.append(float(page.rect.height) or 800.0)
                plain_text = page.get_text("text").strip()
                page_raw_texts.append(plain_text)

                has_visual_content = bool(page.get_images(full=False)) or len(page.get_drawings()) > 10
                is_scanned_or_slide = (
                    len(plain_text) < self.min_text_chars_for_fast_path and has_visual_content
                )

                if (
                    is_scanned_or_slide
                    and self.enable_vision
                    and self.vision_provider is not None
                    and vision_budget[0] > 0
                ):
                    try:
                        pix = page.get_pixmap(dpi=self.render_dpi)
                        vision_budget[0] -= 1
                        md = self.vision_provider.parse_page_image(pix.tobytes("png"), page_idx)
                        if md:
                            per_page_blocks.append(
                                [_RawBlock(kind="text", bbox=(0.0, 0.0, float(page.rect.width), float(page.rect.height)), text=md)]
                            )
                            page_raw_texts[-1] = md
                            page_used_vision.append(True)
                            continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("第 %d 页 VLM 视觉解析失败，回退文本快路径: %s", page_idx, exc)

                blocks = self._extract_fast_blocks(
                    page=page,
                    body_font_size=body_font_size,
                    hf_blacklist=hf_blacklist,
                    repeated_img_xrefs=repeated_img_xrefs,
                    vision_budget=vision_budget,
                )
                per_page_blocks.append(blocks)
                page_used_vision.append(False)

            # Pass 3: Cross-page continued-table header propagation & cross-page prose stitching
            self._stitch_cross_page_tables(per_page_blocks, page_heights)
            self._stitch_cross_page_prose(per_page_blocks, page_raw_texts, hf_blacklist=hf_blacklist)

            # Pass 4: Maintain persistent section heading stack + classify page roles
            heading_stack: list[tuple[int, str]] = []
            derived_outline: list[tuple[int, str, int]] = []
            in_references = False
            in_appendix = False

            for idx in range(total_pages):
                page_num = idx + 1
                blocks = per_page_blocks[idx]
                raw_text = page_raw_texts[idx]
                used_vision = page_used_vision[idx]

                # Snapshot heading stack so TOC / cover pages never pollute chapter tracking
                prev_stack = list(heading_stack)
                prev_outline_len = len(derived_outline)
                is_toc = _is_toc_page(
                    raw_text,
                    hf_blacklist=hf_blacklist,
                    page_num=page_num,
                    total_pages=total_pages,
                )

                # Seed heading stack from embedded PDF TOC when this page opens a bookmarked section
                if not is_toc and page_num in toc_by_page:
                    for lvl, title in toc_by_page[page_num]:
                        while heading_stack and heading_stack[-1][0] >= lvl:
                            heading_stack.pop()
                        heading_stack.append((lvl, title))

                # Convert raw blocks into provisional ParsedElements with section_path
                provisional: list[ParsedElement] = []
                for blk in blocks:
                    if blk.kind == "heading" and blk.heading_level is not None and not is_toc:
                        clean_title = blk.text.lstrip("#").strip()
                        while heading_stack and heading_stack[-1][0] >= blk.heading_level:
                            heading_stack.pop()
                        heading_stack.append((blk.heading_level, clean_title))
                        derived_outline.append((blk.heading_level, clean_title, page_num))
                        provisional.append(
                            ParsedElement(
                                kind="heading",
                                content=blk.text,
                                page=page_num,
                                section_path=tuple(t for _, t in heading_stack),
                                bbox=blk.bbox,
                                heading_level=blk.heading_level,
                            )
                        )
                    elif blk.kind == "table" and blk.table_rows:
                        md_tbl, headers = _format_markdown_table(blk.table_rows)
                        if md_tbl:
                            provisional.append(
                                ParsedElement(
                                    kind="table",
                                    content=md_tbl,
                                    page=page_num,
                                    section_path=tuple(t for _, t in heading_stack),
                                    bbox=blk.bbox,
                                    table_headers=headers,
                                )
                            )
                    elif blk.text.strip():
                        provisional.append(
                            ParsedElement(
                                kind=blk.kind if not is_toc else "text",
                                content=blk.text.strip(),
                                page=page_num,
                                section_path=() if is_toc else tuple(t for _, t in heading_stack),
                                bbox=blk.bbox,
                            )
                        )

                active_section = tuple(t for _, t in heading_stack)
                page_role, in_references, in_appendix = _classify_page_role(
                    page_num=page_num,
                    total_pages=total_pages,
                    elements=provisional,
                    raw_text=raw_text,
                    active_section_path=active_section,
                    in_references=in_references,
                    in_appendix=in_appendix,
                    hf_blacklist=hf_blacklist,
                )

                # Roll back stack/outline mutations if this page turned out to be a cover or TOC
                if page_role in {"cover", "toc"}:
                    heading_stack = prev_stack
                    del derived_outline[prev_outline_len:]

                # Stamp resolved page_role onto every element on the page
                final_elements = [
                    ParsedElement(
                        kind=el.kind,
                        content=el.content,
                        page=el.page,
                        section_path=el.section_path,
                        page_role=page_role,
                        bbox=el.bbox,
                        heading_level=el.heading_level,
                        table_headers=el.table_headers,
                    )
                    for el in provisional
                ]

                skip_indexing = page_role in self.skip_page_roles
                if skip_indexing:
                    skipped_pages.append((page_num, page_role))

                md_page = _render_page_markdown(final_elements)
                if md_page or skip_indexing:
                    pages_out.append(
                        ParsedPage(
                            page_num=page_num,
                            elements=final_elements,
                            markdown=md_page,
                            page_role=page_role,
                            skip_indexing=skip_indexing,
                            used_vision=used_vision,
                        )
                    )

        return ParsedDocument(
            file_id=file_meta.file_id,
            filename=file_meta.filename,
            file_hash=file_hash,
            pages=pages_out,
            toc_outline=embedded_outline or derived_outline,
            skipped_pages=skipped_pages,
        )
