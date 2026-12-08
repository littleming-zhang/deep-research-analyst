"""Offline Topic-Page Guide Cards for mega-sections (>= N pages).

For ultra-long narrative chapters (e.g., 10-K Item 1A Risk Factors, Item 7 MD&A,
long regulatory/whitepaper chapters spanning >= 5 pages), generates a compact
structured "Topic -> Page Numbers" index card at ingestion time and caches it on disk.

During multi-hop retrieval:
1. Hop 1 retrieves the guide card on broad/scattered queries (e.g., "primary customers of Boeing").
2. Hop 2 reads the exact page coordinates listed on the card (`p.8, p.10, p.14`) via `read_pages`,
   pulling dispersed verbatim evidence cleanly into the final Cross-Encoder pool.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from deep_research.core.llm import ChatModelProtocol, invoke_structured
from deep_research.services.chunker import StructuredChunk, build_contextual_text

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_GUIDE_CACHE_VERSION = "guide_v1"

SECTION_GUIDE_SYSTEM_PROMPT = """你是长文档「章节主题-页码导览卡」构建专家。
你将收到某份长文档中一个超长章节（跨多页）按页码整理的摘要摘录。
请提炼一张高度凝练、检索友好的结构化导览卡：
1. `summary`：用 2~3 句话概括该章节覆盖的核心议题。
2. `entries`：提炼 5~12 条最重要的子主题索引，每条包含：
   - `topic`：简洁准确的主题标题（保留原文关键英文/中文专业术语）；
   - `keywords`：3~6 个用户最可能用来提问的检索关键词、实体名、关键百分比或核心指标（如 `primary customers`, `commercial airlines`, `U.S. government`, `40% of revenues`）；
   - `pages`：该主题在下方摘录中**真实出现**的 1-based 页码列表（严禁编造摘录中未出现的页码）。
3. 务必覆盖整章前、中、后不同页码区间的关键主题，尤其是客户构成、重大诉讼、关键财务比率、监管/风险集中度等高价值事实。"""

SECTION_GUIDE_USER_TEMPLATE = """文档名：{filename}
章节名：{section_name}（第 {min_page} 页 ~ 第 {max_page} 页，共 {page_count} 页）

按页整理的章节摘录：
{page_digest}

请输出该超长章节的结构化主题-页码导览卡。"""


class TopicPageEntry(BaseModel):
    """Single topic-to-page index entry inside a mega-section guide card."""

    topic: str = Field(..., description="简洁准确的主题标题")
    keywords: list[str] = Field(
        default_factory=list,
        description="3~6 个高价值检索关键词/实体/百分比",
    )
    pages: list[int] = Field(
        default_factory=list,
        description="该主题真实出现的 1-based 页码列表",
    )

    @field_validator("keywords", "pages", mode="before")
    @classmethod
    def _coerce_list(cls, value: Any) -> Any:
        if value is None:
            return []
        return value


class SectionGuideOutput(BaseModel):
    """Structured LLM output for one mega-section topic-page guide card."""

    summary: str = Field(default="", description="2~3 句话概括整章核心内容")
    entries: list[TopicPageEntry] = Field(
        default_factory=list,
        description="5~12 条覆盖全章的主题-页码索引条目",
    )

    @field_validator("entries", mode="before")
    @classmethod
    def _coerce_entries(cls, value: Any) -> Any:
        return [] if value is None else value


def _load_guide_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_guide_cache(cache_path: Path, data: dict[str, dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_path)


def _build_even_page_digest(
    parents_by_page: dict[int, list[str]],
    max_total_chars: int = 12000,
) -> str:
    """Build a page-labeled digest distributing character budget evenly across every page."""
    pages = sorted(parents_by_page)
    if not pages:
        return ""
    per_page_budget = max(220, max_total_chars // len(pages))
    blocks: list[str] = []
    for pno in pages:
        texts = parents_by_page[pno]
        per_par = max(120, per_page_budget // max(1, len(texts)))
        snippets: list[str] = []
        used = 0
        for txt in texts:
            clean = " ".join(txt.split())
            if not clean:
                continue
            piece = clean[:per_par]
            snippets.append(piece)
            used += len(piece)
            if used >= per_page_budget:
                break
        if snippets:
            blocks.append(f"[p.{pno}] " + " | ".join(snippets))
    return "\n".join(blocks)


def _render_guide_text(
    filename: str,
    section_name: str,
    min_page: int,
    max_page: int,
    valid_pages: set[int],
    guide: SectionGuideOutput,
) -> str:
    """Render structured SectionGuideOutput into a high-signal searchable guide card."""
    lines = [
        f"[章节主题-页码导览卡 | {filename} | 章节: {section_name} (p.{min_page}-p.{max_page})]",
    ]
    if guide.summary.strip():
        lines.append(f"章节摘要：{guide.summary.strip()}")
    lines.append("主题页码索引（如需核实原文细节，请按标注页码调用 read_pages 精读）：")
    for entry in guide.entries[:14]:
        topic = entry.topic.strip()
        if not topic:
            continue
        clean_pages = sorted({int(p) for p in entry.pages if int(p) in valid_pages})
        if not clean_pages:
            continue
        kw_str = ", ".join(k.strip() for k in entry.keywords[:6] if k and k.strip())
        p_str = ", ".join(f"p.{p}" for p in clean_pages)
        if kw_str:
            lines.append(f"- {topic} ({kw_str}) -> {p_str}")
        else:
            lines.append(f"- {topic} -> {p_str}")
    return "\n".join(lines).strip()


def build_section_guide_chunks(
    structured_chunks: list[StructuredChunk],
    llm: ChatModelProtocol,
    *,
    min_pages: int = 5,
    min_parents: int = 8,
    max_guides_per_doc: int = 6,
    cache_dir: str | Path | None = None,
    enable_contextual_prefix: bool = True,
    max_workers: int = 3,
) -> list[StructuredChunk]:
    """Generate cached Topic-Page Guide Cards for mega-sections spanning >= `min_pages` pages."""
    if not structured_chunks:
        return []

    # Group deduplicated parent chunks by top-level section name
    by_top_sec: dict[str, dict[int, list[str]]] = {}
    parent_seen: set[str] = set()
    sample_chunk = structured_chunks[0]

    for sc in structured_chunks:
        if sc.parent_id in parent_seen:
            continue
        parent_seen.add(sc.parent_id)
        if sc.page is None or not sc.section_path.strip():
            continue
        top_sec = sc.section_path.split(" > ")[0].strip()
        if not top_sec:
            continue
        by_top_sec.setdefault(top_sec, {}).setdefault(sc.page, []).append(
            sc.parent_content or sc.content
        )

    # Select mega-sections qualifying by page span and parent count
    candidates: list[tuple[str, dict[int, list[str]], int, int]] = []
    for sec_name, pmap in by_top_sec.items():
        n_pages = len(pmap)
        n_parents = sum(len(v) for v in pmap.values())
        if n_pages >= min_pages and n_parents >= min_parents:
            candidates.append((sec_name, pmap, n_pages, n_parents))

    if not candidates:
        return []

    # Prioritize largest mega-sections (most distinct pages), capped at max_guides_per_doc
    candidates.sort(key=lambda item: (item[2], item[3]), reverse=True)
    selected = candidates[:max_guides_per_doc]

    cache_path = Path(cache_dir) / f"section_guides_{_GUIDE_CACHE_VERSION}.json" if cache_dir else None
    cache_data: dict[str, dict[str, Any]] = {}
    if cache_path is not None:
        with _CACHE_LOCK:
            cache_data = _load_guide_cache(cache_path)

    file_id = sample_chunk.file_id
    filename = sample_chunk.filename
    file_hash = sample_chunk.file_hash

    def _build_one(
        idx_and_item: tuple[int, tuple[str, dict[int, list[str]], int, int]],
    ) -> tuple[str | None, dict[str, Any] | None, StructuredChunk | None]:
        g_idx, (sec_name, pmap, n_pages, _) = idx_and_item
        pages = sorted(pmap)
        min_p, max_p = pages[0], pages[-1]
        valid_pages = set(pages)
        digest = _build_even_page_digest(pmap, max_total_chars=12000)
        digest_hash = hashlib.sha256(digest.encode()).hexdigest()[:12]
        ckey = hashlib.sha256(
            f"{_GUIDE_CACHE_VERSION}|{file_hash}|{sec_name}|{digest_hash}".encode()
        ).hexdigest()[:24]

        cached_entry = cache_data.get(ckey)
        new_cache_payload: dict[str, Any] | None = None
        if cached_entry is not None:
            try:
                guide_out = SectionGuideOutput.model_validate(cached_entry)
            except Exception:  # noqa: BLE001
                cached_entry = None

        if cached_entry is None:
            messages = [
                ("system", SECTION_GUIDE_SYSTEM_PROMPT),
                (
                    "user",
                    SECTION_GUIDE_USER_TEMPLATE.format(
                        filename=filename,
                        section_name=sec_name,
                        min_page=min_p,
                        max_page=max_p,
                        page_count=n_pages,
                        page_digest=digest,
                    ),
                ),
            ]
            try:
                guide_out = invoke_structured(llm, SectionGuideOutput, messages)
                new_cache_payload = guide_out.model_dump()
            except Exception as exc:  # noqa: BLE001
                logger.warning("生成章节导览卡失败 (%s | %s): %s", filename, sec_name, exc)
                return None, None, None

        guide_text = _render_guide_text(
            filename=filename,
            section_name=sec_name,
            min_page=min_p,
            max_page=max_p,
            valid_pages=valid_pages,
            guide=guide_out,
        )
        if not guide_text or "-> p." not in guide_text:
            return ckey, new_cache_payload, None

        parent_id = f"{file_id}_guide_{g_idx}"
        chunk_id = f"{parent_id}_c1"
        ctx_text = (
            build_contextual_text(
                content=guide_text,
                filename=filename,
                section_path=sec_name,
                page=min_p,
                chunk_kind="text",
            )
            if enable_contextual_prefix
            else guide_text
        )
        chunk = StructuredChunk(
            chunk_id=chunk_id,
            parent_id=parent_id,
            file_id=file_id,
            filename=filename,
            page=min_p,
            content=guide_text,
            parent_content=guide_text,
            contextual_text=ctx_text,
            file_hash=file_hash,
            section_path=sec_name,
            page_role="body",
            chunk_kind="text",
        )
        return ckey, new_cache_payload, chunk

    indexed_items = list(enumerate(selected, start=1))
    if len(indexed_items) > 1 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(indexed_items))) as pool:
            results = list(pool.map(_build_one, indexed_items))
    else:
        results = [_build_one(item) for item in indexed_items]

    guide_chunks: list[StructuredChunk] = []
    dirty = False
    for ckey, payload, chunk in results:
        if ckey and payload is not None:
            cache_data[ckey] = payload
            dirty = True
        if chunk is not None:
            guide_chunks.append(chunk)

    if dirty and cache_path is not None:
        with _CACHE_LOCK:
            merged = _load_guide_cache(cache_path)
            merged.update(cache_data)
            _save_guide_cache(cache_path, merged)

    return guide_chunks
