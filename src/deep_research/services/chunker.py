"""结构感知分块器（Structure-Aware Chunker）：按章节边界 + 元素类型 + 父子块（Small-to-Big）切分文档。

核心职责（消费第一关 `DocumentParser` 产出的 `ParsedDocument`）：
1. 章节硬边界：不同 `section_path` 绝不混拼在同一个块里，杜绝跨章语义串台；
2. 表格与图表保护：图表保持独立原子块；超大表格只按行切分，且每一块自动补齐表头行；
3. 父子块（Small-to-Big）：
   - 父块（Parent，~1100 字）：保留完整语境，供精排 Rerank 与大模型阅读；
   - 子块（Child，~320 字）：粒度精细，专供 BM25 关键词检索与 Qdrant 向量召回；
4. 零成本上下文注入（Contextual Prefix）：给每个子块拼上 `[文档 | 章节 | 页码]` 头部生成 `contextual_text`，
   无需调 LLM 即可大幅提升章节定位与跨段落检索准确率。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from deep_research.services.doc_parser import ElementKind, PageRole, ParsedDocument, ParsedElement

_TABLE_CAPTION_HINT_RE = re.compile(
    r"(?:^table\s*\d|^表\s*\d|consolidated\s+statement|balance\s+sheet|cash\s+flows?|"
    r"statement\s+of\s+(?:income|operations|equity|earnings|comprehensive)|"
    r"\((?:in\s+)?(?:millions|thousands|billions|dollars)|years?\s+ended|fiscal\s+years?|"
    r"summary\s+of\s+financial|合并资产负债表|合并利润表|合并现金流量表|母公司(?:资产负债|利润|现金流量)表|"
    r"主要会计数据|财务指标|营业收入构成|研发投入|币种\s*[:：]|单位\s*[:：]|万元|亿元)",
    re.IGNORECASE,
)
_CAPTION_ABBREV_RE = re.compile(
    r"\b(?:vs|inc|corp|co|ltd|no|nos|fig|approx|est|dept|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.\s",
    re.IGNORECASE,
)


def _extract_table_caption_prefix(prose_buf: list[str]) -> str:
    """Pull 1-2 short table title/unit/year lines from the tail of `prose_buf` to stick onto a table.

    Prevents financial statements and titled tables from becoming "headless" when flushed
    separately from their immediately preceding title/unit metadata lines.
    """
    if not prose_buf:
        return ""
    picked: list[str] = []
    total_chars = 0
    while prose_buf and len(picked) < 3:
        cand = prose_buf[-1].strip()
        if not cand or len(cand) > 180 or total_chars + len(cand) > 260:
            break
        # Reject multi-sentence body paragraphs (ignoring common table abbreviations like "vs.", "Inc.")
        sentence_check = _CAPTION_ABBREV_RE.sub("", cand)
        if sentence_check.count(". ") + sentence_check.count("。") >= 2:
            break
        is_hinted = bool(_TABLE_CAPTION_HINT_RE.search(cand))
        is_short_title = (
            len(cand) <= 95
            and not cand.endswith((".", "。", ";", "；"))
            and "\n" not in cand
        )
        if not (is_hinted or is_short_title):
            break
        picked.append(prose_buf.pop())
        total_chars += len(cand)
    if not picked:
        return ""
    picked.reverse()
    return "\n".join(picked).strip()

# ---------------------------------------------------------------------------
# 结构化分块数据模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuredChunk:
    """单个可建索引的子块（携带所属父块原文、章节路径、页面角色与检索用上下文文本）。"""

    chunk_id: str          # 子块唯一 ID，例如 doc1_p3_par1_c1
    parent_id: str         # 所属父块 ID，例如 doc1_p3_par1（多个子块共享同一个父块）
    file_id: str           # 来源文件 ID
    filename: str          # 来源文件名（用于引用展示与上下文前缀）
    page: int | None       # 1-based 页码
    content: str           # 子块干净正文（300 字左右）
    parent_content: str    # 父块完整正文（1100 字左右；图表/表格等原子块等于 content）
    contextual_text: str   # 带 `[文档 | 章节 | 页码]` 前缀的检索文本（专供 BM25 & Embedding）
    file_hash: str         # 文件内容指纹（用于幂等去重）
    section_path: str = "" # 章节面包屑路径，例如 "III. METHOD > B. Temporal Attribution"
    page_role: PageRole = "body"      # 页面角色：body / front_matter / appendix 等
    chunk_kind: ElementKind = "text"  # 元素类型：text / table / figure / footnote


# ---------------------------------------------------------------------------
# 纯文本递归切分 & 超大表格按行切分工具
# ---------------------------------------------------------------------------


def split_text_recursive(text: str, chunk_size: int = 320, chunk_overlap: int = 60) -> list[str]:
    """按自然段落与中英文句子边界递归切分长文本，并保留相邻块重叠上下文。"""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    # 按语义从粗到细的分隔符优先级：双换行(段落) -> 单换行 -> 中文句末 -> 英文句末 -> 空格
    separators = ["\n\n", "\n", "。", "！", "？", ". ", " "]
    units = _split_by_separators(normalized, separators, chunk_size)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + len(unit) + 1 <= chunk_size:
            current = f"{current}\n{unit}"
        else:
            chunks.append(current.strip())
            # 从上一块末尾截取重叠尾巴，防止关键语义刚好卡在切分边界上被截断
            tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            current = (
                f"{tail}\n{unit}".strip()
                if tail and len(tail) + len(unit) + 1 <= chunk_size
                else unit
            )

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _split_by_separators(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """递归按分隔符列表把超长文本拆成每个都不超过 `chunk_size` 的最小语义单元。"""
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        # 兜底硬切：所有自然分隔符都用完依然超长（如超长无空格串）
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    parts = [p.strip() for p in text.split(sep) if p.strip()]
    if len(parts) <= 1:
        return _split_by_separators(text, separators[1:], chunk_size)

    result: list[str] = []
    for part in parts:
        if len(part) <= chunk_size:
            result.append(part)
        else:
            result.extend(_split_by_separators(part, separators[1:], chunk_size))
    return result


def split_markdown_table_by_rows(
    table_markdown: str,
    max_chunk_size: int = 1200,
) -> list[str]:
    """保护表格结构：若整张 Markdown 表格不超限则原样保留；超大表只按行切分，且每块自动补齐表头。"""
    cleaned = table_markdown.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chunk_size:
        return [cleaned]

    lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
    # 标准 Markdown 表格至少需要：第0行表头 + 第1行分隔线(`| --- |`) + 第2行数据
    if len(lines) <= 2:
        return [cleaned]

    header_block = f"{lines[0]}\n{lines[1]}"
    data_rows = lines[2:]

    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in data_rows:
        row_cost = len(row) + 1  # +1 为换行符
        if current_rows and current_len + row_cost > max_chunk_size:
            chunks.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + row_cost
        else:
            current_rows.append(row)
            current_len += row_cost

    if current_rows:
        chunks.append(header_block + "\n" + "\n".join(current_rows))

    return chunks or [cleaned]


def build_contextual_text(
    content: str,
    filename: str,
    section_path: str,
    page: int | None,
    chunk_kind: ElementKind = "text",
) -> str:
    """零成本上下文注入：为检索文本拼装 `[文档 | 章节 | 页码]` 语义头，专供 BM25 与向量化。"""
    meta_parts: list[str] = []
    if filename:
        meta_parts.append(f"文档: {filename}")
    if section_path:
        meta_parts.append(f"章节: {section_path}")
    if page is not None:
        meta_parts.append(f"第{page}页")
    if chunk_kind == "table":
        meta_parts.append("类型: 表格")
    elif chunk_kind == "figure":
        meta_parts.append("类型: 图表")
    elif chunk_kind == "footnote":
        meta_parts.append("类型: 脚注")

    if not meta_parts:
        return content
    return f"[{' | '.join(meta_parts)}]\n{content}"


# ---------------------------------------------------------------------------
# 结构感知父子分块器
# ---------------------------------------------------------------------------


class StructureAwareChunker:
    """消费 `ParsedDocument` 的结构感知分块器，产出支持父子块检索的 `StructuredChunk` 列表。"""

    def __init__(
        self,
        parent_chunk_size: int = 1100,
        child_chunk_size: int = 320,
        child_chunk_overlap: int = 60,
        max_table_chunk_size: int = 1200,
        max_table_parent_size: int = 3200,
        enable_parent_child: bool = True,
        enable_contextual_prefix: bool = True,
    ) -> None:
        # 保证父块不小于子块，避免参数误配
        self.child_chunk_size = max(40, child_chunk_size)
        self.parent_chunk_size = max(parent_chunk_size, self.child_chunk_size)
        self.child_chunk_overlap = min(max(0, child_chunk_overlap), self.child_chunk_size // 2)
        self.max_table_chunk_size = max(max_table_chunk_size, 400)
        self.max_table_parent_size = max(max_table_parent_size, self.max_table_chunk_size)
        self.enable_parent_child = enable_parent_child
        self.enable_contextual_prefix = enable_contextual_prefix

    def chunk_document(self, parsed_doc: ParsedDocument) -> list[StructuredChunk]:
        """将整篇已解析文档按章节边界与元素类型切分为父子结构块。"""
        all_chunks: list[StructuredChunk] = []
        parent_seq = 0  # 全文档递增父块编号，确保 parent_id 唯一且有序

        # 正文父块缓冲区：只在同一章节（section_path）+ 同一页面角色（page_role）内聚合
        prose_buf: list[str] = []
        prose_len = 0
        prose_page: int | None = None
        prose_section: str = ""
        prose_role: PageRole = "body"
        pending_heading: str = ""  # 暂存新章节标题，合并进该章节首个父块开头增强可读性
        last_flushed_prose: tuple[int | None, str, str] = (None, "", "")  # 记录同页刚封存的正文末尾，供小表短引文回看

        def emit_parent_and_children(
            parent_text: str,
            page: int | None,
            section_str: str,
            role: PageRole,
            kind: ElementKind,
            explicit_children: list[str] | None = None,
        ) -> None:
            """将一个定型的父块拆分为 1~N 个子块并追加到结果列表。"""
            nonlocal parent_seq
            cleaned_parent = parent_text.strip()
            if not cleaned_parent:
                return

            parent_seq += 1
            page_tag = f"p{page}" if page is not None else "p0"
            parent_id = f"{parsed_doc.file_id}_{page_tag}_par{parent_seq}"

            if explicit_children is not None:
                child_pieces = [c.strip() for c in explicit_children if c.strip()] or [cleaned_parent]
            elif (
                self.enable_parent_child
                and kind == "text"
                and len(cleaned_parent) > self.child_chunk_size
            ):
                child_pieces = split_text_recursive(
                    cleaned_parent,
                    chunk_size=self.child_chunk_size,
                    chunk_overlap=self.child_chunk_overlap,
                )
            else:
                child_pieces = [cleaned_parent]

            for c_idx, child_text in enumerate(child_pieces, start=1):
                chunk_id = f"{parent_id}_c{c_idx}"
                ctx_text = (
                    build_contextual_text(
                        content=child_text,
                        filename=parsed_doc.filename,
                        section_path=section_str,
                        page=page,
                        chunk_kind=kind,
                    )
                    if self.enable_contextual_prefix
                    else child_text
                )
                all_chunks.append(
                    StructuredChunk(
                        chunk_id=chunk_id,
                        parent_id=parent_id,
                        file_id=parsed_doc.file_id,
                        filename=parsed_doc.filename,
                        page=page,
                        content=child_text,
                        parent_content=cleaned_parent,
                        contextual_text=ctx_text,
                        file_hash=parsed_doc.file_hash,
                        section_path=section_str,
                        page_role=role,
                        chunk_kind=kind,
                    )
                )

        def flush_prose_buffer() -> None:
            """封存当前章节累积的正文缓冲区为 1 个或多个父块。"""
            nonlocal prose_len, prose_page, last_flushed_prose
            if not prose_buf:
                return
            combined = "\n\n".join(prose_buf).strip()
            prose_buf.clear()
            prose_len = 0
            if not combined:
                return

            # 若单段原文或合并块超出父块上限，则按父块目标大小安全切分（保留少量上下文重叠）
            if len(combined) > self.parent_chunk_size:
                parent_pieces = split_text_recursive(
                    combined,
                    chunk_size=self.parent_chunk_size,
                    chunk_overlap=min(100, self.parent_chunk_size // 8),
                )
            else:
                parent_pieces = [combined]

            for piece in parent_pieces:
                emit_parent_and_children(
                    parent_text=piece,
                    page=prose_page,
                    section_str=prose_section,
                    role=prose_role,
                    kind="text",
                )
            if parent_pieces:
                last_flushed_prose = (prose_page, prose_section, parent_pieces[-1][-450:].strip())

        # 遍历所有未被跳过的有效页面（已自动排除 cover / toc / references）
        for page in parsed_doc.indexable_pages():
            elements: list[ParsedElement] = page.elements
            if not elements and page.markdown.strip():
                # 兜底：若页面只有 markdown（例如部分视觉页）无细分元素，按正文处理
                elements = [
                    ParsedElement(
                        kind="text",
                        content=page.markdown.strip(),
                        page=page.page_num,
                        page_role=page.page_role,
                    )
                ]

            for el in elements:
                el_text = el.content.strip()
                if not el_text:
                    continue
                el_section = " > ".join(el.section_path)
                el_role = el.page_role

                # 1. 遇到章节标题：硬切边界！立刻封存上一章节的正文，防止跨章串台
                if el.kind == "heading":
                    flush_prose_buffer()
                    pending_heading = el_text
                    prose_section = el_section
                    prose_role = el_role
                    prose_page = el.page
                    continue

                # 2. 即使没有显式 heading 元素，只要 section_path 或 page_role 变了也要硬切
                if prose_buf and (el_section != prose_section or el_role != prose_role):
                    flush_prose_buffer()

                # 3. 表格：大表父子块分离（子块 ~900-1200 字精准检索 → 父块 ~3200 字返回完整整张表）+ 同页小表前置语境联动
                if el.kind == "table":
                    table_caption = _extract_table_caption_prefix(prose_buf)
                    if pending_heading:
                        clean_h = pending_heading.lstrip("#").strip()
                        if clean_h and clean_h.lower() not in table_caption.lower():
                            table_caption = (
                                f"{clean_h}\n{table_caption}" if table_caption else clean_h
                            )
                        pending_heading = ""

                    # 同页同章节的紧邻短引文（用于小表父块上下文增强；若表前过渡句过短 <180 字则回看同页上一块正文末尾）
                    lead_in_context = ""
                    if self.enable_parent_child and len(el_text) <= 1150:
                        if prose_buf and prose_page == el.page and prose_section == el_section:
                            raw_tail = "\n\n".join(prose_buf).strip()
                            if raw_tail:
                                lead_in_context = raw_tail[-600:].strip()
                        if (
                            len(lead_in_context) < 180
                            and last_flushed_prose[0] == el.page
                            and last_flushed_prose[1] == el_section
                            and last_flushed_prose[2]
                        ):
                            prev_tail = last_flushed_prose[2]
                            merged_lead = (
                                f"{prev_tail}\n\n{lead_in_context}" if lead_in_context else prev_tail
                            )
                            lead_in_context = merged_lead[-650:].strip()

                    prose_len = sum(len(x) + 2 for x in prose_buf)
                    flush_prose_buffer()

                    cap_overhead = (len(table_caption) + 2) if table_caption else 0
                    if self.enable_parent_child:
                        parent_budget = max(600, self.max_table_parent_size - cap_overhead)
                        child_budget = max(
                            400,
                            min(self.max_table_chunk_size, 950) - cap_overhead,
                        )
                        parent_tbl_groups = split_markdown_table_by_rows(
                            el_text,
                            max_chunk_size=parent_budget,
                        )
                        for p_tbl in parent_tbl_groups:
                            full_parent = f"{table_caption}\n{p_tbl}" if table_caption else p_tbl
                            # 仅对单父块小表附加紧邻同页引文到 parent_content，不污染子块原文
                            if len(parent_tbl_groups) == 1 and lead_in_context:
                                parent_with_ctx = f"{lead_in_context}\n\n{full_parent}"
                            else:
                                parent_with_ctx = full_parent

                            if len(full_parent) > self.max_table_chunk_size:
                                raw_children = split_markdown_table_by_rows(
                                    p_tbl,
                                    max_chunk_size=child_budget,
                                )
                                child_list = [
                                    f"{table_caption}\n{rc}" if table_caption else rc
                                    for rc in raw_children
                                ]
                            else:
                                child_list = [full_parent]

                            emit_parent_and_children(
                                parent_text=parent_with_ctx,
                                page=el.page,
                                section_str=el_section,
                                role=el_role,
                                kind="table",
                                explicit_children=child_list,
                            )
                    else:
                        effective_table_budget = max(400, self.max_table_chunk_size - cap_overhead)
                        for tbl_piece in split_markdown_table_by_rows(
                            el_text,
                            max_chunk_size=effective_table_budget,
                        ):
                            full_tbl = f"{table_caption}\n{tbl_piece}" if table_caption else tbl_piece
                            emit_parent_and_children(
                                parent_text=full_tbl,
                                page=el.page,
                                section_str=el_section,
                                role=el_role,
                                kind="table",
                            )
                    continue

                # 4. 图表：独立原子块，绝不切散、不混入无关正文
                if el.kind == "figure":
                    flush_prose_buffer()
                    emit_parent_and_children(
                        parent_text=el_text,
                        page=el.page,
                        section_str=el_section,
                        role=el_role,
                        kind="figure",
                    )
                    continue

                # 5. 脚注：独立建块并保留 `footnote` 类型标签（检索时自动降权，不污染正文）
                if el.kind == "footnote":
                    flush_prose_buffer()
                    emit_parent_and_children(
                        parent_text=el_text,
                        page=el.page,
                        section_str=el_section,
                        role=el_role,
                        kind="footnote",
                    )
                    continue

                # 6. 普通正文：在同一章节内按 `parent_chunk_size` 贪心聚合成完整语义父块
                if not prose_buf:
                    prose_page = el.page
                    prose_section = el_section
                    prose_role = el_role
                    if pending_heading:
                        prose_buf.append(pending_heading)
                        prose_len += len(pending_heading)
                        pending_heading = ""

                # 装不下当前新段落时，先封存已有父块再开新父块
                if prose_buf and prose_len + len(el_text) + 2 > self.parent_chunk_size:
                    flush_prose_buffer()
                    prose_page = el.page
                    prose_section = el_section
                    prose_role = el_role

                prose_buf.append(el_text)
                prose_len += len(el_text) + 2

        # 收尾：把最后一个章节缓冲区里残留的正文落盘
        flush_prose_buffer()
        # 若文档最后仅剩一个孤立标题（罕见边界），也保留下来不丢信息
        if pending_heading and not all_chunks:
            emit_parent_and_children(
                parent_text=pending_heading,
                page=prose_page or 1,
                section_str=prose_section,
                role=prose_role,
                kind="text",
            )

        return all_chunks
