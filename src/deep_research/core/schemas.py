"""Domain data contracts (Pydantic schemas) shared across all layers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

FileType = Literal["pdf", "markdown", "csv", "excel", "sqlite", "text"]
AgentType = Literal["web", "rag", "data_analysis"]
EvidenceStatus = Literal["found", "partial", "not_found", "error"]
WorkflowMode = Literal["general", "biz_ops"]
BizPlaybook = Literal["mbr_qbr", "anomaly_diagnosis"]


# ---------------------------------------------------------------------------
# 4 Core State Data Cards
# ---------------------------------------------------------------------------


class FileMeta(BaseModel):
    """Lightweight metadata for an uploaded file (non-LLM preprocessing output)."""

    file_id: str = Field(..., description="Unique identifier, e.g. doc_1, csv_1")
    filename: str
    file_type: FileType
    file_path: str
    schema_preview: str = Field(
        default="",
        description="CSV columns/sample rows or document header/page preview.",
    )


class SubTask(BaseModel):
    """An actionable research or analysis task assigned to a specialist subgraph."""

    task_id: str = Field(..., description="Task identifier, e.g. T1, T2")
    section_title: str = Field(..., description="Target section in the final report")
    query: str = Field(..., description="Specific question or analytical instruction")
    agent_type: AgentType = Field(
        ..., description="Specialist responsible: web | rag | data_analysis"
    )
    target_file_ids: list[str] = Field(
        default_factory=list,
        description="Relevant uploaded file_ids when agent_type is rag or data_analysis",
    )


class CorroboratingSource(BaseModel):
    """A second, independently checked web source for a claim."""

    url: str
    title: str = ""
    evidence_text: str


class GroundedClaim(BaseModel):
    """单条强溯源证据声明：严格分离提炼结论（claim）与原始依据（evidence_text）。

    同时支持私有文档 RAG（file_id/chunk_id/section_path/page_number）、外部联网 Web（url/title/published_date/credibility_tier）
    以及数据分析/经分确定性计算（data_analysis）。
    """

    claim_id: str = Field(
        default="",
        description="单条证据的全局唯一引用编号（如 web_T1_c1、rag_T2_c1、data_T3_c1、biz_scorecard_c1），由系统自动补齐",
    )
    claim: str = Field(
        ...,
        description="严格基于 evidence_text 提炼出的单条结论，严禁擅自补充资料外信息",
    )
    evidence_text: str = Field(
        ...,
        description="原始文档切片或网页正文中的支持性原文片段（逐字摘录，不篡改数字与术语）",
    )
    derived_reasoning: str = Field(
        default="",
        description="可选：基于 evidence_text 原文结构或 Python 沙箱验算得出的显式推导过程（直接事实留空）",
    )
    file_id: str = Field(default="", description="来源文档 file_id（RAG 填充）或网页域名/标识（Web 可选）")
    chunk_id: str = Field(default="", description="来源切片 chunk_id（RAG）或网页片段 ID（Web，如 W1_p1）")
    section_path: str = Field(default="", description="来源章节面包屑路径（RAG）")
    page_number: int | None = Field(default=None, description="来源 1-based 页码（RAG）")
    url: str = Field(default="", description="来源真实网页 URL（Web 由代码严格回填）")
    title: str = Field(default="", description="来源网页标题（Web 由代码严格回填）")
    published_date: str = Field(default="", description="网页发布时间（如可提取）")
    credibility_tier: str = Field(default="", description="来源权威等级：authoritative | reputable | standard | low")
    corroborating_sources: list[CorroboratingSource] = Field(
        default_factory=list, description="已核对真实引文的独立网页佐证（Web）"
    )
    source_query: str = Field(default="", description="召回该证据所使用的查询词")
    relevance_score: float | None = Field(default=None, description="检索/精排相关性得分")


class EvidenceNote(BaseModel):
    """Unified evidence card returned by all specialist agents to the main graph."""

    source_id: str = Field(..., description="Global citation tag, e.g. web_1, doc_1_p14, csv_1")
    task_id: str
    agent_type: AgentType
    source_ref: str = Field(..., description="Original URL, filename+page, or table name")
    key_findings: str = Field(..., description="Concise, compressed findings to control context size")
    raw_quotes: list[str] = Field(
        default_factory=list,
        description="Verbatim source snippets or Python stdout for Critic verification & Faithfulness eval",
    )
    grounded_claims: list[GroundedClaim] = Field(
        default_factory=list,
        description="细粒度强溯源证据列表（分离 claim 与 evidence_text，并附带完整文件/章节/页码/查询词元数据）",
    )
    chart_paths: list[str] = Field(
        default_factory=list,
        description="Generated chart file paths (populated by Data Analyst)",
    )
    generated_code: str = Field(
        default="",
        description="Executed Python analysis code (populated by Data Analyst for auditability)",
    )
    status: EvidenceStatus = "found"

    @model_validator(mode="after")
    def _ensure_claim_ids(self) -> EvidenceNote:
        seen: set[str] = set()
        for idx, gc in enumerate(self.grounded_claims, start=1):
            cid = (gc.claim_id or "").strip()
            if not cid or cid in seen:
                cid = f"{self.source_id}_c{idx}"
                while cid in seen:
                    idx += 1
                    cid = f"{self.source_id}_c{idx}"
                gc.claim_id = cid
            seen.add(cid)
        return self


class SentenceVerificationItem(BaseModel):
    """单句两级核验结果（供 Verifier 修订反馈与前端正文高亮标注使用）。"""

    sentence_id: str = Field(..., description="句子编号，如 S1, S2")
    sentence: str = Field(..., description="待核验的报告正文句子")
    cited_ids: list[str] = Field(default_factory=list, description="该句引用的 source_id / claim_id 列表")
    verdict: Literal["supported", "exaggerated_or_contradicted", "unsupported", "uncited_fact"] = "supported"
    severity: Literal["ok", "warning", "error"] = "ok"
    reason: str = Field(default="", description="判定依据或发现的偏差说明")
    suggested_fix: str = Field(default="", description="建议修改方向")


class SentenceVerificationBatchOutput(BaseModel):
    """fast_llm 批量逐句语义核验输出。"""

    items: list[SentenceVerificationItem] = Field(default_factory=list)


class CriticReview(BaseModel):
    """Structured audit report produced by the Critic / Fact-Checker node."""

    passed: bool = Field(..., description="Whether evidence is sufficient to write the final report")
    coverage_score: int = Field(..., ge=1, le=5, description="Outline coverage score (1-5)")
    faithfulness_issues: list[str] = Field(
        default_factory=list,
        description="Unsupported claims or cross-source contradictions detected",
    )
    missing_tasks: list[SubTask] = Field(
        default_factory=list,
        description="Targeted follow-up tasks to fill gaps if passed is False",
    )


# ---------------------------------------------------------------------------
# Structured Output Schemas for LLM Nodes
# ---------------------------------------------------------------------------


class ClarificationDecision(BaseModel):
    """Output of the Clarifier node deciding whether to ask user follow-up questions."""

    needs_clarification: bool = Field(
        ..., description="True only if the request is too broad or ambiguous to plan reliably"
    )
    questions: list[str] = Field(
        default_factory=list,
        description="At most 2-3 focused clarifying questions when needs_clarification is True",
    )
    clarified_query: str = Field(
        ..., description="Clear, actionable research objective ready for the Planner"
    )


class OutlineSection(BaseModel):
    """结构化报告大纲章节：支持标题、写作要点、段落要求与局部重规划锁定。"""

    section_id: str = Field(default="", description="章节唯一 ID，如 S1, S2")
    title: str = Field(..., description="章节标题")
    key_points: list[str] = Field(
        default_factory=list,
        description="本章节需要覆盖的核心论点、指标或分析要点（2~5 条）",
    )
    writing_requirements: str = Field(
        default="",
        description="可选：用户或规划师指定的写作风格、颗粒度、图表或口径要求",
    )
    locked: bool = Field(
        default=False,
        description="局部重规划时是否锁定本章节不被 AI 修改",
    )

    @field_validator("key_points", mode="before")
    @classmethod
    def _coerce_key_points(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [line.strip(" -•·\t") for line in value.splitlines() if line.strip()]
        return [str(v).strip() for v in value if str(v).strip()]


class ResearchPlanOutput(BaseModel):
    """Output of the Planner node containing report outline (flat + structured) and executable sub-tasks."""

    report_outline: list[str] = Field(
        default_factory=list, description="Ordered list of section titles for the final report"
    )
    outline_sections: list[OutlineSection] = Field(
        default_factory=list,
        description="Structured sections with title, key_points, and writing_requirements",
    )
    tasks: list[SubTask] = Field(
        ..., description="Concrete sub-tasks routed to web, rag, or data_analysis specialists"
    )

    @model_validator(mode="after")
    def _sync_outline(self) -> ResearchPlanOutput:
        if self.outline_sections:
            seen: set[str] = set()
            for idx, sec in enumerate(self.outline_sections, start=1):
                sid = (sec.section_id or "").strip()
                if not sid or sid in seen:
                    sid = f"S{idx}"
                sec.section_id = sid
                sec.title = sec.title.strip()
                seen.add(sid)
            self.report_outline = [s.title for s in self.outline_sections if s.title]
        elif self.report_outline:
            self.report_outline = [str(t).strip() for t in self.report_outline if str(t).strip()]
            self.outline_sections = [
                OutlineSection(section_id=f"S{idx}", title=title)
                for idx, title in enumerate(self.report_outline, start=1)
            ]
        return self


WebTimeRange = Literal["day", "week", "month", "year"]
WebTopic = Literal["general", "news"]
WebQueryIntent = Literal["overview", "metrics", "official", "news", "verification"]


class QueryRewriteOutput(BaseModel):
    """Legacy Web query rewrite output (kept for backward compatibility)."""

    queries: list[str] = Field(
        ...,
        description="2-3 concise, high-precision web search queries (Chinese and/or English)",
    )


class WebSubQuery(BaseModel):
    """单条结构化联网搜索子查询（支持时效过滤、新闻通道与查询意图标记）。"""

    query: str = Field(..., description="3~12 词精准搜索词（涉及国际技术/企业建议提供英文）")
    time_range: WebTimeRange | None = Field(
        default=None,
        description="可选时效范围：day | week | month | year；无明确时效要求时填 null",
    )
    topic: WebTopic = Field(
        default="general",
        description="搜索通道：general（通用技术/研报/官网）或 news（突发/近期新闻动态）",
    )
    intent: WebQueryIntent = Field(
        default="overview",
        description="查询意图：overview | metrics | official | news | verification",
    )

    @field_validator("time_range", mode="before")
    @classmethod
    def _coerce_time_range(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            v = value.strip().lower()
            if not v or v in {"none", "null", "all", "any"}:
                return None
            if v in {"day", "week", "month", "year"}:
                return v
            return None
        return None

    @field_validator("topic", mode="before")
    @classmethod
    def _coerce_topic(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() == "news":
            return "news"
        return "general"

    @field_validator("intent", mode="before")
    @classmethod
    def _coerce_intent(cls, value: Any) -> Any:
        valid = {"overview", "metrics", "official", "news", "verification"}
        if isinstance(value, str) and value.strip().lower() in valid:
            return value.strip().lower()
        return "overview"


class WebQueryPlanOutput(BaseModel):
    """Web 首轮结构化搜索规划输出（双语 + 时效 + 多视角互补）。"""

    sub_queries: list[WebSubQuery] = Field(
        ...,
        description="2~3 条互补视角的高精准联网搜索子查询",
    )
    reasoning: str = Field(default="", description="简短说明搜索词拆解与时效/语言策略")


class WebEvidenceCheckOutput(BaseModel):
    """Web 迭代多跳证据自检输出：检查覆盖度、数据缺口与跨来源矛盾。"""

    is_sufficient: bool = Field(
        ...,
        description="当前收集到的网页正文/摘要证据是否足以客观、完整地回答该子任务",
    )
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="若不充分，列出缺失的关键数据、官方口径或待追查的新发现实体",
    )
    contradictions: list[str] = Field(
        default_factory=list,
        description="若不同网页之间存在数据或事实冲突，在此明确列出以便定向核实",
    )
    followup_queries: list[WebSubQuery] = Field(
        default_factory=list,
        description="1~2 条针对缺口或矛盾的新追查查询（不得重复已执行查询）",
    )

    @field_validator("missing_aspects", "contradictions", "followup_queries", mode="before")
    @classmethod
    def _coerce_none_list(cls, value: Any) -> Any:
        return [] if value is None else value


class WebClaimDraft(BaseModel):
    """Web Distill 节点要求 LLM 输出的单条证据草稿（真实 URL/标题/发布时间由代码按 doc_id 回填）。"""

    claim: str = Field(
        ...,
        description="严格基于 evidence_text 提炼的一条客观结论，禁止脑补网页未提及的数据",
    )
    evidence_text: str = Field(
        ...,
        description="从对应 doc_id 网页正文或摘要中摘录的支持性原文句子/数据片段",
    )
    doc_id: str = Field(
        ...,
        description="必须精确引用输入上下文中给出的真实 doc_id（如 W1、W2），严禁编造或手写 URL",
    )


class WebDistillOutput(BaseModel):
    """Web Distill 节点的结构化强溯源提炼输出。"""

    claims: list[WebClaimDraft] = Field(
        default_factory=list,
        description="逐条分离的结论与原文依据列表；若无有效依据则留空",
    )
    key_findings: str = Field(
        ...,
        description="严格汇总上述 claims 形成的精炼总结，如有跨来源数据冲突需如实标注",
    )
    status: EvidenceStatus = "found"


class WebCorroboratingEvidence(BaseModel):
    """An exact supporting quote from an independent web result."""

    doc_id: str = Field(..., description="Existing doc_id of the corroborating web result")
    evidence_text: str = Field(..., description="Verbatim supporting quote from that result")


class WebClaimReview(BaseModel):
    """Claim-level source reliability decision after web distillation."""

    claim_index: int = Field(..., description="Zero-based index of the candidate claim")
    verdict: Literal["supported", "attributed", "needs_corroboration", "unsupported", "uncertain"]
    source_role: Literal["primary", "independent", "self_report", "secondary", "unknown"] = (
        "unknown"
    )
    corroborations: list[WebCorroboratingEvidence] = Field(default_factory=list)
    verification_query: str = Field(
        default="", description="Targeted search query if independent corroboration is needed"
    )
    reason: str = Field(default="", description="Brief evidence-based reason for the decision")


class WebClaimVerificationOutput(BaseModel):
    """One independent review for each deterministically grounded web claim."""

    reviews: list[WebClaimReview] = Field(default_factory=list)


class RAGSubQuery(BaseModel):
    """单条 RAG 改写/扩展子查询（统一在全部授权文件上检索，支持可选软章节路由）。"""

    query: str = Field(..., description="改写后的高召回检索词（中英双语/展开术语缩写）")
    target_file_ids: list[str] = Field(
        default_factory=list,
        description="保留兼容字段：留空 [] 即可，系统会统一在用户提供的全部授权文件范围内执行检索",
    )
    section_filter: str | None = Field(
        default=None,
        description="可选：优先检索的章节关键词（仅当目录中明确存在对应章节时填写，不确定请留 None）",
    )

    @field_validator("target_file_ids", mode="before")
    @classmethod
    def _coerce_target_file_ids(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            stripped = value.strip()
            return [stripped] if stripped else []
        return value


class RAGSectionReadRequest(BaseModel):
    """定向精读请求：按章节名或页码范围连续读取目标文档原文（弥补 Top-K 碎片遗漏）。"""

    file_id: str = Field(..., description="目标文档的真实 file_id")
    section_filter: str | None = Field(
        default=None,
        description="要连续精读的章节关键词（须来自目录清单，如 'Item 3. Legal Proceedings' 或 'Segment'）",
    )
    start_page: int | None = Field(
        default=None,
        description="可选：连续精读起始页码（1-based）；若已指定明确章节可留 null",
    )
    end_page: int | None = Field(
        default=None,
        description="可选：连续精读结束页码（1-based，单次最多跨 4 页）",
    )

    @field_validator("section_filter", mode="before")
    @classmethod
    def _coerce_section_filter(cls, value: Any) -> Any:
        if value is None:
            return None
        s = str(value).strip()
        return None if (not s or s.lower() in {"none", "null"}) else s


class RAGQueryRewriteOutput(BaseModel):
    """RAG 首轮查询改写与多 Query 扩展输出。"""

    sub_queries: list[RAGSubQuery] = Field(
        ...,
        description="1~3 条互补角度的精准子查询（直接改写 + 多 Query 扩展）",
    )
    reasoning: str = Field(default="", description="简短说明术语改写与章节路由依据")


class RAGEvidenceCheckOutput(BaseModel):
    """RAG 迭代多跳证据自检输出：评估首轮证据是否充分，若缺口存在则生成追查 Query 与定向精读请求。"""

    is_sufficient: bool = Field(
        ...,
        description="当前已召回证据是否足以客观、完整地回答该子任务",
    )
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="若不充分，明确列出尚未回答的问题缺口或待追查的新发现实体/指标",
    )
    followup_queries: list[RAGSubQuery] = Field(
        default_factory=list,
        description="1~2 条针对缺口的新追查 Query（可结合 Step-back 放宽视角；通常应放开 section_filter=None）",
    )
    section_reads: list[RAGSectionReadRequest] = Field(
        default_factory=list,
        description="可选：最多 2 个定向精读请求（按目录跳章或展开相邻页码，适合权威短条款、附注表或分散多页线索）",
    )
    needs_calculation: bool = Field(
        default=False,
        description="若已召回原始数据表但文档未直接给出最终计算指标，设为 true 并提供 calculation_code 交由 Python 沙箱验算",
    )
    calculation_code: str | None = Field(
        default=None,
        description="可选：仅当 needs_calculation=true 时编写极简自包含 Python 代码，用 print() 输出精确计算过程与结果（输入数字须 100% 来自上方原文）",
    )
    requires_inference: bool = Field(
        default=False,
        description="若已查到目标核心主表或法定条款，确认原文未直接表态但可基于原文结构合理推导（如金融企业无毛利率），设为 true",
    )

    @field_validator("missing_aspects", "followup_queries", "section_reads", mode="before")
    @classmethod
    def _coerce_none_list(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("calculation_code", mode="before")
    @classmethod
    def _coerce_calc_code(cls, value: Any) -> Any:
        if value is None:
            return None
        s = str(value).strip()
        return None if (not s or s.lower() in {"none", "null"}) else s


class RAGClaimDraft(BaseModel):
    """Distill 节点要求 LLM 输出的单条证据草稿（元数据由代码按 chunk_id 严格回填防幻觉）。"""

    claim: str = Field(
        ...,
        description="严格基于 evidence_text（以及可选的显式推导/Python 验算）提炼的一条结论，禁止脑补资料外事实",
    )
    evidence_text: str = Field(
        ...,
        description="从对应 chunk_id 原文中原封不动复制的支持性句子/数据片段（严禁掺杂推导文字）",
    )
    derived_reasoning: str = Field(
        default="",
        description="可选：若结论需结合原文结构或 Python 验算做显式推导，在此分步写明推导过程；直接事实留空",
    )
    chunk_id: str = Field(
        ...,
        description="必须精确引用输入上下文中给出的真实 chunk_id，严禁编造",
    )

    @field_validator("derived_reasoning", mode="before")
    @classmethod
    def _coerce_derived_reasoning(cls, value: Any) -> Any:
        return "" if value is None else str(value).strip()


class RAGDistillOutput(BaseModel):
    """RAG Distill 节点的结构化提炼输出（严格分离 claim 与 evidence_text）。"""

    claims: list[RAGClaimDraft] = Field(
        default_factory=list,
        description="逐条分离的结论与原文依据列表；若召回切片无法回答问题则留空",
    )
    key_findings: str = Field(
        ...,
        description="严格汇总上述 claims 形成的精炼总结，不得引入任何 claims 之外的新事实",
    )
    status: EvidenceStatus = "found"


class RAGClaimReview(BaseModel):
    """Independent review of one RAG claim against its verified source quote."""

    claim_index: int = Field(..., description="Zero-based index of the candidate claim")
    verdict: Literal["supported", "unsupported", "uncertain"] = Field(
        ..., description="Only supported claims may enter the report evidence pool"
    )
    reason: str = Field(default="", description="Brief reason for the verdict")


class RAGClaimVerificationOutput(BaseModel):
    """Batch review result for all deterministically validated RAG claims."""

    reviews: list[RAGClaimReview] = Field(
        default_factory=list,
        description="One review for every candidate claim_index; missing claims are rejected",
    )


class SpecialistFindingOutput(BaseModel):
    """Structured distillation output for Web/RAG specialists."""

    key_findings: str = Field(..., description="Concise factual synthesis answering the sub-task")
    raw_quotes: list[str] = Field(
        default_factory=list,
        description="Direct short quotes or numerical facts copied from retrieved sources",
    )
    status: EvidenceStatus = "found"


class CodeGenOutput(BaseModel):
    """Output of the Data Analyst code generation / repair step."""

    reasoning: str = Field(..., description="Brief plan for the data calculation or bug fix")
    python_code: str = Field(..., description="Executable Python script using standard/pandas libs")
