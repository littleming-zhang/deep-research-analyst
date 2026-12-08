"""Abstract capability interfaces (Protocols) and DI service container.

Services here are completely decoupled from LangGraph so M1 stubs can be
seamlessly swapped for real MCP / Hybrid RAG / Docker Sandbox in M2 without
touching orchestration code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from deep_research.core.config import AppSettings
from deep_research.core.llm import ChatModelProtocol
from deep_research.core.schemas import FileMeta


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    content: str = ""
    score: float = 0.0
    published_date: str = ""
    domain: str = ""
    credibility_tier: str = "standard"  # authoritative | reputable | standard | low
    fetched_full_text: bool = False
    source_query: str = ""


@dataclass(frozen=True)
class FetchedPage:
    """网页正文深度抓取结果（由 WebContentFetcher 返回）。"""

    url: str
    success: bool
    content: str = ""
    title: str = ""
    published_date: str = ""
    extractor: str = ""  # trafilatura | pdf | plain_text | tavily_extract | jina_reader | cache | blocked
    error: str = ""
    outbound_links: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentSummary:
    """文档级轻量名录项（用于两级目录导航第 1 步：先选文档，再看单文档章节目录）。"""

    file_id: str
    filename: str
    title_hint: str
    page_count: int
    chunk_count: int
    top_sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class SectionInfo:
    """多文件章节目录项（用于 Query 改写与软章节路由）。"""

    file_id: str        # 所属文件 ID，例如 "paper_001"
    filename: str       # 文件名，例如 "vln_paper.pdf"
    section_path: str   # 章节面包屑路径，例如 "III. METHOD > B. Temporal Attribution"
    chunk_count: int    # 该章节包含的父块数量（帮助判断该章节体量）
    page_start: int | None = None  # 该章节首次出现的 1-based 页码（可选）


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    filename: str
    page: int | None
    content: str
    score: float = 0.0
    file_id: str = ""        # 来源文件 ID（用于严格证据溯源）
    section_path: str = ""   # 章节面包屑路径，例如 "III. METHOD > B. Temporal Attribution"
    page_role: str = "body"  # 页面角色：body / front_matter / appendix 等
    chunk_kind: str = "text"  # 块类型：text / table / figure / footnote


@dataclass(frozen=True)
class CodeExecutionResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    generated_charts: list[str] = field(default_factory=list)
    execution_ms: float = 0.0
    used_warm_container: bool = False


class SearchService(Protocol):
    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]: ...


class WebContentFetcher(Protocol):
    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]: ...

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]: ...


class RAGService(Protocol):
    def index_files(self, files: list[FileMeta]) -> int: ...

    def delete_files(self, file_ids: list[str]) -> int: ...

    def list_sections(self, file_ids: list[str] | None = None) -> list[SectionInfo]: ...

    def retrieve(
        self,
        query: str,
        file_ids: list[str] | None = None,
        top_k: int = 5,
        section_filter: str | None = None,
        allow_section_backfill: bool = False,
    ) -> list[RetrievedChunk]: ...


class CodeSandboxService(Protocol):
    def execute(
        self,
        code: str,
        input_files: list[str] | dict[str, str] | None = None,
        workdir: str | None = None,
    ) -> CodeExecutionResult: ...


@dataclass
class ServiceContainer:
    """Dependency Injection container passed into build_research_graph()."""

    settings: AppSettings
    strong_llm: ChatModelProtocol
    fast_llm: ChatModelProtocol
    search: SearchService
    rag: RAGService
    sandbox: CodeSandboxService
    web_fetcher: WebContentFetcher | None = None
