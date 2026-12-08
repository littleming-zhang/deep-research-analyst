"""M1 lightweight stub services for unit/smoke testing and incremental upgrades."""

from __future__ import annotations

from deep_research.core.schemas import FileMeta
from deep_research.services.interfaces import (
    CodeExecutionResult,
    FetchedPage,
    RetrievedChunk,
    SearchResult,
    SectionInfo,
)


class StubSearchService:
    """Deterministic placeholder web search service."""

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        return [
            SearchResult(
                title=f"[M1 Stub] 公开资料：{query[:40]}",
                url="https://example.com/research/stub-source-1",
                snippet=f"关于「{query}」的占位公开检索结果（M2 将替换为真实联网/MCP 搜索）。",
                content=(
                    f"模拟网页正文：针对「{query}」，当前为 M1 架构骨架验证阶段。"
                    "该占位数据用于验证 Web Research 子图压缩、EvidenceNote 汇聚与引用溯源链路。"
                ),
                score=0.85,
                published_date="2025-05-01",
                domain="example.com",
                credibility_tier="standard",
                source_query=query,
            )
        ][:max_results]


class StubWebFetcherService:
    """Deterministic placeholder web content fetcher for zero-cost smoke tests."""

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        return {
            u: FetchedPage(
                url=u,
                success=True,
                content=(
                    f"模拟抓取的完整网页正文（{u}）：包含详尽的技术参数、行业基准测试数据与最新进展说明，"
                    "用于验证深度抓取、在线选段与强溯源提炼链路。"
                ),
                published_date="2025-05-01",
                extractor="stub",
            )
            for u in urls
        }

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        return [page_text[:chunk_size]] if page_text else []


class StubRAGService:
    """Deterministic placeholder RAG retriever."""

    def index_files(self, files: list[FileMeta]) -> int:
        return 0

    def delete_files(self, file_ids: list[str]) -> int:
        return 0

    def is_file_indexed(self, file_id: str) -> bool:
        return False

    def list_sections(self, file_ids: list[str] | None = None) -> list[SectionInfo]:
        target = file_ids[0] if file_ids else "doc_1"
        return [
            SectionInfo(
                file_id=target,
                filename=f"{target}.pdf",
                section_path="1. Overview",
                chunk_count=1,
            )
        ]

    def retrieve(
        self,
        query: str,
        file_ids: list[str] | None = None,
        top_k: int = 5,
        section_filter: str | None = None,
        allow_section_backfill: bool = False,
    ) -> list[RetrievedChunk]:
        target = file_ids[0] if file_ids else "doc_1"
        return [
            RetrievedChunk(
                chunk_id=f"{target}_p1",
                file_id=target,
                filename=f"{target}.pdf",
                page=1,
                section_path="1. Overview",
                content=(
                    f"[M1 Stub RAG 切片] 针对「{query}」从文档 {target} 第 1 页检索到的占位原文。"
                    "M2 阶段将升级为 BM25 + 向量混合检索与 Rerank 重排。"
                ),
                score=0.92,
            )
        ][:top_k]


class StubCodeSandboxService:
    """Deterministic placeholder sandbox for zero-cost smoke tests."""

    def execute(
        self,
        code: str,
        input_files: list[str] | dict[str, str] | None = None,
        workdir: str | None = None,
    ) -> CodeExecutionResult:
        return CodeExecutionResult(
            success=True,
            stdout="[M1 Stub Sandbox] Script validated and executed cleanly. metric_summary=100.0",
            stderr="",
            generated_charts=[],
        )
