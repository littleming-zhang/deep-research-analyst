"""RAG claim provenance and semantic review regression tests."""

from __future__ import annotations

from typing import Any

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    RAGClaimDraft,
    RAGClaimReview,
    RAGClaimVerificationOutput,
    RAGDistillOutput,
    SubTask,
)
from deep_research.graph.subgraphs.rag_researcher import build_rag_researcher_subgraph
from deep_research.services.evidence_validation import claim_numbers_supported, find_source_quote
from deep_research.services.interfaces import RetrievedChunk, ServiceContainer
from deep_research.services.stubs import StubCodeSandboxService, StubSearchService

SOURCE = "Company A reported revenue of 100 million in 2025. Profit was 12 million."


class _OneChunkRAG:
    def list_sections(self, file_ids: list[str] | None = None) -> list[Any]:
        return []

    def retrieve(self, **kwargs: Any) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="real_c1",
                file_id="doc_A",
                filename="report.pdf",
                page=5,
                section_path="Income Statement",
                content=SOURCE,
                score=0.92,
            )
        ]


class _ClaimLLM:
    def __init__(
        self,
        distilled: RAGDistillOutput,
        verification: RAGClaimVerificationOutput | Exception,
    ) -> None:
        self.distilled = distilled
        self.verification = verification
        self.verifier_calls = 0

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        llm = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                if schema is RAGDistillOutput:
                    return llm.distilled
                if schema is RAGClaimVerificationOutput:
                    llm.verifier_calls += 1
                    if isinstance(llm.verification, Exception):
                        raise llm.verification
                    return llm.verification
                raise AssertionError(f"Unexpected schema: {schema}")

        return _Runner()


def _run_distill(
    claims: list[RAGClaimDraft],
    verification: RAGClaimVerificationOutput | Exception,
) -> tuple[Any, _ClaimLLM]:
    settings = AppSettings()
    settings.rag.enable_query_rewrite = False
    settings.rag.max_retrieval_hops = 1
    llm = _ClaimLLM(
        RAGDistillOutput(
            claims=claims,
            key_findings="UNVERIFIED: Company A profit was 900 million.",
            status="found",
        ),
        verification,
    )
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm,  # type: ignore[arg-type]
        fast_llm=llm,  # type: ignore[arg-type]
        search=StubSearchService(),
        rag=_OneChunkRAG(),  # type: ignore[arg-type]
        sandbox=StubCodeSandboxService(),
    )
    graph = build_rag_researcher_subgraph(services)
    result = graph.invoke(
        {
            "task": SubTask(
                task_id="T1",
                section_title="Financials",
                query="What was Company A revenue in 2025?",
                agent_type="rag",
                target_file_ids=["doc_A"],
            )
        }
    )
    return result["research_notes"][0], llm


def test_quote_match_uses_actual_source_span_and_rejects_changed_numbers() -> None:
    source = "Revenue 100 million\nin 2025."
    match = find_source_quote(source, "Revenue 100 million in 2025.")
    assert match is not None
    assert match[0] == source
    assert find_source_quote(source, "Revenue 200 million in 2025.") is None
    assert find_source_quote("Revenue 1000", "100") is None
    assert not claim_numbers_supported("Revenue 200 million", "Revenue 100 million")
    assert claim_numbers_supported("Ratio 1.5", "Cash 3, liabilities 2", "Ratio 1.5")


def test_only_real_quote_and_independently_supported_claim_reaches_note() -> None:
    true_quote = "Company A reported revenue of 100 million in 2025."
    claims = [
        RAGClaimDraft(
            chunk_id="real_c1",
            claim="Company A 2025 年收入为 100 million",
            evidence_text=true_quote,
        ),
        RAGClaimDraft(
            chunk_id="real_c1",
            claim="Company A 2025 年收入为 200 million",
            evidence_text="Company A reported revenue of 200 million in 2025.",
        ),
        RAGClaimDraft(
            chunk_id="real_c1",
            claim="Company A 2025 年利润为 100 million",
            evidence_text=true_quote,
        ),
        RAGClaimDraft(
            chunk_id="real_c1",
            claim="Company A 2025 年收入为 900 million",
            evidence_text=true_quote,
        ),
        RAGClaimDraft(
            chunk_id="invented_c99",
            claim="Fabricated fact",
            evidence_text=true_quote,
        ),
    ]
    verification = RAGClaimVerificationOutput(
        reviews=[
            RAGClaimReview(claim_index=0, verdict="supported"),
            RAGClaimReview(claim_index=1, verdict="unsupported", reason="Revenue is not profit"),
        ]
    )
    note, llm = _run_distill(claims, verification)

    assert llm.verifier_calls == 1
    assert note.status == "partial"
    assert len(note.grounded_claims) == 1
    assert note.grounded_claims[0].evidence_text == true_quote
    assert note.grounded_claims[0].file_id == "doc_A"
    assert note.grounded_claims[0].page_number == 5
    assert note.raw_quotes == [true_quote]
    assert note.key_findings == "Company A 2025 年收入为 100 million。"
    assert "900" not in note.key_findings


def test_verifier_failure_and_duplicate_reviews_fail_closed() -> None:
    claim = RAGClaimDraft(
        chunk_id="real_c1",
        claim="Company A 2025 年收入为 100 million",
        evidence_text="Company A reported revenue of 100 million in 2025.",
    )
    failed_note, llm = _run_distill([claim], RuntimeError("verifier unavailable"))
    assert llm.verifier_calls == 1
    assert failed_note.status == "error"
    assert failed_note.grounded_claims == []
    assert "100 million" not in failed_note.key_findings

    duplicate_note, _ = _run_distill(
        [claim],
        RAGClaimVerificationOutput(
            reviews=[
                RAGClaimReview(claim_index=0, verdict="supported"),
                RAGClaimReview(claim_index=0, verdict="supported"),
            ]
        ),
    )
    assert duplicate_note.status == "not_found"
    assert duplicate_note.grounded_claims == []
