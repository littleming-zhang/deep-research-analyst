"""Web claim reliability and bounded corroboration search tests."""

from __future__ import annotations

import re
from typing import Any

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    SubTask,
    WebClaimDraft,
    WebClaimReview,
    WebClaimVerificationOutput,
    WebCorroboratingEvidence,
    WebDistillOutput,
    WebEvidenceCheckOutput,
    WebQueryPlanOutput,
    WebSubQuery,
)
from deep_research.graph.subgraphs.web_researcher import build_web_researcher_subgraph
from deep_research.services.interfaces import SearchResult, ServiceContainer
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService


def _result(url: str, content: str) -> SearchResult:
    return SearchResult(
        title=url,
        url=url,
        snippet=content,
        content=content,
        score=0.9,
        published_date="2025-05-01",
        fetched_full_text=True,
    )


def _doc_id_for_domain(message: str, domain: str) -> str:
    match = re.search(rf"\[doc_id=(W\d+)[^\n]*域名={re.escape(domain)}\b", message)
    assert match is not None
    return match.group(1)


class _Search:
    def __init__(self, batches: list[list[SearchResult]]) -> None:
        self.batches = batches
        self.queries: list[str] = []

    def search(self, query: str, **kwargs: Any) -> list[SearchResult]:
        self.queries.append(query)
        return self.batches[min(len(self.queries) - 1, len(self.batches) - 1)]


class _LLM:
    def __init__(self, distill_fn: Any, verify_fn: Any) -> None:
        self.distill_fn = distill_fn
        self.verify_fn = verify_fn
        self.distill_calls = 0
        self.verify_calls = 0

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        llm = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                user_message = messages[-1][1]
                if schema is WebQueryPlanOutput:
                    return WebQueryPlanOutput(sub_queries=[WebSubQuery(query="market share 2025")])
                if schema is WebEvidenceCheckOutput:
                    return WebEvidenceCheckOutput(is_sufficient=True)
                if schema is WebDistillOutput:
                    llm.distill_calls += 1
                    return llm.distill_fn(user_message, llm.distill_calls)
                if schema is WebClaimVerificationOutput:
                    llm.verify_calls += 1
                    return llm.verify_fn(user_message, llm.verify_calls)
                raise AssertionError(f"Unexpected schema: {schema}")

        return _Runner()


def _run(
    batches: list[list[SearchResult]],
    distill_fn: Any,
    verify_fn: Any,
    *,
    max_hops: int = 1,
) -> tuple[Any, _Search, _LLM]:
    settings = AppSettings()
    settings.search.max_search_hops = max_hops
    settings.search.enable_deep_fetch = False
    settings.search.enable_content_dedup = False
    search = _Search(batches)
    llm = _LLM(distill_fn, verify_fn)
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm,  # type: ignore[arg-type]
        fast_llm=llm,  # type: ignore[arg-type]
        search=search,  # type: ignore[arg-type]
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )
    graph = build_web_researcher_subgraph(services)
    result = graph.invoke(
        {
            "task": SubTask(
                task_id="T_WEB",
                section_title="Market",
                query="What was Company A's market share in 2025?",
                agent_type="web",
            )
        }
    )
    return result["research_notes"][0], search, llm


def test_web_quote_number_and_semantic_checks_keep_only_verified_claim() -> None:
    source = "Official survey: Company A held 30% market share in 2025."

    def distill(message: str, call: int) -> WebDistillOutput:
        did = _doc_id_for_domain(message, "agency.gov")
        return WebDistillOutput(
            claims=[
                WebClaimDraft(
                    doc_id=did,
                    claim="Company A 2025 年市场份额为 30%",
                    evidence_text=source,
                ),
                WebClaimDraft(
                    doc_id=did,
                    claim="Company A 2025 年市场份额为 90%",
                    evidence_text="Official survey: Company A held 90% market share in 2025.",
                ),
                WebClaimDraft(
                    doc_id=did,
                    claim="Company A 2025 年利润率为 30%",
                    evidence_text=source,
                ),
                WebClaimDraft(
                    doc_id="W99",
                    claim="Fabricated claim",
                    evidence_text=source,
                ),
            ],
            key_findings="UNVERIFIED: market share was 90% and profit margin was 30%.",
            status="found",
        )

    def verify(message: str, call: int) -> WebClaimVerificationOutput:
        return WebClaimVerificationOutput(
            reviews=[
                WebClaimReview(claim_index=0, verdict="supported", source_role="primary"),
                WebClaimReview(claim_index=1, verdict="unsupported", reason="Share is not margin"),
            ]
        )

    note, _, llm = _run([[_result("https://agency.gov/report", source)]], distill, verify)
    assert llm.verify_calls == 1
    assert note.status == "partial"
    assert len(note.grounded_claims) == 1
    assert note.grounded_claims[0].evidence_text == source
    assert note.grounded_claims[0].url == "https://agency.gov/report"
    assert note.key_findings == "Company A 2025 年市场份额为 30%。"
    assert "90%" not in note.key_findings


def test_low_confidence_claim_triggers_search_and_accepts_real_independent_quote() -> None:
    claim_quote = "Company A's market share was 70% in 2025."
    blog = _result("https://blog.example.com/market", claim_quote)
    official = _result("https://agency.gov/market", "Official survey: Company A's market share was 70% in 2025.")

    def distill(message: str, call: int) -> WebDistillOutput:
        blog_id = _doc_id_for_domain(message, "blog.example.com")
        return WebDistillOutput(
            claims=[
                WebClaimDraft(
                    doc_id=blog_id,
                    claim="Company A 2025 年市场份额为 70%",
                    evidence_text=claim_quote,
                )
            ],
            key_findings="Company A 2025 年市场份额为 70%",
        )

    def verify(message: str, call: int) -> WebClaimVerificationOutput:
        if call == 1:
            return WebClaimVerificationOutput(
                reviews=[
                    WebClaimReview(
                        claim_index=0,
                        verdict="needs_corroboration",
                        source_role="secondary",
                        verification_query="official Company A market share 2025",
                    )
                ]
            )
        official_id = _doc_id_for_domain(message, "agency.gov")
        return WebClaimVerificationOutput(
            reviews=[
                WebClaimReview(
                    claim_index=0,
                    verdict="supported",
                    source_role="secondary",
                    corroborations=[
                        WebCorroboratingEvidence(
                            doc_id=official_id,
                            evidence_text="Company A's market share was 70% in 2025.",
                        )
                    ],
                )
            ]
        )

    note, search, llm = _run([[blog], [official]], distill, verify, max_hops=2)
    assert search.queries == ["market share 2025", "official Company A market share 2025"]
    assert llm.distill_calls == 2
    assert llm.verify_calls == 2
    assert note.status == "found"
    assert note.grounded_claims[0].claim == "Company A 2025 年市场份额为 70%"
    corroboration = note.grounded_claims[0].corroborating_sources
    assert len(corroboration) == 1
    assert corroboration[0].url == "https://agency.gov/market"
    assert corroboration[0].evidence_text == "Company A's market share was 70% in 2025."
    assert "https://agency.gov/market" in note.source_ref


def test_same_site_corroboration_is_only_attributed_and_verifier_failure_is_closed() -> None:
    quote = "Company A's market share was 70% in 2025."
    first = _result("https://blog.example.com/market", quote)
    sibling = _result("https://news.example.com/market", "Report says market share was 70% in 2025.")

    def distill(message: str, call: int) -> WebDistillOutput:
        did = _doc_id_for_domain(message, "blog.example.com")
        return WebDistillOutput(
            claims=[WebClaimDraft(doc_id=did, claim="Company A 2025 年市场份额为 70%", evidence_text=quote)],
            key_findings="Unverified claim",
        )

    def same_site_review(message: str, call: int) -> WebClaimVerificationOutput:
        sibling_id = _doc_id_for_domain(message, "news.example.com")
        return WebClaimVerificationOutput(
            reviews=[
                WebClaimReview(
                    claim_index=0,
                    verdict="supported",
                    source_role="secondary",
                    corroborations=[
                        WebCorroboratingEvidence(
                            doc_id=sibling_id,
                            evidence_text="Report says market share was 70% in 2025.",
                        )
                    ],
                )
            ]
        )

    note, _, _ = _run([[first, sibling]], distill, same_site_review)
    assert note.status == "partial"
    assert note.grounded_claims[0].claim.startswith("据 blog.example.com 所述，")

    official = _result("https://agency.gov/market", "Official survey found a 30% share in 2025.")

    def invented_corroboration(message: str, call: int) -> WebClaimVerificationOutput:
        official_id = _doc_id_for_domain(message, "agency.gov")
        return WebClaimVerificationOutput(
            reviews=[
                WebClaimReview(
                    claim_index=0,
                    verdict="supported",
                    source_role="secondary",
                    corroborations=[
                        WebCorroboratingEvidence(
                            doc_id=official_id,
                            evidence_text="Official survey found a 70% share in 2025.",
                        )
                    ],
                )
            ]
        )

    invented_note, _, _ = _run([[first, official]], distill, invented_corroboration)
    assert invented_note.status == "partial"
    assert invented_note.grounded_claims[0].claim.startswith("据 blog.example.com 所述，")

    def failed_review(message: str, call: int) -> WebClaimVerificationOutput:
        raise RuntimeError("review unavailable")

    failed_note, _, _ = _run([[first]], distill, failed_review)
    assert failed_note.status == "error"
    assert failed_note.grounded_claims == []
    assert "70%" not in failed_note.key_findings


def test_search_snippet_alone_cannot_be_promoted_to_verified_fact() -> None:
    quote = "Company A's market share was 70% in 2025."
    snippet_only = SearchResult(
        title="Unverified blog",
        url="https://blog.example.com/claim",
        snippet=quote,
        content="",
        score=0.9,
        fetched_full_text=False,
    )

    def distill(message: str, call: int) -> WebDistillOutput:
        did = _doc_id_for_domain(message, "blog.example.com")
        return WebDistillOutput(
            claims=[WebClaimDraft(doc_id=did, claim="Company A 2025 年市场份额为 70%", evidence_text=quote)],
            key_findings="Unverified blog claim",
        )

    def overconfident_review(message: str, call: int) -> WebClaimVerificationOutput:
        return WebClaimVerificationOutput(
            reviews=[WebClaimReview(claim_index=0, verdict="supported", source_role="primary")]
        )

    note, _, _ = _run([[snippet_only]], distill, overconfident_review)
    assert note.status == "not_found"
    assert note.grounded_claims == []
    assert "70%" not in note.key_findings
