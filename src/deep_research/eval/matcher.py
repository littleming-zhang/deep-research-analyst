"""Chunk-agnostic evidence matcher & deduplicated first-hit attribution.

Decouples RAG evaluation ground truth from chunk IDs so parsing and chunking strategies
(e.g., flat 500-char vs structure-aware vs parent-child) are evaluated on an equal footing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from deep_research.eval.schemas import GoldEvidence
from deep_research.services.interfaces import RetrievedChunk

_WS_RE = re.compile(r"\s+")
_MD_DECOR_RE = re.compile(r"[|*`#>\[\]_~]+")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+(?:-[a-z0-9]+)*")
_CURRENCY_NUM_RE = re.compile(r"\$\s+(\d)")


def normalize_for_match(text: str) -> str:
    """Normalize whitespace, markdown table pipes, and currency spacing for robust matching."""
    cleaned = _CURRENCY_NUM_RE.sub(r"$\1", text)
    cleaned = _MD_DECOR_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip().lower()


def tokenize_for_match(text: str) -> list[str]:
    """Mixed Chinese-character + English-word/code tokenizer for overlap scoring."""
    return _TOKEN_RE.findall(normalize_for_match(text))


@dataclass(frozen=True)
class EvidenceMatchDetail:
    """Match diagnostics for one (RetrievedChunk, GoldEvidence) check."""

    matched: bool
    reason: str
    token_coverage: float
    fact_coverage: float


@dataclass(frozen=True)
class RankAttribution:
    """Deduplicated attribution result at one rank position in a retrieved list."""

    rank: int                              # 1-based rank
    chunk_id: str
    file_id: str
    page: int | None
    score: float
    char_count: int
    newly_matched_ids: tuple[str, ...]        # Gold evidence IDs claimed for the FIRST time here
    newly_matched_relevances: tuple[int, ...] # Graded relevance per newly matched evidence (desc)
    duplicate_matched_ids: tuple[str, ...]    # Gold evidence IDs matched here but already claimed earlier
    rank_relevance: int                       # Max relevance of newly_matched_ids (0 if none)


@dataclass(frozen=True)
class QueryAttribution:
    """Complete attribution trace for one query's ranked retrieval results."""

    ranks: list[RankAttribution] = field(default_factory=list)
    total_gold: int = 0
    gold_relevances: tuple[int, ...] = ()  # All gold evidence relevance scores for IDCG


class EvidenceMatcher:
    """Deterministic, chunk-agnostic matcher between a RetrievedChunk and a GoldEvidence."""

    def __init__(
        self,
        page_tolerance: int = 1,
        token_cov_balanced: float = 0.55,
        fact_cov_balanced: float = 0.60,
        token_cov_high: float = 0.72,
        fact_cov_table: float = 0.80,
        token_cov_table_min: float = 0.35,
    ) -> None:
        self.page_tolerance = max(0, page_tolerance)
        self.token_cov_balanced = token_cov_balanced
        self.fact_cov_balanced = fact_cov_balanced
        self.token_cov_high = token_cov_high
        self.fact_cov_table = fact_cov_table
        self.token_cov_table_min = token_cov_table_min

    @staticmethod
    def _file_matches(chunk: RetrievedChunk, evidence: GoldEvidence) -> bool:
        if evidence.file_id and chunk.file_id:
            return chunk.file_id == evidence.file_id
        if evidence.filename and chunk.filename:
            return chunk.filename.lower() == evidence.filename.lower()
        return True

    def _page_matches(self, chunk: RetrievedChunk, evidence: GoldEvidence) -> bool:
        if not evidence.page_range or chunk.page is None:
            return True
        p_start = evidence.page_range[0]
        p_end = evidence.page_range[-1]
        return (p_start - self.page_tolerance) <= chunk.page <= (p_end + self.page_tolerance)

    @staticmethod
    def _fact_in_chunk(fact: str, chunk_norm: str, chunk_compact: str) -> bool:
        fn = normalize_for_match(fact)
        if not fn:
            return True
        if fn in chunk_norm:
            return True
        # Handle currency/comma differences (e.g. "$4,835" vs "4,835" or "4835")
        bare = fn.lstrip("$").strip()
        if len(bare) >= 2 and bare in chunk_norm:
            return True
        compact_fact = fn.replace(" ", "").replace("$", "")
        return len(compact_fact) >= 3 and compact_fact in chunk_compact

    def match(self, chunk: RetrievedChunk, evidence: GoldEvidence) -> EvidenceMatchDetail:
        """Evaluate whether `chunk` satisfies `evidence`."""
        if not self._file_matches(chunk, evidence):
            return EvidenceMatchDetail(False, "file_mismatch", 0.0, 0.0)
        if not self._page_matches(chunk, evidence):
            return EvidenceMatchDetail(False, "page_out_of_window", 0.0, 0.0)

        chunk_norm = normalize_for_match(chunk.content)
        ev_norm = normalize_for_match(evidence.evidence_text)
        if not chunk_norm or not ev_norm:
            return EvidenceMatchDetail(False, "empty_text", 0.0, 0.0)

        # Compute key_facts coverage
        chunk_compact = chunk_norm.replace(" ", "").replace("$", "")
        if evidence.key_facts:
            hits = sum(
                1 for kf in evidence.key_facts if self._fact_in_chunk(kf, chunk_norm, chunk_compact)
            )
            fact_cov = hits / len(evidence.key_facts)
        else:
            fact_cov = 1.0

        # 1. Exact normalized excerpt containment
        if ev_norm in chunk_norm:
            return EvidenceMatchDetail(True, "exact_substring", 1.0, fact_cov)

        # 2. Long prefix/core slice containment (handles chunk boundary truncation)
        core_slice = ev_norm[:120].strip()
        if len(core_slice) >= 45 and core_slice in chunk_norm and fact_cov >= 0.5:
            return EvidenceMatchDetail(True, "core_slice", 0.9, fact_cov)

        # 3. Token coverage
        ev_tokens = set(tokenize_for_match(ev_norm))
        if not ev_tokens:
            return EvidenceMatchDetail(False, "no_tokens", 0.0, fact_cov)
        ch_tokens = set(tokenize_for_match(chunk_norm))
        token_cov = len(ev_tokens & ch_tokens) / len(ev_tokens)

        # Balanced token + key_facts verification
        if token_cov >= self.token_cov_balanced and fact_cov >= self.fact_cov_balanced:
            return EvidenceMatchDetail(True, "balanced_overlap", token_cov, fact_cov)

        # Very high lexical overlap (handles formatting diffs on a single key_fact)
        if token_cov >= self.token_cov_high:
            return EvidenceMatchDetail(True, "high_token_overlap", token_cov, fact_cov)

        # Dense table reformatting case (e.g. raw SEC text vs Markdown table rows)
        if (
            len(evidence.key_facts) >= 2
            and fact_cov >= self.fact_cov_table
            and token_cov >= self.token_cov_table_min
        ):
            return EvidenceMatchDetail(True, "table_facts_match", token_cov, fact_cov)

        return EvidenceMatchDetail(False, "below_threshold", token_cov, fact_cov)

    def attribute_hits(
        self,
        retrieved: list[RetrievedChunk],
        gold_evidences: list[GoldEvidence],
    ) -> QueryAttribution:
        """Attribute ranked chunks to gold evidences using strict deduplicated first-hit rules.

        Guarantees:
        - Each gold evidence can only contribute gain ONCE (at the highest rank where it appears),
          preventing large-overlap or duplicate chunks from inflating Recall@K or NDCG@K.
        - `rank_relevance` is the max relevance of newly claimed evidences at that rank, ensuring
          DCG@K <= IDCG@K strictly (0.0 <= NDCG@K <= 1.0).
        """
        claimed: set[str] = set()
        ranks: list[RankAttribution] = []

        for rank_idx, chunk in enumerate(retrieved, start=1):
            newly: list[str] = []
            newly_rels: list[int] = []
            dups: list[str] = []
            max_rel = 0

            for ev in gold_evidences:
                if self.match(chunk, ev).matched:
                    if ev.evidence_id not in claimed:
                        claimed.add(ev.evidence_id)
                        newly.append(ev.evidence_id)
                        newly_rels.append(ev.relevance)
                        max_rel = max(max_rel, ev.relevance)
                    else:
                        dups.append(ev.evidence_id)

            newly_rels.sort(reverse=True)
            ranks.append(
                RankAttribution(
                    rank=rank_idx,
                    chunk_id=chunk.chunk_id,
                    file_id=chunk.file_id,
                    page=chunk.page,
                    score=float(chunk.score),
                    char_count=len(chunk.content),
                    newly_matched_ids=tuple(newly),
                    newly_matched_relevances=tuple(newly_rels),
                    duplicate_matched_ids=tuple(dups),
                    rank_relevance=max_rel,
                )
            )

        return QueryAttribution(
            ranks=ranks,
            total_gold=len(gold_evidences),
            gold_relevances=tuple(ev.relevance for ev in gold_evidences),
        )
