"""Pure-math IR evaluation metrics, context efficiency, slice aggregation, and bad-case diffs.

Zero external dependencies beyond stdlib math/statistics so every metric is 100% deterministic
and thoroughly unit-testable.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from deep_research.eval.matcher import QueryAttribution
from deep_research.eval.schemas import EvalSample

DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)


@dataclass
class QueryEvalResult:
    """Evaluation outcome for a single query under one ablation variant."""

    sample_id: str
    domain: str
    category: str
    language: str
    difficulty: str
    query: str
    total_gold: int
    first_hit_rank: int | None
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    context_chars_at_k: dict[int, int]
    matched_chunk_ratio_at_5: float
    duplicate_hit_count: int
    latency_ms: float
    hops_used: int = 1
    queries_issued: int = 1
    retrieved_summary: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    page_hit_at_k: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateMetrics:
    """Mean IR metrics + efficiency stats over a set of QueryEvalResults."""

    count: int
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    avg_context_chars_at_k: dict[int, float]
    avg_matched_chunk_ratio_at_5: float
    avg_duplicate_hits: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_hops: float
    avg_queries_issued: float
    error_count: int
    page_hit_at_k: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BadCaseDiff:
    """Per-query win/loss breakdown comparing a variant against a baseline."""

    baseline_name: str
    variant_name: str
    k: int
    rescued: list[dict[str, Any]]      # Missed (or lower recall) in baseline -> improved in variant
    regressed: list[dict[str, Any]]    # Hit (or higher recall) in baseline -> degraded in variant
    still_missed: list[dict[str, Any]] # Missed (recall@k == 0) in BOTH baseline and variant

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Core Per-Query IR Metrics
# ---------------------------------------------------------------------------


def _dcg(relevances: list[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(idx + 1)
    return total


def _packed_dcg(ranks: list[Any], k: int) -> float:
    """Unbiased multi-evidence packing DCG@K.

    When a single coherent parent chunk at rank `r` covers multiple distinct gold evidences
    simultaneously, each newly claimed evidence receives slot-discounted gain starting at
    `max(r, next_slot)` (capped at cutoff `k`).
    - Identical to classic DCG when each rank matches at most 1 evidence.
    - Eliminates the unfair penalty against coherent parent chunks that deliver all gold
      evidences in Rank 1 (yielding NDCG = 1.0 instead of 0.47).
    - Strictly satisfies 0.0 <= DCG@K <= IDCG@K (no inflation for late/duplicate hits).
    """
    total = 0.0
    next_slot = 1
    for r in ranks[:k]:
        rels = getattr(r, "newly_matched_relevances", ())
        if not rels and r.rank_relevance > 0:
            rels = (r.rank_relevance,)
        for rel in rels:
            eff_pos = max(r.rank, next_slot)
            if eff_pos <= k and rel > 0:
                total += (2**rel - 1) / math.log2(eff_pos + 1)
            next_slot = eff_pos + 1
    return total


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_query_metrics(
    sample: EvalSample,
    attribution: QueryAttribution,
    *,
    ks: tuple[int, ...] = DEFAULT_KS,
    latency_ms: float = 0.0,
    hops_used: int = 1,
    queries_issued: int = 1,
    error: str = "",
) -> QueryEvalResult:
    """Compute Hit@K, Recall@K, MRR@K, NDCG@K, and context efficiency for one query."""
    ranks = attribution.ranks
    total_gold = max(attribution.total_gold, 1)

    first_hit_rank: int | None = None
    for r in ranks:
        if r.newly_matched_ids:
            first_hit_rank = r.rank
            break

    ideal_rels = sorted(attribution.gold_relevances, reverse=True)

    hit_at_k: dict[int, float] = {}
    page_hit_at_k: dict[int, float] = {}
    recall_at_k: dict[int, float] = {}
    mrr_at_k: dict[int, float] = {}
    ndcg_at_k: dict[int, float] = {}
    context_chars_at_k: dict[int, int] = {}

    gold_page_specs = [
        (ev.file_id, ev.page_range[0], ev.page_range[1])
        for ev in sample.gold_evidences
        if ev.page_range is not None
    ]

    for k in ks:
        top_ranks = ranks[:k]
        matched_ids = {eid for r in top_ranks for eid in r.newly_matched_ids}
        hit_at_k[k] = 1.0 if matched_ids else 0.0
        exact_page_hit = bool(matched_ids) or any(
            r.file_id == fid and r.page is not None and lo <= r.page <= hi
            for r in top_ranks
            for fid, lo, hi in gold_page_specs
        )
        page_hit_at_k[k] = 1.0 if exact_page_hit else 0.0
        recall_at_k[k] = len(matched_ids) / total_gold
        mrr_at_k[k] = (1.0 / first_hit_rank) if (first_hit_rank is not None and first_hit_rank <= k) else 0.0

        idcg = _dcg(ideal_rels, k)
        dcg = _packed_dcg(ranks, k)
        ndcg_at_k[k] = min(1.0, dcg / idcg) if idcg > 0 else 0.0
        context_chars_at_k[k] = sum(r.char_count for r in top_ranks)

    top5 = ranks[:5]
    matched_chunks_5 = sum(1 for r in top5 if r.newly_matched_ids or r.duplicate_matched_ids)
    matched_ratio_5 = matched_chunks_5 / len(top5) if top5 else 0.0
    dup_hits = sum(len(r.duplicate_matched_ids) for r in ranks[: max(ks)])

    retrieved_summary = [
        {
            "rank": r.rank,
            "chunk_id": r.chunk_id,
            "file_id": r.file_id,
            "page": r.page,
            "score": round(r.score, 4),
            "chars": r.char_count,
            "newly_matched": list(r.newly_matched_ids),
            "dup_matched": list(r.duplicate_matched_ids),
        }
        for r in ranks[: max(ks)]
    ]

    return QueryEvalResult(
        sample_id=sample.sample_id,
        domain=sample.domain,
        category=sample.category,
        language=sample.language,
        difficulty=sample.difficulty,
        query=sample.query,
        total_gold=attribution.total_gold,
        first_hit_rank=first_hit_rank,
        hit_at_k=hit_at_k,
        recall_at_k=recall_at_k,
        mrr_at_k=mrr_at_k,
        ndcg_at_k=ndcg_at_k,
        context_chars_at_k=context_chars_at_k,
        matched_chunk_ratio_at_5=matched_ratio_5,
        duplicate_hit_count=dup_hits,
        latency_ms=latency_ms,
        hops_used=hops_used,
        queries_issued=queries_issued,
        retrieved_summary=retrieved_summary,
        error=error,
        page_hit_at_k=page_hit_at_k,
    )


# ---------------------------------------------------------------------------
# Aggregation, Slice Breakdown & Bad-Case Diff
# ---------------------------------------------------------------------------


def aggregate_results(
    results: list[QueryEvalResult],
    *,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> AggregateMetrics:
    """Compute macro-averaged metrics across a list of QueryEvalResult items."""
    n = len(results)
    if n == 0:
        zeros = {k: 0.0 for k in ks}
        return AggregateMetrics(
            count=0,
            hit_at_k=dict(zeros),
            recall_at_k=dict(zeros),
            mrr_at_k=dict(zeros),
            ndcg_at_k=dict(zeros),
            avg_context_chars_at_k=dict(zeros),
            avg_matched_chunk_ratio_at_5=0.0,
            avg_duplicate_hits=0.0,
            latency_mean_ms=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            avg_hops=0.0,
            avg_queries_issued=0.0,
            error_count=0,
            page_hit_at_k=dict(zeros),
        )

    latencies = sorted(r.latency_ms for r in results)
    return AggregateMetrics(
        count=n,
        hit_at_k={k: sum(r.hit_at_k.get(k, 0.0) for r in results) / n for k in ks},
        recall_at_k={k: sum(r.recall_at_k.get(k, 0.0) for r in results) / n for k in ks},
        mrr_at_k={k: sum(r.mrr_at_k.get(k, 0.0) for r in results) / n for k in ks},
        ndcg_at_k={k: sum(r.ndcg_at_k.get(k, 0.0) for r in results) / n for k in ks},
        avg_context_chars_at_k={
            k: sum(r.context_chars_at_k.get(k, 0) for r in results) / n for k in ks
        },
        avg_matched_chunk_ratio_at_5=sum(r.matched_chunk_ratio_at_5 for r in results) / n,
        avg_duplicate_hits=sum(r.duplicate_hit_count for r in results) / n,
        latency_mean_ms=sum(latencies) / n,
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        avg_hops=sum(r.hops_used for r in results) / n,
        avg_queries_issued=sum(r.queries_issued for r in results) / n,
        error_count=sum(1 for r in results if r.error),
        page_hit_at_k={
            k: sum(r.page_hit_at_k.get(k, r.hit_at_k.get(k, 0.0)) for r in results) / n for k in ks
        },
    )


def aggregate_by_field(
    results: list[QueryEvalResult],
    field_name: str,
    *,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, AggregateMetrics]:
    """Slice-aggregate metrics by `category`, `domain`, `language`, or `difficulty`."""
    buckets: dict[str, list[QueryEvalResult]] = {}
    for r in results:
        key = str(getattr(r, field_name))
        buckets.setdefault(key, []).append(r)
    return {key: aggregate_results(items, ks=ks) for key, items in sorted(buckets.items())}


def compute_bad_case_diff(
    baseline_name: str,
    baseline_results: list[QueryEvalResult],
    variant_name: str,
    variant_results: list[QueryEvalResult],
    *,
    k: int = 5,
) -> BadCaseDiff:
    """Identify queries rescued, regressed, or still missed between baseline and variant at @K."""
    base_map = {r.sample_id: r for r in baseline_results}
    var_map = {r.sample_id: r for r in variant_results}

    rescued: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    still_missed: list[dict[str, Any]] = []

    for sid, b in base_map.items():
        v = var_map.get(sid)
        if v is None:
            continue
        b_rec = b.recall_at_k.get(k, 0.0)
        v_rec = v.recall_at_k.get(k, 0.0)
        b_ndcg = b.ndcg_at_k.get(k, 0.0)
        v_ndcg = v.ndcg_at_k.get(k, 0.0)

        entry = {
            "sample_id": sid,
            "category": b.category,
            "domain": b.domain,
            "query": b.query[:120],
            "base_recall": round(b_rec, 3),
            "var_recall": round(v_rec, 3),
            "base_ndcg": round(b_ndcg, 3),
            "var_ndcg": round(v_ndcg, 3),
            "base_rank": b.first_hit_rank,
            "var_rank": v.first_hit_rank,
            "delta_ndcg": round(v_ndcg - b_ndcg, 3),
        }

        if v_rec == 0.0 and b_rec == 0.0:
            still_missed.append(entry)
        elif (v_rec > b_rec + 1e-6) or (v_ndcg > b_ndcg + 0.08):
            rescued.append(entry)
        elif (v_rec + 1e-6 < b_rec) or (v_ndcg + 0.08 < b_ndcg):
            regressed.append(entry)

    rescued.sort(key=lambda x: (x["var_recall"] - x["base_recall"], x["delta_ndcg"]), reverse=True)
    regressed.sort(key=lambda x: (x["var_recall"] - x["base_recall"], x["delta_ndcg"]))
    return BadCaseDiff(
        baseline_name=baseline_name,
        variant_name=variant_name,
        k=k,
        rescued=rescued,
        regressed=regressed,
        still_missed=still_missed,
    )
