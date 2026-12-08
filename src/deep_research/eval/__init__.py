"""Quantitative RAG evaluation & one-click ablation comparison package."""

from deep_research.eval.cache import (
    CachedEmbeddingProvider,
    CachedRerankerProvider,
    HashingEmbeddingProvider,
    LexicalOverlapReranker,
)
from deep_research.eval.matcher import EvidenceMatcher, QueryAttribution, RankAttribution
from deep_research.eval.metrics import (
    DEFAULT_KS,
    AggregateMetrics,
    BadCaseDiff,
    QueryEvalResult,
    aggregate_by_field,
    aggregate_results,
    compute_bad_case_diff,
    compute_query_metrics,
)
from deep_research.eval.reporter import (
    print_rich_summary,
    render_markdown_report,
    save_report_artifacts,
)
from deep_research.eval.runner import (
    AblationRunner,
    AblationSuiteReport,
    AblationVariant,
    VariantRunOutput,
    build_suite_variants,
    load_corpus_file_metas,
    load_eval_samples,
)
from deep_research.eval.schemas import (
    EvalCategory,
    EvalDifficulty,
    EvalLanguage,
    EvalSample,
    EvalSource,
    GoldEvidence,
    ReviewStatus,
)

__all__ = [
    "DEFAULT_KS",
    "AblationRunner",
    "AblationSuiteReport",
    "AblationVariant",
    "AggregateMetrics",
    "BadCaseDiff",
    "CachedEmbeddingProvider",
    "CachedRerankerProvider",
    "EvalCategory",
    "EvalDifficulty",
    "EvalLanguage",
    "EvalSample",
    "EvalSource",
    "EvidenceMatcher",
    "GoldEvidence",
    "HashingEmbeddingProvider",
    "LexicalOverlapReranker",
    "QueryAttribution",
    "QueryEvalResult",
    "RankAttribution",
    "ReviewStatus",
    "VariantRunOutput",
    "aggregate_by_field",
    "aggregate_results",
    "build_suite_variants",
    "compute_bad_case_diff",
    "compute_query_metrics",
    "load_corpus_file_metas",
    "load_eval_samples",
    "print_rich_summary",
    "render_markdown_report",
    "save_report_artifacts",
]
