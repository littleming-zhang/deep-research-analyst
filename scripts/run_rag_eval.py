"""One-click CLI for quantitative RAG evaluation & ablation comparison experiments.

Examples:
    # 1. Zero-cost offline smoke test across all 120 questions (chunking + retrieval)
    uv run python scripts/run_rag_eval.py --suite retrieval --offline

    # 2. Live API retrieval ablation (BM25 vs Vector vs Hybrid RRF vs Hybrid+Rerank, cached in SQLite)
    uv run python scripts/run_rag_eval.py --suite retrieval --scope global

    # 3. Live API chunking ablation on specific domains (fast targeted comparison)
    uv run python scripts/run_rag_eval.py --suite chunking --domains academic,law_cn --scope global

    # 4. Full 3-layer ablation (Parsing/Chunking + Recall/Rerank + Query Rewrite/Multi-Hop)
    uv run python scripts/run_rag_eval.py --suite all --scope global
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from deep_research.eval import (
    AblationRunner,
    load_corpus_file_metas,
    load_eval_samples,
    print_rich_summary,
    save_report_artifacts,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run quantitative RAG evaluation (Recall@K / Hit@K / MRR / NDCG) and ablation comparisons."
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/datasets/rag_eval_v1_draft.jsonl"),
        help="Path to EvalSample JSONL dataset",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/eval/corpus/manifest.json"),
        help="Path to corpus manifest.json",
    )
    ap.add_argument(
        "--suite",
        choices=["chunking", "retrieval", "agentic", "all"],
        default="retrieval",
        help="Ablation suite: chunking (Layer A1) | retrieval (Layer A2) | agentic (Layer B) | all",
    )
    ap.add_argument(
        "--scope",
        choices=["global", "scoped"],
        default="global",
        help="global = search across all indexed docs; scoped = restrict to sample.target_file_ids",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic local hashing embeddings & lexical reranker (zero API cost, zero network)",
    )
    ap.add_argument(
        "--domains",
        type=str,
        default="",
        help="Optional comma-separated domain filter, e.g. 'academic,law_cn'",
    )
    ap.add_argument(
        "--categories",
        type=str,
        default="",
        help="Optional comma-separated category filter, e.g. 'table_qa,multi_hop'",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on number of samples (0 = all samples)",
    )
    ap.add_argument(
        "--index-all-corpus",
        action="store_true",
        help="Always index all 34 docs even when filtering to a subset of samples/domains",
    )
    ap.add_argument(
        "--only-approved",
        action="store_true",
        help="Only evaluate samples whose review_status == 'approved'",
    )
    ap.add_argument(
        "--enable-section-guides",
        action="store_true",
        help="Generate/load cached offline Topic-Page Guide Cards for mega-sections (>=5 pages)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/eval"),
        help="Root output directory for Markdown/JSON evaluation reports",
    )
    args = ap.parse_args()

    console = Console()
    samples = load_eval_samples(args.dataset)
    if args.only_approved:
        samples = [s for s in samples if s.review_status == "approved"]
    if args.domains.strip():
        allowed_domains = {d.strip() for d in args.domains.split(",") if d.strip()}
        samples = [s for s in samples if s.domain in allowed_domains]
    if args.categories.strip():
        allowed_cats = {c.strip() for c in args.categories.split(",") if c.strip()}
        samples = [s for s in samples if s.category in allowed_cats]
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    if not samples:
        raise SystemExit("No evaluation samples matched the given filters.")

    all_corpus_metas = load_corpus_file_metas(args.manifest)
    if args.index_all_corpus:
        corpus_metas = all_corpus_metas
    else:
        referenced_ids = {ev.file_id for s in samples for ev in s.gold_evidences}
        referenced_ids.update(fid for s in samples for fid in s.target_file_ids)
        corpus_metas = [m for m in all_corpus_metas if m.file_id in referenced_ids]

    console.print(
        f"[bold]Starting RAG Eval[/bold] | suite=[cyan]{args.suite}[/cyan] | "
        f"scope=[cyan]{args.scope}[/cyan] | samples=[yellow]{len(samples)}[/yellow] | "
        f"docs=[yellow]{len(corpus_metas)}[/yellow] | "
        f"mode=[magenta]{'OFFLINE' if args.offline else 'LIVE_API'}[/magenta]"
    )

    runner = AblationRunner(
        offline=args.offline,
        enable_section_guides=args.enable_section_guides,
    )
    try:
        report = runner.run_suite(
            samples=samples,
            corpus_files=corpus_metas,
            suite=args.suite,
            scope=args.scope,
            dataset_path=args.dataset.as_posix(),
            progress_callback=lambda msg: console.print(msg),
        )
    finally:
        runner.close()

    print_rich_summary(report, console=console)
    run_dir = save_report_artifacts(report, out_root=args.out_dir)
    console.print(f"\n[bold green]Report saved ->[/bold green] {(run_dir / 'report.md').as_posix()}")
    console.print(f"[dim]Summary JSON -> {(run_dir / 'summary.json').as_posix()}[/dim]")
    console.print(f"[dim]Details JSON -> {(run_dir / 'details.json').as_posix()}[/dim]")


if __name__ == "__main__":
    main()
