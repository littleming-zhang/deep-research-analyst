"""Rich terminal tables, Markdown ablation reports, and JSON artifacts for RAG evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from deep_research.eval.runner import AblationSuiteReport, VariantRunOutput


def _fmt_delta(val: float, base: float) -> str:
    diff = val - base
    if abs(diff) < 1e-4:
        return "0.000"
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.3f}"


def print_rich_summary(report: AblationSuiteReport, console: Console | None = None) -> None:
    """Render a crisp ablation comparison table in the terminal using Rich."""
    con = console or Console(width=140)
    if con.width < 120:
        con = Console(width=136)
    base = next((v for v in report.variants if v.variant.name == report.baseline_name), report.variants[0])
    base_ndcg5 = base.overall.ndcg_at_k.get(5, 0.0)

    table = Table(
        title=(
            f"RAG Ablation Report | suite={report.suite} | scope={report.scope} | "
            f"n={report.total_samples} | docs={report.total_docs_indexed} | "
            f"mode={'OFFLINE' if report.offline else 'LIVE_API'}"
        ),
        show_lines=True,
    )
    table.add_column("Variant", style="bold cyan", no_wrap=True)
    table.add_column("Hit@1", justify="right", no_wrap=True)
    table.add_column("Hit@3", justify="right", no_wrap=True)
    table.add_column("Hit@5", justify="right", no_wrap=True)
    table.add_column("PgHit@5", justify="right", no_wrap=True)
    table.add_column("Rec@5", justify="right", no_wrap=True)
    table.add_column("MRR@5", justify="right", no_wrap=True)
    table.add_column("NDCG@5", justify="right", style="bold", no_wrap=True)
    table.add_column("ΔNDCG", justify="right", no_wrap=True)
    table.add_column("Chars@5", justify="right", no_wrap=True)
    table.add_column("p50ms", justify="right", no_wrap=True)
    table.add_column("Hops", justify="right", no_wrap=True)

    for v in report.variants:
        m = v.overall
        ndcg5 = m.ndcg_at_k.get(5, 0.0)
        delta_str = "BASE" if v.variant.name == report.baseline_name else _fmt_delta(ndcg5, base_ndcg5)
        if delta_str.startswith("+"):
            delta_str = f"[green]{delta_str}[/green]"
        elif delta_str.startswith("-"):
            delta_str = f"[red]{delta_str}[/red]"

        table.add_row(
            v.variant.name,
            f"{m.hit_at_k.get(1, 0.0):.3f}",
            f"{m.hit_at_k.get(3, 0.0):.3f}",
            f"{m.hit_at_k.get(5, 0.0):.3f}",
            f"{m.page_hit_at_k.get(5, m.hit_at_k.get(5, 0.0)):.3f}",
            f"{m.recall_at_k.get(5, 0.0):.3f}",
            f"{m.mrr_at_k.get(5, 0.0):.3f}",
            f"{ndcg5:.3f}",
            delta_str,
            f"{m.avg_context_chars_at_k.get(5, 0.0):.0f}",
            f"{m.latency_p50_ms:.1f}",
            f"{m.avg_hops:.2f}",
        )

    con.print(table)


def render_markdown_report(report: AblationSuiteReport) -> str:
    """Render a comprehensive Markdown ablation report (overall + slices + bad-case diffs)."""
    base = next((v for v in report.variants if v.variant.name == report.baseline_name), report.variants[0])
    b_m = base.overall

    lines: list[str] = [
        f"# RAG 量化评测与消融对比实验报告 (`{report.run_id}`)",
        "",
        "## 一、实验配置",
        "",
        f"- **实验套件 (`suite`)**：`{report.suite}`",
        f"- **检索范围 (`scope`)**：`{report.scope}`（{'全库跨文档检索' if report.scope == 'global' else '按目标文档限定检索'}）",
        f"- **运行模式**：`{'OFFLINE (确定性本地哈希向量 + 词元重排)' if report.offline else 'LIVE API (DashScope Embedding/Rerank + SQLite 缓存)'}`",
        f"- **评测集**：`{report.dataset_path}`（共 **{report.total_samples}** 题，索引 **{report.total_docs_indexed}** 份文档）",
        f"- **对比基线**：`{report.baseline_name}`",
        f"- **总耗时**：`{report.total_elapsed_seconds:.1f}s`",
        "",
        "## 二、核心指标总表（含 Δ vs Baseline 与上下文效率）",
        "",
        "| 实验组 | 层级 | Hit@1 | Hit@3 | Hit@5 | PgHit@5 | Recall@5 | MRR@5 | NDCG@5 | ΔNDCG@5 | ΔRecall@5 | Avg Chars@5 | 有效块占比@5 | p50 (ms) | Avg Hops |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for v in report.variants:
        m = v.overall
        is_base = v.variant.name == report.baseline_name
        d_ndcg = "BASE" if is_base else _fmt_delta(m.ndcg_at_k.get(5, 0.0), b_m.ndcg_at_k.get(5, 0.0))
        d_rec = "BASE" if is_base else _fmt_delta(m.recall_at_k.get(5, 0.0), b_m.recall_at_k.get(5, 0.0))
        pg5 = m.page_hit_at_k.get(5, m.hit_at_k.get(5, 0.0))
        lines.append(
            f"| `{v.variant.name}` | `{v.variant.layer}` | "
            f"{m.hit_at_k.get(1, 0.0):.3f} | {m.hit_at_k.get(3, 0.0):.3f} | {m.hit_at_k.get(5, 0.0):.3f} | {pg5:.3f} | "
            f"**{m.recall_at_k.get(5, 0.0):.3f}** | {m.mrr_at_k.get(5, 0.0):.3f} | "
            f"**{m.ndcg_at_k.get(5, 0.0):.3f}** | {d_ndcg} | {d_rec} | "
            f"{m.avg_context_chars_at_k.get(5, 0.0):.0f} | {m.avg_matched_chunk_ratio_at_5:.2%} | "
            f"{m.latency_p50_ms:.1f} | {m.avg_hops:.2f} |"
        )

    # Multi-cutoff table (@1, @3, @5, @10)
    lines.extend(
        [
            "",
            "### 多截断深度对比（Recall@K / NDCG@K）",
            "",
            "| 实验组 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | NDCG@1 | NDCG@3 | NDCG@5 | NDCG@10 | 索引父块 / 子块 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for v in report.variants:
        m = v.overall
        par = v.index_stats.get("parent_chunks", 0)
        ch = v.index_stats.get("child_chunks", 0)
        lines.append(
            f"| `{v.variant.name}` | "
            f"{m.recall_at_k.get(1, 0.0):.3f} | {m.recall_at_k.get(3, 0.0):.3f} | "
            f"{m.recall_at_k.get(5, 0.0):.3f} | {m.recall_at_k.get(10, 0.0):.3f} | "
            f"{m.ndcg_at_k.get(1, 0.0):.3f} | {m.ndcg_at_k.get(3, 0.0):.3f} | "
            f"{m.ndcg_at_k.get(5, 0.0):.3f} | {m.ndcg_at_k.get(10, 0.0):.3f} | {par:,} / {ch:,} |"
        )

    # Per-category breakdown (NDCG@5 / Recall@5)
    all_cats = sorted({cat for v in report.variants for cat in v.by_category})
    if all_cats:
        lines.extend(["", "## 三、分题型切片诊断（Recall@5 / NDCG@5）", ""])
        header = "| 题型 (`category`) | 题数 | " + " | ".join(f"`{v.variant.name}`" for v in report.variants) + " |"
        sep = "| :--- | :---: | " + " | ".join(":---:" for _ in report.variants) + " |"
        lines.extend([header, sep])
        for cat in all_cats:
            cnt = base.by_category.get(cat).count if cat in base.by_category else 0
            cells: list[str] = []
            for v in report.variants:
                cm = v.by_category.get(cat)
                if cm is None:
                    cells.append("-")
                else:
                    cells.append(f"{cm.recall_at_k.get(5, 0.0):.3f} / {cm.ndcg_at_k.get(5, 0.0):.3f}")
            lines.append(f"| `{cat}` | {cnt} | " + " | ".join(cells) + " |")

    # Per-domain breakdown
    all_domains = sorted({dom for v in report.variants for dom in v.by_domain})
    if all_domains:
        lines.extend(["", "## 四、分领域切片诊断（Recall@5 / NDCG@5）", ""])
        header = "| 领域 (`domain`) | 题数 | " + " | ".join(f"`{v.variant.name}`" for v in report.variants) + " |"
        sep = "| :--- | :---: | " + " | ".join(":---:" for _ in report.variants) + " |"
        lines.extend([header, sep])
        for dom in all_domains:
            cnt = base.by_domain.get(dom).count if dom in base.by_domain else 0
            cells = []
            for v in report.variants:
                dm = v.by_domain.get(dom)
                if dm is None:
                    cells.append("-")
                else:
                    cells.append(f"{dm.recall_at_k.get(5, 0.0):.3f} / {dm.ndcg_at_k.get(5, 0.0):.3f}")
            lines.append(f"| `{dom}` | {cnt} | " + " | ".join(cells) + " |")

    # Cost & API Cache Usage
    lines.extend(
        [
            "",
            "## 五、API 缓存命中与成本统计",
            "",
            "| 实验组 | 说明 | Emb Hits/Miss | Rerank Hits/Miss | LLM Calls | 耗时(s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for v in report.variants:
        a = v.api_delta
        lines.append(
            f"| `{v.variant.name}` | {v.variant.description} | "
            f"{a.get('embedding_hits', 0)} / {a.get('embedding_misses', 0)} | "
            f"{a.get('rerank_hits', 0)} / {a.get('rerank_misses', 0)} | "
            f"{a.get('llm_calls', 0)} | {v.elapsed_seconds:.1f} |"
        )

    # Bad Case Diff against baseline (focus on best / last variant)
    if report.bad_case_diffs:
        best_var: VariantRunOutput = max(
            report.variants, key=lambda v: v.overall.ndcg_at_k.get(5, 0.0)
        )
        focus_name = (
            best_var.variant.name
            if best_var.variant.name in report.bad_case_diffs
            else list(report.bad_case_diffs.keys())[-1]
        )
        diff = report.bad_case_diffs[focus_name]
        lines.extend(
            [
                "",
                f"## 六、Bad Case Diff 诊断（`{diff.variant_name}` vs `{diff.baseline_name}` @K={diff.k}）",
                "",
                f"- **救回/显著提升题数**：**{len(diff.rescued)}**",
                f"- **退化题数**：**{len(diff.regressed)}**",
                f"- **双双未命中（待继续优化）**：**{len(diff.still_missed)}**",
                "",
            ]
        )

        if diff.rescued:
            lines.append("### Top 救回案例（前 8 条）")
            lines.append("")
            lines.append("| sample_id | category | Base Rec → Var Rec | Base Rank → Var Rank | Query |")
            lines.append("| :--- | :--- | :---: | :---: | :--- |")
            for item in diff.rescued[:8]:
                lines.append(
                    f"| `{item['sample_id']}` | `{item['category']}` | "
                    f"{item['base_recall']:.2f} → **{item['var_recall']:.2f}** | "
                    f"{item['base_rank']} → **{item['var_rank']}** | {item['query']} |"
                )
            lines.append("")

        if diff.regressed:
            lines.append("### 退化案例（前 8 条）")
            lines.append("")
            lines.append("| sample_id | category | Base Rec → Var Rec | Base Rank → Var Rank | Query |")
            lines.append("| :--- | :--- | :---: | :---: | :--- |")
            for item in diff.regressed[:8]:
                lines.append(
                    f"| `{item['sample_id']}` | `{item['category']}` | "
                    f"{item['base_recall']:.2f} → {item['var_recall']:.2f} | "
                    f"{item['base_rank']} → {item['var_rank']} | {item['query']} |"
                )
            lines.append("")

        if diff.still_missed:
            lines.append("### 仍未命中案例（前 10 条，下轮优化重点）")
            lines.append("")
            lines.append("| sample_id | domain | category | Query |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for item in diff.still_missed[:10]:
                lines.append(
                    f"| `{item['sample_id']}` | `{item['domain']}` | `{item['category']}` | {item['query']} |"
                )
            lines.append("")

    return "\n".join(lines)


def save_report_artifacts(report: AblationSuiteReport, out_root: str | Path = "outputs/eval") -> Path:
    """Persist `report.md`, `summary.json`, and `details.json` under `outputs/eval/<run_id>/`."""
    run_dir = Path(out_root) / report.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Markdown report
    (run_dir / "report.md").write_text(render_markdown_report(report), encoding="utf-8")

    # 2. Compact summary JSON
    summary_payload = {
        "run_id": report.run_id,
        "suite": report.suite,
        "scope": report.scope,
        "offline": report.offline,
        "dataset_path": report.dataset_path,
        "total_samples": report.total_samples,
        "total_docs_indexed": report.total_docs_indexed,
        "ks": list(report.ks),
        "baseline_name": report.baseline_name,
        "total_elapsed_seconds": report.total_elapsed_seconds,
        "variants": [v.to_summary_dict() for v in report.variants],
        "bad_case_diffs": {k: d.to_dict() for k, d in report.bad_case_diffs.items()},
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Full per-query details JSON
    details_payload = {
        "run_id": report.run_id,
        "variants": {
            v.variant.name: [q.to_dict() for q in v.per_query]
            for v in report.variants
        },
    }
    (run_dir / "details.json").write_text(
        json.dumps(details_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return run_dir
