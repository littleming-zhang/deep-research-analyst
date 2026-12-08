"""Portfolio benchmark script: Baseline (Single-Hop Snippet) vs Deep Web Researcher.

Runs a curated set of multi-faceted research tasks under both configurations and writes
a side-by-side Markdown comparison report to `outputs/eval/web_eval_<timestamp>.md`.

Usage:
    uv run python scripts/eval_web_research.py
    uv run python scripts/eval_web_research.py --limit 3
"""

from __future__ import annotations

import argparse
import copy
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from deep_research.core.config import load_settings
from deep_research.core.llm import LLMFactory
from deep_research.core.schemas import EvidenceNote, SubTask
from deep_research.graph.subgraphs.web_researcher import build_web_researcher_subgraph
from deep_research.services.interfaces import ServiceContainer
from deep_research.services.search import create_search_service
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService
from deep_research.services.web_fetcher import create_web_fetcher

DEFAULT_BENCHMARK_TASKS: list[SubTask] = [
    SubTask(
        task_id="E1",
        section_title="开源推理框架性能基准",
        query="对比 vLLM 与 SGLang 最新版本的核心架构差异（如 RadixAttention vs PagedAttention）及公开吞吐量基准数据",
        agent_type="web",
    ),
    SubTask(
        task_id="E2",
        section_title="大模型成本与定价演进",
        query="整理 DeepSeek-R1 与 OpenAI o3-mini / GPT-4o 的官方 API 定价、上下文长度与推理性能对比",
        agent_type="web",
    ),
    SubTask(
        task_id="E3",
        section_title="AI Agent 开源编排框架对比",
        query="对比 LangGraph、CrewAI、AutoGen 在持久化状态、人工介入（HITL）与多 Agent 并行编排上的官方设计差异",
        agent_type="web",
    ),
    SubTask(
        task_id="E4",
        section_title="全球 AI 监管政策落地进展",
        query="欧盟 EU AI Act 的生效时间表、高风险 AI 系统合规义务及违规罚款比例上限",
        agent_type="web",
    ),
    SubTask(
        task_id="E5",
        section_title="向量数据库混合检索能力",
        query="对比 Qdrant 与 Milvus 在稀疏+稠密混合检索（Hybrid Search）、过滤性能与内存占用优化方面的官方特性",
        agent_type="web",
    ),
]


def _run_mode(
    mode_name: str,
    tasks: list[SubTask],
    *,
    enable_deep_fetch: bool,
    max_search_hops: int,
    enable_credibility_boost: bool,
    enable_web_rerank: bool,
) -> list[dict[str, Any]]:
    base_settings = load_settings()
    settings = copy.deepcopy(base_settings)
    settings.search.enable_deep_fetch = enable_deep_fetch
    settings.search.max_search_hops = max_search_hops
    settings.search.enable_credibility_boost = enable_credibility_boost
    settings.search.enable_web_rerank = enable_web_rerank

    llm_factory = LLMFactory(settings)
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm_factory.get_strong_llm(),
        fast_llm=llm_factory.get_fast_llm(),
        search=create_search_service(settings),
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
        web_fetcher=create_web_fetcher(settings) if enable_deep_fetch else None,
    )
    subgraph = build_web_researcher_subgraph(services)

    rows: list[dict[str, Any]] = []
    for task in tasks:
        t0 = time.perf_counter()
        out = subgraph.invoke({"task": task})
        elapsed = time.perf_counter() - t0
        notes: list[EvidenceNote] = out.get("research_notes", [])
        note = notes[0] if notes else None

        claims = note.grounded_claims if note else []
        unique_urls = sorted({c.url for c in claims if c.url})
        auth_claims = sum(
            1 for c in claims if c.credibility_tier in {"authoritative", "reputable"}
        )
        dated_claims = sum(1 for c in claims if c.published_date)

        rows.append(
            {
                "mode": mode_name,
                "task_id": task.task_id,
                "section": task.section_title,
                "status": note.status if note else "error",
                "elapsed_s": round(elapsed, 2),
                "claims_count": len(claims),
                "unique_urls": len(unique_urls),
                "auth_claim_ratio": round(auth_claims / len(claims), 2) if claims else 0.0,
                "dated_claim_ratio": round(dated_claims / len(claims), 2) if claims else 0.0,
                "findings_chars": len(note.key_findings) if note else 0,
            }
        )
        print(
            f"[{mode_name}] {task.task_id} ({task.section_title}): "
            f"status={rows[-1]['status']} | claims={rows[-1]['claims_count']} | "
            f"urls={rows[-1]['unique_urls']} | auth_ratio={rows[-1]['auth_claim_ratio']:.0%} | "
            f"time={elapsed:.1f}s"
        )
    return rows


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(rows))
    return {
        "avg_elapsed_s": sum(r["elapsed_s"] for r in rows) / n,
        "avg_claims": sum(r["claims_count"] for r in rows) / n,
        "avg_unique_urls": sum(r["unique_urls"] for r in rows) / n,
        "avg_auth_ratio": sum(r["auth_claim_ratio"] for r in rows) / n,
        "avg_dated_ratio": sum(r["dated_claim_ratio"] for r in rows) / n,
        "found_rate": sum(1 for r in rows if r["status"] == "found") / n,
    }


def _render_report(base_rows: list[dict[str, Any]], deep_rows: list[dict[str, Any]]) -> str:
    b = _summarize(base_rows)
    d = _summarize(deep_rows)

    lines = [
        "# Deep Web Researcher 对比评测报告（Baseline vs Deep Web）",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. 核心指标总览",
        "",
        "| 指标 | Baseline (单跳摘要) | Deep Web (深抓+精排+多跳+强溯源) | 变化 |",
        "| :--- | ---: | ---: | ---: |",
        f"| 完整命中率 (`status=found`) | {b['found_rate']:.0%} | {d['found_rate']:.0%} | {(d['found_rate']-b['found_rate']):+.0%} |",
        f"| 平均可验证证据声明数 (`GroundedClaim`) | {b['avg_claims']:.2f} | {d['avg_claims']:.2f} | {(d['avg_claims']-b['avg_claims']):+.2f} |",
        f"| 平均独立溯源 URL 数 | {b['avg_unique_urls']:.2f} | {d['avg_unique_urls']:.2f} | {(d['avg_unique_urls']-b['avg_unique_urls']):+.2f} |",
        f"| 高权威来源占比 (`authoritative+reputable`) | {b['avg_auth_ratio']:.0%} | {d['avg_auth_ratio']:.0%} | {(d['avg_auth_ratio']-b['avg_auth_ratio']):+.0%} |",
        f"| 携带发布日期的证据占比 | {b['avg_dated_ratio']:.0%} | {d['avg_dated_ratio']:.0%} | {(d['avg_dated_ratio']-b['avg_dated_ratio']):+.0%} |",
        f"| 单任务平均耗时 (s) | {b['avg_elapsed_s']:.2f}s | {d['avg_elapsed_s']:.2f}s | {(d['avg_elapsed_s']-b['avg_elapsed_s']):+.2f}s |",
        "",
        "## 2. 逐题明细对比",
        "",
        "| 题目 | Baseline (claims / urls / auth / 耗时) | Deep Web (claims / urls / auth / 耗时) |",
        "| :--- | :--- | :--- |",
    ]
    for br, dr in zip(base_rows, deep_rows, strict=True):
        lines.append(
            f"| {br['task_id']} {br['section']} "
            f"| {br['claims_count']} / {br['unique_urls']} / {br['auth_claim_ratio']:.0%} / {br['elapsed_s']}s "
            f"| {dr['claims_count']} / {dr['unique_urls']} / {dr['auth_claim_ratio']:.0%} / {dr['elapsed_s']}s |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Baseline vs Deep Web Researcher")
    parser.add_argument("--limit", type=int, default=len(DEFAULT_BENCHMARK_TASKS), help="运行题目数上限")
    args = parser.parse_args()

    tasks = DEFAULT_BENCHMARK_TASKS[: max(1, args.limit)]
    print(f"=== 开始运行 Web 调研对比评测（共 {len(tasks)} 题）===")

    base_rows = _run_mode(
        "baseline",
        tasks,
        enable_deep_fetch=False,
        max_search_hops=1,
        enable_credibility_boost=False,
        enable_web_rerank=False,
    )
    deep_rows = _run_mode(
        "deep_web",
        tasks,
        enable_deep_fetch=True,
        max_search_hops=2,
        enable_credibility_boost=True,
        enable_web_rerank=True,
    )

    report = _render_report(base_rows, deep_rows)
    out_dir = Path("outputs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"web_eval_{ts}.md"
    out_file.write_text(report, encoding="utf-8")
    print(f"\n评测完成，报告已保存至: {out_file.resolve()}")


if __name__ == "__main__":
    main()
