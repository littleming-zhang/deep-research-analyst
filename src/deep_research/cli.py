"""Interactive CLI entrypoint supporting streaming node updates and dual HITL interrupts."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from deep_research.core.config import load_settings
from deep_research.core.observability import (
    RunMetricsTracker,
    activate_tracker,
    build_run_callbacks,
)
from deep_research.graph.builder import build_research_graph, create_services
from deep_research.memory.checkpointer import sqlite_checkpointer

console = Console()


def _extract_interrupt_payload(graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            value = task.interrupts[0].value
            return value if isinstance(value, dict) else {"message": str(value)}
    return None


def _prompt_hitl(payload: dict[str, Any]) -> Any:
    hitl_type = payload.get("type", "generic")

    if hitl_type == "clarification":
        questions = payload.get("questions", [])
        body = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
        console.print(Panel(body, title="[bold cyan]HITL #1 需求澄清[/bold cyan]"))
        return console.input("[bold yellow]请补充回答（直接回车跳过）> [/bold yellow]")

    if hitl_type == "plan_approval":
        outline = payload.get("report_outline", [])
        tasks = payload.get("plan_tasks", [])
        outline_md = "\n".join(f"{i}. {sec}" for i, sec in enumerate(outline, start=1))
        console.print(Panel(outline_md, title="[bold green]HITL #2 报告大纲审阅[/bold green]"))

        table = Table(title="规划子任务分配")
        table.add_column("ID", style="cyan")
        table.add_column("专家类型", style="magenta")
        table.add_column("章节", style="green")
        table.add_column("子任务内容")
        for t in tasks:
            table.add_row(
                str(t.get("task_id", "")),
                str(t.get("agent_type", "")),
                str(t.get("section_title", "")),
                str(t.get("query", "")),
            )
        console.print(table)
        return console.input(
            "[bold yellow]输入 approve / 回车确认执行，或输入修改意见重新规划 > [/bold yellow]"
        )

    console.print(Panel(str(payload.get("message", payload)), title="HITL 确认"))
    return console.input("[bold yellow]请输入 > [/bold yellow]")


def _run_until_interrupt_or_end(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    tracker: RunMetricsTracker | None = None,
) -> None:
    if tracker is None:
        for event in graph.stream(graph_input, config=config, stream_mode="updates"):
            for node_name in event:
                if node_name == "__interrupt__":
                    continue
                console.print(f"[dim]✓ 节点完成:[/dim] [bold]{node_name}[/bold]")
        return

    with activate_tracker(tracker), tracker.track_segment():
        for part in graph.stream(
            graph_input,
            config=config,
            stream_mode=["tasks", "updates"],
            subgraphs=True,
            version="v2",
        ):
            kind = part["type"]
            data = part["data"]
            if kind == "tasks":
                if "result" in data or "error" in data:
                    has_error = bool(data.get("error"))
                    duration_ms = tracker.finish_node(
                        str(data["id"]), node_name=str(data["name"]), error=has_error
                    )
                    dur_label = f" ({duration_ms / 1000:.2f}s)" if duration_ms else ""
                    if has_error:
                        console.print(
                            f"[red]✗ 节点失败:[/red] [bold]{data['name']}[/bold]{dur_label}"
                        )
                    else:
                        console.print(
                            f"[dim]✓ 节点完成:[/dim] [bold]{data['name']}[/bold][dim]{dur_label}[/dim]"
                        )
                else:
                    tracker.start_node(str(data["id"]), str(data["name"]))


def _print_metrics_summary(metrics: dict[str, Any]) -> None:
    llm = metrics.get("llm") or {}
    total_sec = float(metrics.get("total_duration_ms", 0.0)) / 1000.0
    total_cost = float(metrics.get("total_cost", 0.0))
    currency = metrics.get("currency", "CNY")
    hit_rate = float(metrics.get("cache_hit_rate", 0.0)) * 100.0
    summary_text = (
        f"总执行耗时: [bold]{total_sec:.2f}s[/bold]  |  "
        f"LLM 调用: [bold]{llm.get('calls', 0)}[/bold] 次  |  "
        f"总 Token: [bold]{llm.get('total_tokens', 0):,}[/bold] "
        f"(输入 {llm.get('input_tokens', 0):,} / 输出 {llm.get('output_tokens', 0):,} / "
        f"缓存命中率 {hit_rate:.1f}%)  |  "
        f"估算费用: [bold green]{total_cost:.4f} {currency}[/bold green]"
    )
    console.print(Panel(summary_text, title="[bold cyan]运行可观测性与成本汇总[/bold cyan]"))

    nodes = metrics.get("nodes") or {}
    if nodes:
        node_table = Table(title="各节点耗时与 LLM 成本拆解")
        node_table.add_column("节点", style="cyan")
        node_table.add_column("执行次数", justify="right")
        node_table.add_column("耗时 (s)", justify="right")
        node_table.add_column("LLM 调用", justify="right")
        node_table.add_column("Token", justify="right")
        node_table.add_column(f"费用 ({currency})", justify="right", style="green")
        for node_name, stats in nodes.items():
            node_table.add_row(
                node_name,
                str(stats.get("calls", 0)),
                f"{float(stats.get('duration_ms', 0.0)) / 1000.0:.2f}",
                str(stats.get("llm_calls", 0)),
                f"{int(stats.get('total_tokens', 0)):,}",
                f"{float(stats.get('cost', 0.0)):.4f}",
            )
        console.print(node_table)

    tools = metrics.get("tools") or {}
    if tools:
        tool_table = Table(title="外部工具 / API 调用统计")
        tool_table.add_column("工具", style="magenta")
        tool_table.add_column("次数", justify="right")
        tool_table.add_column("失败", justify="right")
        tool_table.add_column("耗时 (s)", justify="right")
        tool_table.add_column(f"费用 ({currency})", justify="right", style="green")
        for tool_name, stats in tools.items():
            tool_table.add_row(
                tool_name,
                str(stats.get("calls", 0)),
                str(stats.get("errors", 0)),
                f"{float(stats.get('duration_ms', 0.0)) / 1000.0:.2f}",
                f"{float(stats.get('cost', 0.0)):.4f}",
            )
        console.print(tool_table)

    fallbacks = metrics.get("fallbacks") or []
    if fallbacks:
        console.print(
            f"[yellow]⚠ 本次运行发生 {len(fallbacks)} 次服务降级:[/yellow] "
            + "; ".join(
                f"{fb.get('service')}: {fb.get('from_provider')} -> {fb.get('to_provider')}"
                for fb in fallbacks[:5]
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep Research & Data Analysis Multi-Agent CLI (M1)"
    )
    parser.add_argument("query", nargs="?", help="调研主题或分析问题")
    parser.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="可选：附带的本地文件路径（PDF / Markdown / CSV）",
    )
    parser.add_argument("--thread-id", default=None, help="自定义会话线程 ID（用于断点恢复）")
    parser.add_argument(
        "--print-mermaid",
        action="store_true",
        help="仅打印 LangGraph 编译后的 Mermaid 拓扑图并退出",
    )
    args = parser.parse_args()

    settings = load_settings()

    if args.print_mermaid:
        from deep_research.memory.checkpointer import memory_checkpointer
        from deep_research.services.interfaces import ServiceContainer
        from deep_research.services.stubs import (
            StubCodeSandboxService,
            StubRAGService,
            StubSearchService,
        )

        # Dummy LLM object is enough to inspect compiled graph topology without an API key
        dummy_services = ServiceContainer(
            settings=settings,
            strong_llm=object(),  # type: ignore[arg-type]
            fast_llm=object(),  # type: ignore[arg-type]
            search=StubSearchService(),
            rag=StubRAGService(),
            sandbox=StubCodeSandboxService(),
        )
        graph = build_research_graph(dummy_services, checkpointer=memory_checkpointer())
        console.print(graph.get_graph().draw_mermaid())
        return

    query = args.query or console.input("[bold cyan]请输入你的深度调研/数据分析主题 > [/bold cyan]")
    thread_id = args.thread_id or f"run_{uuid.uuid4().hex[:8]}"
    tracker = RunMetricsTracker(run_id=thread_id, observability=settings.observability)
    callbacks = build_run_callbacks(tracker, settings)
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if callbacks:
        config["callbacks"] = callbacks

    services = create_services(settings)

    try:
        with sqlite_checkpointer(settings.env.sqlite_db_path) as checkpointer:
            graph = build_research_graph(services, checkpointer=checkpointer)
            console.print(f"[bold blue]启动多 Agent 调研任务[/bold blue] (thread_id={thread_id})")

            initial_state = {
                "user_query": query,
                "raw_file_paths": args.files,
            }
            _run_until_interrupt_or_end(graph, initial_state, config, tracker=tracker)

            # Resume loop for any HITL interrupt (Clarifier / Plan Approval)
            while True:
                payload = _extract_interrupt_payload(graph, config)
                if payload is None:
                    break
                user_reply = _prompt_hitl(payload)
                _run_until_interrupt_or_end(
                    graph, Command(resume=user_reply), config, tracker=tracker
                )

            final_state = graph.get_state(config).values
            report = final_state.get("final_report", "")
            console.print(Panel(Markdown(report), title="[bold green]最终研报输出[/bold green]"))

            metrics_snapshot = tracker.to_dict()
            _print_metrics_summary(metrics_snapshot)

            out_dir = Path("outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{thread_id}.md"
            out_file.write_text(report, encoding="utf-8")
            metrics_file = out_dir / f"{thread_id}.metrics.json"
            metrics_file.write_text(
                json.dumps(metrics_snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            console.print(f"[green]报告已保存至:[/green] {out_file.resolve()}")
            console.print(f"[green]统计已保存至:[/green] {metrics_file.resolve()}")
    finally:
        if hasattr(services.sandbox, "close"):
            services.sandbox.close()
        if hasattr(services.rag, "close"):
            services.rag.close()


if __name__ == "__main__":
    main()
