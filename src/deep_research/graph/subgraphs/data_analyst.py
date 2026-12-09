"""Data Analyst specialist subgraph with bounded Code -> Execute -> Repair loop."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import (
    CodeGenOutput,
    EvidenceNote,
    GroundedClaim,
    SpecialistFindingOutput,
)
from deep_research.graph.state import DataAnalystState, SpecialistOutputState
from deep_research.prompts.researchers import (
    DATA_ANALYST_CODEGEN_SYSTEM_PROMPT,
    DATA_ANALYST_CODEGEN_USER_TEMPLATE,
    DATA_ANALYST_SUMMARY_SYSTEM_PROMPT,
    DATA_ANALYST_SUMMARY_USER_TEMPLATE,
)
from deep_research.services.interfaces import ServiceContainer


def build_data_analyst_subgraph(services: ServiceContainer):
    max_retries_default = services.settings.workflow.max_code_retries
    # 匹配目标CSV路径与表头
    def prepare_context(state: DataAnalystState) -> dict[str, Any]:
        task = state["task"]
        files = state.get("uploaded_files", [])
        target_set = set(task.target_file_ids)
        matched = [f for f in files if (not target_set or f.file_id in target_set)]

        input_file_map: dict[str, str] = {}
        context_lines: list[str] = []
        for f in matched:
            mount_name = f.filename
            if mount_name in input_file_map:
                mount_name = f"{f.file_id}_{f.filename}"
            input_file_map[mount_name] = f.file_path
            context_lines.append(
                f"- [{f.file_id}] 文件名: {f.filename} (沙箱只读路径: /workspace/data/{mount_name})\n"
                f"  {f.schema_preview}"
            )
        return {
            "input_file_paths": [f.file_path for f in matched],
            "input_file_map": input_file_map,
            "file_context": "\n".join(context_lines) if context_lines else "（未找到匹配数据表）",
            "code_retry_count": 0,
            "max_code_retries": state.get("max_code_retries", max_retries_default),
            "exec_stderr": "",
        }
    # strong_llm 写/修 Python 代码
    def generate_code(state: DataAnalystState) -> dict[str, Any]:
        task = state["task"]
        messages = [
            ("system", DATA_ANALYST_CODEGEN_SYSTEM_PROMPT),
            (
                "user",
                DATA_ANALYST_CODEGEN_USER_TEMPLATE.format(
                    task_id=task.task_id,
                    query=task.query,
                    file_context=state.get("file_context", ""),
                    last_stderr=state.get("exec_stderr", "") or "无",
                ),
            ),
        ]
        output = invoke_structured(services.strong_llm, CodeGenOutput, messages)
        return {"generated_code": output.python_code}
    # 沙箱运行代码，retry_count + 1
    def execute_code(state: DataAnalystState) -> dict[str, Any]:
        code = state.get("generated_code", "")
        retry_count = state.get("code_retry_count", 0) + 1
        try:
            mount_inputs = state.get("input_file_map") or state.get("input_file_paths", [])
            result = services.sandbox.execute(
                code,
                input_files=mount_inputs,
            )
            return {
                "exec_success": result.success,
                "exec_stdout": result.stdout,
                "exec_stderr": result.stderr,
                "chart_paths": result.generated_charts,
                "code_retry_count": retry_count,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "exec_success": False,
                "exec_stdout": "",
                "exec_stderr": f"Sandbox runtime error: {exc}",
                "chart_paths": [],
                "code_retry_count": retry_count,
            }

    def route_after_execution(
        state: DataAnalystState,
    ) -> Literal["generate_code", "summarize"]:
        if state.get("exec_success"):
            return "summarize"
        if state.get("code_retry_count", 0) < state.get("max_code_retries", max_retries_default):
            return "generate_code"
        return "summarize"
    # 根据真实 stdout 汇总精确指标 + 图表路径
    def summarize(state: DataAnalystState) -> dict[str, Any]:
        task = state["task"]
        source_id = f"data_{task.task_id}"
        target_ref = ", ".join(task.target_file_ids) or "uploaded_table"

        if not state.get("exec_success"):
            err_msg = state.get("exec_stderr", "未知执行错误")
            note = EvidenceNote(
                source_id=source_id,
                task_id=task.task_id,
                agent_type="data_analysis",
                source_ref=target_ref,
                key_findings=f"数据分析代码在重试 {state.get('code_retry_count', 0)} 次后仍执行失败。",
                raw_quotes=[err_msg[:300]],
                chart_paths=[],
                generated_code=state.get("generated_code", ""),
                status="error",
            )
            return {
                "research_notes": [note],
                "run_errors": [f"[data_analyst:{task.task_id}] 沙箱执行失败: {err_msg[:200]}"],
            }

        messages = [
            ("system", DATA_ANALYST_SUMMARY_SYSTEM_PROMPT),
            (
                "user",
                DATA_ANALYST_SUMMARY_USER_TEMPLATE.format(
                    task_id=task.task_id,
                    query=task.query,
                    exec_status="SUCCESS",
                    stdout=state.get("exec_stdout", ""),
                    stderr=state.get("exec_stderr", ""),
                    chart_paths=", ".join(state.get("chart_paths", [])) or "无",
                ),
            ),
        ]
        summary = invoke_structured(services.strong_llm, SpecialistFindingOutput, messages)
        quotes = summary.raw_quotes or [
            line.strip()
            for line in state.get("exec_stdout", "").splitlines()
            if line.strip()
        ][:12] or [state.get("exec_stdout", "")[:300]]
        grounded_claims = [
            GroundedClaim(
                claim_id=f"{source_id}_c{idx}",
                claim=q if len(q) <= 220 else q[:220] + "...",
                evidence_text=q,
                derived_reasoning=f"Python 沙箱代码执行输出（任务 {task.task_id}）",
                file_id=target_ref,
                chunk_id=f"stdout_{idx}",
                source_query=task.query,
            )
            for idx, q in enumerate(quotes, start=1)
            if q and q.strip()
        ]
        note = EvidenceNote(
            source_id=source_id,
            task_id=task.task_id,
            agent_type="data_analysis",
            source_ref=target_ref,
            key_findings=summary.key_findings,
            raw_quotes=quotes,
            grounded_claims=grounded_claims,
            chart_paths=state.get("chart_paths", []),
            generated_code=state.get("generated_code", ""),
            status=summary.status,
        )
        return {"research_notes": [note]}

    graph = StateGraph(DataAnalystState, output_schema=SpecialistOutputState)
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("generate_code", generate_code)
    graph.add_node("execute_code", execute_code)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "prepare_context")
    graph.add_edge("prepare_context", "generate_code")
    graph.add_edge("generate_code", "execute_code")
    graph.add_conditional_edges(
        "execute_code",
        route_after_execution,
        {"generate_code": "generate_code", "summarize": "summarize"},
    )
    graph.add_edge("summarize", END)
    return graph.compile()
