"""Graph assembly factory with dependency injection."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from deep_research.core.config import AppSettings
from deep_research.core.llm import LLMFactory
from deep_research.graph.edges import (
    route_after_biz_stage1,
    route_after_clarifier,
    route_after_critic,
    route_after_plan_approval,
    route_after_preprocessor,
    route_after_verifier,
)
from deep_research.graph.nodes.biz_stage1 import make_biz_stage1_node
from deep_research.graph.nodes.clarifier import clarification_hitl_node, make_clarifier_node
from deep_research.graph.nodes.critic import make_critic_node
from deep_research.graph.nodes.planner import make_planner_node, plan_approval_hitl_node
from deep_research.graph.nodes.preprocessor import make_preprocessor_node
from deep_research.graph.nodes.verifier import make_verifier_node
from deep_research.graph.nodes.writer import make_writer_node
from deep_research.graph.state import ResearchState
from deep_research.graph.subgraphs.data_analyst import build_data_analyst_subgraph
from deep_research.graph.subgraphs.rag_researcher import build_rag_researcher_subgraph
from deep_research.graph.subgraphs.web_researcher import build_web_researcher_subgraph
from deep_research.services.interfaces import CodeSandboxService, ServiceContainer
from deep_research.services.rag import create_rag_service
from deep_research.services.sandbox import DockerWarmPoolSandbox
from deep_research.services.search import create_search_service
from deep_research.services.stubs import StubCodeSandboxService
from deep_research.services.web_fetcher import create_web_fetcher


def create_services(settings: AppSettings) -> ServiceContainer:
    """Wire DeepSeek LLMs + configured capability services (Docker sandbox & Tavily+DDG search)."""
    llm_factory = LLMFactory(settings)
    sb_cfg = settings.sandbox
    sandbox: CodeSandboxService
    if sb_cfg.mode == "docker":
        sandbox = DockerWarmPoolSandbox(
            image=sb_cfg.image,
            pool_size=sb_cfg.pool_size,
            timeout_seconds=sb_cfg.timeout_seconds,
            memory_limit=sb_cfg.memory_limit,
            cpu_limit=sb_cfg.cpu_limit,
            pids_limit=sb_cfg.pids_limit,
            max_output_chars=sb_cfg.max_output_chars,
            chart_output_root=sb_cfg.chart_output_root,
            enable_ast_precheck=sb_cfg.enable_ast_precheck,
            auto_warm=True,
        )
    else:
        sandbox = StubCodeSandboxService()

    rag_service = create_rag_service(settings)
    shared_reranker = getattr(rag_service, "reranker", None)
    web_fetcher = create_web_fetcher(settings, reranker=shared_reranker)

    return ServiceContainer(
        settings=settings,
        strong_llm=llm_factory.get_strong_llm(),
        fast_llm=llm_factory.get_fast_llm(),
        search=create_search_service(settings),
        rag=rag_service,
        sandbox=sandbox,
        web_fetcher=web_fetcher,
    )


# Backward-compatible alias
create_m1_services = create_services


def build_research_graph(services: ServiceContainer, checkpointer: Any = None):
    """Assemble and compile the complete Deep Research & Data Analysis StateGraph."""
    builder = StateGraph(ResearchState)

    # Main orchestration nodes
    builder.add_node("preprocessor", make_preprocessor_node(services))
    builder.add_node("biz_stage1", make_biz_stage1_node(services))
    builder.add_node("clarifier", make_clarifier_node(services))
    builder.add_node("clarification_hitl", clarification_hitl_node)
    builder.add_node("planner", make_planner_node(services))
    builder.add_node("plan_approval_hitl", plan_approval_hitl_node)
    builder.add_node("critic", make_critic_node(services))
    builder.add_node("writer", make_writer_node(services))
    builder.add_node("verifier", make_verifier_node(services))

    # Isolated specialist subgraphs (invoked dynamically in parallel via Send)
    builder.add_node("web_researcher", build_web_researcher_subgraph(services))
    builder.add_node("rag_researcher", build_rag_researcher_subgraph(services))
    builder.add_node("data_analyst", build_data_analyst_subgraph(services))

    # Linear & conditional edges
    builder.add_edge(START, "preprocessor")
    builder.add_conditional_edges(
        "preprocessor",
        route_after_preprocessor,
        {"biz_stage1": "biz_stage1", "clarifier": "clarifier"},
    )
    builder.add_conditional_edges(
        "biz_stage1",
        route_after_biz_stage1,
        {"clarifier": "clarifier", "planner": "planner"},
    )

    builder.add_conditional_edges(
        "clarifier",
        route_after_clarifier,
        {"clarification_hitl": "clarification_hitl", "planner": "planner"},
    )
    builder.add_edge("clarification_hitl", "planner")
    builder.add_edge("planner", "plan_approval_hitl")

    builder.add_conditional_edges(
        "plan_approval_hitl",
        route_after_plan_approval,
        ["planner", "critic", "web_researcher", "rag_researcher", "data_analyst"],
    )

    # Fan-In: all parallel specialist subgraphs converge into Critic
    builder.add_edge("web_researcher", "critic")
    builder.add_edge("rag_researcher", "critic")
    builder.add_edge("data_analyst", "critic")

    # Bounded Critic reflection loop or proceed to Writer
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        ["writer", "web_researcher", "rag_researcher", "data_analyst"],
    )

    builder.add_edge("writer", "verifier")
    builder.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {"writer": "writer", END: END},
    )

    return builder.compile(checkpointer=checkpointer)
