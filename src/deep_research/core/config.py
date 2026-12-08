"""Configuration management combining .env secrets and configs/settings.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkflowSettings(BaseModel):
    max_revisions: int = Field(default=2, ge=0, le=5)
    max_code_retries: int = Field(default=3, ge=1, le=5)
    max_verify_retries: int = Field(default=2, ge=0, le=5)
    enable_clarifier: bool = True
    enable_plan_approval: bool = True


class SandboxSettings(BaseModel):
    mode: str = "docker"
    image: str = "deep-research-sandbox:latest"
    pool_size: int = Field(default=2, ge=0, le=8)
    timeout_seconds: int = Field(default=30, ge=2, le=300)
    memory_limit: str = "512m"
    cpu_limit: str = "1.0"
    pids_limit: int = Field(default=64, ge=8, le=512)
    max_output_chars: int = Field(default=4000, ge=500)
    chart_output_root: str = "outputs/charts"
    enable_ast_precheck: bool = True


class SearchSettings(BaseModel):
    mode: str = "tavily"
    enable_ddg_fallback: bool = True
    tavily_search_depth: str = "basic"
    max_queries_per_task: int = Field(default=3, ge=1, le=5)
    search_max_workers: int = Field(default=4, ge=1, le=8)
    max_results_per_query: int = Field(default=4, ge=1, le=10)
    top_k_after_dedup: int = Field(default=6, ge=1, le=15)
    max_results_per_domain: int = Field(default=2, ge=1, le=10)
    max_chars_per_result: int = Field(default=1600, ge=300)
    max_total_context_chars: int = Field(default=10000, ge=1000)
    enable_deep_fetch: bool = True
    enable_pdf_fetch: bool = True
    pdf_max_pages: int = Field(default=25, ge=1, le=100)
    enable_jina_reader_fallback: bool = False
    enable_primary_link_following: bool = True
    max_primary_links_per_hop: int = Field(default=2, ge=0, le=5)
    fetch_top_k: int = Field(default=3, ge=0, le=10)
    fetch_timeout_seconds: int = Field(default=12, ge=3, le=60)
    max_fetch_bytes: int = Field(default=2_000_000, ge=50_000, le=20_000_000)
    enable_web_rerank: bool = True
    web_chunk_size: int = Field(default=650, ge=200, le=2000)
    passages_per_page: int = Field(default=2, ge=1, le=5)
    max_search_hops: int = Field(default=2, ge=1, le=4)
    enable_credibility_boost: bool = True
    enable_time_decay: bool = True
    time_decay_half_life_days: int = Field(default=180, ge=7, le=1825)
    enable_content_dedup: bool = True
    content_dedup_threshold: float = Field(default=0.78, ge=0.5, le=0.98)
    enable_vertical_routing: bool = True
    enable_exa_search: bool = False
    blocked_domains: list[str] = Field(default_factory=lambda: ["pinterest.com", "quora.com"])
    timeout_seconds: int = Field(default=20, ge=5, le=90)
    max_retries: int = Field(default=2, ge=0, le=5)


class RAGSettings(BaseModel):
    mode: str = "hybrid"
    qdrant_path: str = "data/qdrant"
    collection_name: str = "research_docs"
    chunk_size: int = Field(default=500, ge=150, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=400)
    parent_chunk_size: int = Field(default=1100, ge=300, le=4000)
    child_chunk_size: int = Field(default=320, ge=100, le=1500)
    child_chunk_overlap: int = Field(default=60, ge=0, le=300)
    max_table_chunk_size: int = Field(default=1200, ge=400, le=6000)
    enable_parent_child: bool = True
    enable_contextual_prefix: bool = True
    enable_section_guides: bool = False
    section_guide_min_pages: int = Field(default=5, ge=3, le=30)
    enable_query_rewrite: bool = True
    max_sub_queries: int = Field(default=3, ge=1, le=5)
    max_retrieval_hops: int = Field(default=2, ge=1, le=4)
    enable_hop_early_exit: bool = True
    hop_early_exit_score: float = Field(default=0.90, ge=0.0, le=1.0)
    section_min_rerank_score: float = Field(default=0.45, ge=0.0, le=1.0)
    bm25_top_k: int = Field(default=12, ge=3, le=50)
    vector_top_k: int = Field(default=12, ge=3, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_top_k: int = Field(default=15, ge=3, le=50)
    final_top_k: int = Field(default=5, ge=1, le=20)
    enable_rerank: bool = True
    enable_advanced_pdf_parser: bool = True
    enable_vision_parser: bool = False
    vision_max_calls_per_doc: int = Field(default=15, ge=0, le=200)
    skip_page_roles: list[str] = Field(default_factory=lambda: ["cover", "toc", "references"])
    parsed_cache_dir: str = "data/parsed_cache"
    max_cached_files: int = Field(default=32, ge=1, le=500)
    timeout_seconds: int = Field(default=30, ge=5, le=120)


class LLMSettings(BaseModel):
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: int = Field(default=90, ge=10)
    max_retries: int = Field(default=2, ge=0)


class ReportSettings(BaseModel):
    language: str = "zh-CN"
    require_citations: bool = True


class ModelPricing(BaseModel):
    input_per_1m: float = Field(default=2.0, ge=0.0)
    cache_hit_per_1m: float = Field(default=0.2, ge=0.0)
    output_per_1m: float = Field(default=3.0, ge=0.0)


class ToolPricing(BaseModel):
    tavily_search: float = Field(default=0.036, ge=0.0)
    tavily_extract: float = Field(default=0.036, ge=0.0)
    exa_search: float = Field(default=0.036, ge=0.0)
    jina_reader: float = Field(default=0.0, ge=0.0)
    dashscope_embedding_per_1m: float = Field(default=0.5, ge=0.0)
    dashscope_rerank: float = Field(default=0.001, ge=0.0)
    dashscope_vision: float = Field(default=0.02, ge=0.0)


def _default_model_pricing() -> dict[str, ModelPricing]:
    return {
        "deepseek-chat": ModelPricing(input_per_1m=2.0, cache_hit_per_1m=0.2, output_per_1m=3.0),
        "deepseek-reasoner": ModelPricing(
            input_per_1m=2.0, cache_hit_per_1m=0.2, output_per_1m=3.0
        ),
        "default": ModelPricing(input_per_1m=2.0, cache_hit_per_1m=0.2, output_per_1m=3.0),
    }


class ObservabilitySettings(BaseModel):
    enabled: bool = True
    currency: str = "CNY"
    model_pricing: dict[str, ModelPricing] = Field(default_factory=_default_model_pricing)
    tool_pricing: ToolPricing = Field(default_factory=ToolPricing)
    enable_langfuse: bool = False


class EnvSettings(BaseSettings):
    """Environment-level secrets and endpoints loaded from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    strong_model: str = "deepseek-chat"
    fast_model: str = "deepseek-chat"
    tavily_api_key: str = ""
    exa_api_key: str = ""
    jina_api_key: str = ""
    dashscope_api_key: str = ""
    dashscope_embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_embedding_model: str = "text-embedding-v3"
    dashscope_rerank_model: str = "qwen3-rerank"
    dashscope_vision_model: str = "qwen-vl-plus"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    sqlite_db_path: str = "data/checkpoints.db"


class AppSettings(BaseModel):
    """Unified application settings."""

    env: EnvSettings = Field(default_factory=EnvSettings)
    workflow: WorkflowSettings = Field(default_factory=WorkflowSettings)
    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    report: ReportSettings = Field(default_factory=ReportSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def load_settings(
    config_path: str | Path = "configs/settings.yaml",
    env_file: str | Path = ".env",
) -> AppSettings:
    """Load merged YAML workflow config and .env credentials."""
    raw_yaml = _read_yaml(Path(config_path))
    env = EnvSettings(_env_file=str(env_file))  # type: ignore[call-arg]
    return AppSettings(
        env=env,
        workflow=WorkflowSettings(**raw_yaml.get("workflow", {})),
        sandbox=SandboxSettings(**raw_yaml.get("sandbox", {})),
        search=SearchSettings(**raw_yaml.get("search", {})),
        rag=RAGSettings(**raw_yaml.get("rag", {})),
        llm=LLMSettings(**raw_yaml.get("llm", {})),
        report=ReportSettings(**raw_yaml.get("report", {})),
        observability=ObservabilitySettings(**raw_yaml.get("observability", {})),
    )
