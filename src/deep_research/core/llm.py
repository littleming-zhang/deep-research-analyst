"""LLM factory configured for DeepSeek (OpenAI-compatible) with tiered routing."""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from deep_research.core.config import AppSettings

T = TypeVar("T", bound=BaseModel)


class ChatModelProtocol(Protocol):
    """Minimal LLM protocol enabling effortless mock injection in unit tests."""

    def invoke(self, input: Any, **kwargs: Any) -> Any: ...

    def with_structured_output(self, schema: type[T], **kwargs: Any) -> Any: ...


class LLMFactory:
    """Creates tiered LLM clients (strong vs fast) from AppSettings."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

    def _build_client(self, model_name: str, temperature: float | None = None) -> ChatOpenAI:
        api_key = self._settings.env.deepseek_api_key
        if not api_key or api_key == "your_deepseek_api_key_here":
            raise ValueError(
                "未检测到有效的 DEEPSEEK_API_KEY。请在项目根目录的 .env 文件中填入你的 DeepSeek API Key。"
            )
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=self._settings.env.deepseek_base_url,
            temperature=self._settings.llm.temperature if temperature is None else temperature,
            timeout=self._settings.llm.timeout_seconds,
            max_retries=self._settings.llm.max_retries,
        )

    def get_strong_llm(self) -> ChatOpenAI:
        """Model for complex reasoning: Clarifier, Planner, Critic, Data Analyst, Writer."""
        return self._build_client(self._settings.env.strong_model)

    def get_fast_llm(self) -> ChatOpenAI:
        """Model for high-throughput extraction/compression: Web & RAG summarization."""
        return self._build_client(self._settings.env.fast_model)


def invoke_structured(
    llm: ChatModelProtocol,
    schema: type[T],
    messages: list[BaseMessage] | list[tuple[str, str]],
) -> T:
    """Invoke LLM with structured output using function_calling (DeepSeek-compatible)."""
    structured_llm = llm.with_structured_output(schema, method="function_calling")
    result = structured_llm.invoke(messages)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)
