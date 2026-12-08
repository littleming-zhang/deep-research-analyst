"""Public HTTP contracts; graph state stays inside the research package."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from deep_research.core.schemas import SubTask


class RunOptions(BaseModel):
    enable_clarifier: bool | None = None
    enable_plan_approval: bool | None = None
    max_revisions: int | None = Field(default=None, ge=0, le=5)
    report_language: Literal["zh-CN", "en-US"] | None = None


class CreateRunRequest(BaseModel):
    query: str = Field(min_length=2, max_length=5000)
    options: RunOptions | None = None


class RetryRunRequest(BaseModel):
    auto_start: bool = True


class AttachFilesRequest(BaseModel):
    file_ids: list[str] = Field(min_length=1, max_length=50)


class ClarificationAnswer(BaseModel):
    question: str
    answer: str = ""
    selected: bool = True


class ResumeRequest(BaseModel):
    kind: Literal["clarification", "plan_approval"]
    answers: list[ClarificationAnswer] = Field(default_factory=list)
    additional_notes: str = ""
    approved: bool | None = None
    feedback: str = ""
    report_outline: list[str] | None = None
    plan_tasks: list[SubTask] | None = None

    def graph_value(self) -> str | dict:
        if self.kind == "clarification":
            lines = [
                f"{item.question}：{item.answer.strip()}"
                for item in self.answers
                if item.selected and item.answer.strip()
            ]
            if self.additional_notes.strip():
                lines.append(f"其他补充：{self.additional_notes.strip()}")
            return "\n".join(lines)
        if self.approved is None:
            raise ValueError("请确认计划，或填写重新规划意见")
        if not self.approved and not self.feedback.strip():
            raise ValueError("重新规划时请填写修改意见")
        return {
            "approved": self.approved,
            "feedback": self.feedback.strip(),
            "report_outline": self.report_outline,
            "plan_tasks": [task.model_dump() for task in self.plan_tasks]
            if self.plan_tasks is not None
            else None,
        }
