"""Public HTTP contracts; graph state stays inside the research package."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from deep_research.core.schemas import BizPlaybook, OutlineSection, SubTask, WorkflowMode


class RunOptions(BaseModel):
    enable_clarifier: bool | None = None
    enable_plan_approval: bool | None = None
    max_revisions: int | None = Field(default=None, ge=0, le=5)
    report_language: Literal["zh-CN", "en-US"] | None = None
    workflow_mode: WorkflowMode | None = None
    biz_playbook: BizPlaybook | None = None
    domain_id: str | None = None
    analysis_quarter: str | None = None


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
    bp_offline_notes: str = ""
    report_outline: list[str] | None = None
    outline_sections: list[OutlineSection] | None = None
    plan_tasks: list[SubTask] | None = None
    target_section_ids: list[str] = Field(default_factory=list)
    target_task_ids: list[str] = Field(default_factory=list)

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
            "bp_offline_notes": self.bp_offline_notes.strip(),
            "report_outline": self.report_outline,
            "outline_sections": [sec.model_dump() for sec in self.outline_sections]
            if self.outline_sections is not None
            else None,
            "plan_tasks": [task.model_dump() for task in self.plan_tasks]
            if self.plan_tasks is not None
            else None,
            "target_section_ids": self.target_section_ids,
            "target_task_ids": self.target_task_ids,
        }


class LoadDemoPackRequest(BaseModel):
    domain_id: str = "saas_ops"
    source_mode: Literal["sqlite", "csv"] = "sqlite"
    include_docs: bool = True


class AuditPreviewRequest(BaseModel):
    domain_id: str = "saas_ops"
    file_ids: list[str] = Field(min_length=1, max_length=50)


class WhatIfRequest(BaseModel):
    outsource_region: str = "华北"
    target_outsource_ratio: float = Field(default=0.12, ge=0.02, le=0.35)
    retain_ka_count: int = Field(default=4, ge=0, le=10)
    discount_region: str = "华北"
    target_discount_rate: float = Field(default=0.85, ge=0.65, le=0.98)


class SectionDrilldownRequest(BaseModel):
    section_title: str = Field(min_length=1, max_length=300)
    section_content: str = Field(default="", max_length=30000)
    question: str = Field(min_length=2, max_length=2000)
    offline_note: str = Field(default="", max_length=2000)
    rewrite_section: bool = False


class SelectionAnchorRequest(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    selected_text: str = Field(min_length=1, max_length=6000)
    prefix: str = Field(default="", max_length=300)
    suffix: str = Field(default="", max_length=300)
    section_title: str = Field(default="", max_length=300)


class SelectionChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(default="", max_length=12000)


class SelectionChatRequest(BaseModel):
    selections: list[SelectionAnchorRequest] = Field(default_factory=list, max_length=12)
    instruction: str = Field(min_length=1, max_length=3000)
    mode: Literal["auto", "ask", "edit"] = "auto"
    offline_note: str = Field(default="", max_length=2000)
    allow_web_search: bool = True
    history: list[SelectionChatMessage] = Field(default_factory=list, max_length=20)


class ApplyPatchItem(BaseModel):
    patch_id: str = Field(min_length=1, max_length=64)
    selection_id: str = Field(default="", max_length=64)
    section_title: str = Field(default="", max_length=300)
    original_text: str = Field(min_length=1, max_length=8000)
    replacement_text: str = Field(min_length=0, max_length=12000)
    context_before: str = Field(default="", max_length=300)
    context_after: str = Field(default="", max_length=300)


class ApplyPatchesRequest(BaseModel):
    patches: list[ApplyPatchItem] = Field(min_length=1, max_length=20)


class PptExportRequest(BaseModel):
    skill_id: str = Field(default="executive_navy", max_length=64)
    custom_prompt: str = Field(default="", max_length=2000)
    template_id: str | None = Field(default=None, max_length=64)
    slide_count: int | None = Field(default=None, ge=4, le=25)
    deck_override: dict | None = None
