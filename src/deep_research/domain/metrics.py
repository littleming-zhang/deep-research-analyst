"""Semantic Metric Dictionary loader, validator, and traffic-light evaluator."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

TrafficLight = Literal["green", "yellow", "red"]
AggregationType = Literal["sum", "ratio_of_sums"]
MetricDirection = Literal["higher_is_better", "lower_is_better"]
ThresholdBasis = Literal[
    "absolute",
    "budget_attainment",
    "budget_diff_pct",
    "qoq_change",
    "qoq_diff_pct",
]
ThresholdOperator = Literal["lt", "gt"]


class TableSchemaSpec(BaseModel):
    """Expected table structure registered in the semantic layer."""

    filename: str
    description: str = ""
    primary_keys: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)


class MetricThreshold(BaseModel):
    """Traffic-light threshold specification for a metric."""

    basis: ThresholdBasis
    yellow: float
    red: float
    operator: ThresholdOperator

    def evaluate(self, value: float | None) -> TrafficLight:
        """Return green / yellow / red status for an observed comparison value."""
        if value is None:
            return "green"
        if self.operator == "lt":
            if value < self.red:
                return "red"
            if value < self.yellow:
                return "yellow"
            return "green"
        # operator == "gt"
        if value > self.red:
            return "red"
        if value > self.yellow:
            return "yellow"
        return "green"


class MetricDefinition(BaseModel):
    """Single canonical KPI definition inside the Metric Dictionary."""

    id: str
    name: str
    layer: str
    formula: str
    source_tables: list[str]
    aggregation: AggregationType
    unit: str
    direction: MetricDirection
    thresholds: MetricThreshold
    anti_confusion: str = ""


class MeanMaskingRule(BaseModel):
    """Rule detecting company-level healthy attainment masking regional/product collapse."""

    description: str = ""
    company_attainment_min: float = 0.95
    segment_attainment_max: float = 0.90
    segment_gap_wan_min: float = 100.0


class MonthlySpikeRule(BaseModel):
    """Rule detecting single-month expense/cost spikes against trailing 3-month baseline."""

    description: str = ""
    spike_ratio_min: float = 0.25
    spike_abs_wan_min: float = 25.0
    monitored_columns: list[str] = Field(
        default_factory=lambda: ["sales_expense_wan", "outsource_cost_wan"]
    )


class AtRiskKARule(BaseModel):
    """Rule identifying upcoming high-risk KA renewals in the next 90 days."""

    description: str = ""
    event_type: str = "upcoming_renewal"
    tier: str = "KA"
    max_health_score: int = 60
    min_p1_tickets_90d: int = 2


class MaterialityRules(BaseModel):
    """Global materiality rules used to filter noise and highlight material business anomalies."""

    mean_masking: MeanMaskingRule = Field(default_factory=MeanMaskingRule)
    monthly_spike: MonthlySpikeRule = Field(default_factory=MonthlySpikeRule)
    at_risk_ka: AtRiskKARule = Field(default_factory=AtRiskKARule)


class MetricDictionary(BaseModel):
    """Complete semantic layer configuration for an enterprise operations domain."""

    domain_id: str
    domain_name: str
    company_default: str = ""
    version: str = "1.0.0"
    currency: str = "万元"
    default_analysis_quarter: str = "2024Q3"
    tables: dict[str, TableSchemaSpec] = Field(default_factory=dict)
    materiality_rules: MaterialityRules = Field(default_factory=MaterialityRules)
    metrics: list[MetricDefinition] = Field(default_factory=list)

    def get_metric(self, metric_id: str) -> MetricDefinition:
        for item in self.metrics:
            if item.id == metric_id:
                return item
        raise KeyError(f"Unknown metric_id: {metric_id}")

    def metric_map(self) -> dict[str, MetricDefinition]:
        return {item.id: item for item in self.metrics}

    def format_prompt_summary(self) -> str:
        """Render a compact, unambiguous prompt block for Planner/Analyst/Verifier."""
        lines = [
            f"# 《{self.domain_name}指标口径字典》(v{self.version}，单位：{self.currency})",
            "所有数字计算必须严格遵循以下口径，严禁自由变更聚合方式或混用相似概念：",
        ]
        for m in self.metrics:
            lines.append(
                f"- **{m.name} (`{m.id}`)** [{m.layer}]：公式=`{m.formula}`"
                f" | 聚合=`{m.aggregation}` | 表={','.join(m.source_tables)}"
                f" | 防混淆：{m.anti_confusion}"
            )
        return "\n".join(lines)


def _default_metrics_path(domain_id: str = "saas_ops") -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "configs" / "domains" / domain_id / "metrics.yaml"


@lru_cache(maxsize=8)
def _load_cached(resolved_path: str) -> MetricDictionary:
    raw = yaml.safe_load(Path(resolved_path).read_text(encoding="utf-8"))
    return MetricDictionary.model_validate(raw)


def load_metric_dictionary(
    domain_id: str = "saas_ops",
    path: Path | str | None = None,
) -> MetricDictionary:
    """Load and validate a domain's MetricDictionary YAML."""
    target = Path(path) if path is not None else _default_metrics_path(domain_id)
    if not target.is_file():
        raise FileNotFoundError(f"Metric dictionary not found: {target}")
    return _load_cached(str(target.resolve()))
