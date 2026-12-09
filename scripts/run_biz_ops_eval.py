"""CLI runner for the 4-dimension Enterprise Operations (FP&A) vertical benchmark.

Usage:
    .venv/Scripts/python.exe scripts/run_biz_ops_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path

from deep_research.eval.biz_ops_eval import run_biz_ops_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
OUT_DIR = REPO_ROOT / "outputs" / "eval" / "biz_ops_benchmark"


def main() -> None:
    report = run_biz_ops_benchmark(DOMAIN_DIR, domain_id="saas_ops", quarter="2024Q3")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary.json"
    md_path = OUT_DIR / "report.md"

    summary_path.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(report.to_markdown(), encoding="utf-8")

    print(f"Stage 1 Latency: {report.stage1_latency_ms:.1f} ms")
    print(f"Overall Score:   {report.overall_score * 100:.1f}%")
    for dim, sc in report.scores.items():
        print(f"  - {dim}: {sc * 100:.1f}%")
    print(f"Saved report:    {md_path}")


if __name__ == "__main__":
    main()
