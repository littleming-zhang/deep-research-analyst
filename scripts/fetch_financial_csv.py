"""Fetch real annual financial metrics (2022-2025) for the 5 A-share companies into an analysis-ready CSV.

Sources official public financial statement endpoints (Eastmoney F10 / Cninfo disclosed reports)
and writes `data/real_annual_reports/financial_metrics_5companies_2022_2025.csv` for use with
the Data Analyst agent (`data_analysis`) alongside the 15 annual report PDFs (`rag`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import httpx

COMPANIES: list[tuple[str, str, str, str]] = [
    ("688111", "SH688111", "金山办公", "软件与AI办公"),
    ("600588", "SH600588", "用友网络", "企业级ERP/SaaS"),
    ("002230", "SZ002230", "科大讯飞", "人工智能与大模型"),
    ("300750", "SZ300750", "宁德时代", "动力电池与储能"),
    ("600519", "SH600519", "贵州茅台", "白酒消费龙头"),
]

TARGET_YEARS = ("2022", "2023", "2024", "2025")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://emweb.securities.eastmoney.com/",
}


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or val == "--":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_yi(val: Any) -> float | None:
    """Convert CNY yuan to 100M CNY (亿元), rounded to 2 decimals."""
    num = _to_float(val)
    return round(num / 1e8, 2) if num is not None else None


def _fetch_f10_table(client: httpx.Client, endpoint: str, secucode_prefix: str) -> dict[str, dict[str, Any]]:
    """Fetch annual rows (REPORT_TYPE == '年报') keyed by fiscal year string."""
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/{endpoint}"
    params = {"type": "0", "code": secucode_prefix}
    resp = client.get(url, params=params, timeout=25.0)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data") or []
    by_year: dict[str, dict[str, Any]] = {}
    for row in rows:
        report_date = str(row.get("REPORT_DATE") or "")[:10]
        if not report_date.endswith("-12-31"):
            continue
        year = report_date[:4]
        if year in TARGET_YEARS and year not in by_year:
            by_year[year] = row
    return by_year


def _fetch_datacenter_statement(
    client: httpx.Client,
    report_name: str,
    stock_code: str,
    *,
    filter_report_type: bool = True,
) -> dict[str, dict[str, Any]]:
    """Fetch official annual statement rows from Eastmoney datacenter API."""
    url = "https://datacenter.eastmoney.com/securities/api/data/get"
    filt = f'(SECURITY_CODE="{stock_code}")'
    if filter_report_type:
        filt += '(REPORT_TYPE="年报")'
    params = {
        "type": report_name,
        "sty": "ALL",
        "filter": filt,
        "p": "1",
        "ps": "20",
        "sr": "-1",
        "st": "REPORT_DATE",
    }
    resp = client.get(url, params=params, timeout=25.0)
    resp.raise_for_status()
    data = resp.json()
    rows = ((data.get("result") or {}).get("data")) or []
    by_year: dict[str, dict[str, Any]] = {}
    for row in rows:
        report_date = str(row.get("REPORT_DATE") or "")[:10]
        if not report_date.endswith("-12-31"):
            continue
        year = report_date[:4]
        if year in TARGET_YEARS and year not in by_year:
            by_year[year] = row
    return by_year


def build_financial_csv(out_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with httpx.Client(headers=HEADERS, http2=False) as client:
        for code, _em_code, name, industry in COMPANIES:
            lrb = _fetch_datacenter_statement(
                client, "RPT_DMSK_FN_INCOME", code, filter_report_type=False
            )
            xjllb = _fetch_datacenter_statement(
                client, "RPT_DMSK_FN_CASHFLOW", code, filter_report_type=False
            )
            zcfzb = _fetch_datacenter_statement(
                client, "RPT_DMSK_FN_BALANCE", code, filter_report_type=False
            )
            zyzb = _fetch_datacenter_statement(
                client, "RPT_F10_FINANCE_MAINFINADATA", code, filter_report_type=False
            )
            rd_tbl = _fetch_datacenter_statement(
                client, "RPT_F10_FN_RESEARCH", code, filter_report_type=False
            ) if False else {}

            for year in TARGET_YEARS:
                inc = lrb.get(year) or {}
                cf = xjllb.get(year) or {}
                bal = zcfzb.get(year) or {}
                ind = zyzb.get(year) or {}
                if not inc and not ind:
                    continue

                rev_yuan = _to_float(
                    inc.get("TOTAL_OPERATE_INCOME")
                    or inc.get("OPERATE_INCOME")
                    or ind.get("TOTALOPERATEREVE")
                )
                cost_yuan = _to_float(inc.get("OPERATE_COST") or inc.get("TOTAL_OPERATE_COST"))
                gp_yuan = (
                    (rev_yuan - cost_yuan)
                    if (rev_yuan is not None and cost_yuan is not None)
                    else None
                )
                net_profit_yuan = _to_float(
                    inc.get("PARENT_NETPROFIT") or ind.get("PARENTNETPROFIT")
                )
                deduct_np_yuan = _to_float(
                    inc.get("DEDUCT_PARENT_NETPROFIT") or ind.get("KCFJCXSYJLR")
                )
                rd_yuan = _to_float(
                    inc.get("RESEARCH_EXPENSE")
                    or ind.get("RDEXPEND")
                    or (rd_tbl.get(year) or {}).get("RD_EXPENSE")
                )
                sales_exp_yuan = _to_float(inc.get("SALE_EXPENSE"))
                admin_exp_yuan = _to_float(inc.get("MANAGE_EXPENSE"))
                ocf_yuan = _to_float(cf.get("NETCASH_OPERATE") or ind.get("NETCASH_OPERATE_PK"))
                capex_yuan = _to_float(cf.get("CONSTRUCT_LONG_ASSET"))
                total_assets_yuan = _to_float(bal.get("TOTAL_ASSETS"))
                total_liab_yuan = _to_float(bal.get("TOTAL_LIABILITIES"))
                equity_parent_yuan = _to_float(bal.get("TOTAL_EQUITY"))
                ar_yuan = _to_float(bal.get("ACCOUNTS_RECE"))

                gross_margin = _to_float(ind.get("XSMLL"))
                if gross_margin is None and gp_yuan is not None and rev_yuan:
                    gross_margin = round((gp_yuan / rev_yuan) * 100.0, 2)
                net_margin = _to_float(ind.get("XSJLL"))
                if net_margin is None and net_profit_yuan is not None and rev_yuan:
                    net_margin = round((net_profit_yuan / rev_yuan) * 100.0, 2)
                rd_ratio = (
                    round((rd_yuan / rev_yuan) * 100.0, 2)
                    if (rd_yuan is not None and rev_yuan)
                    else None
                )
                roe = _to_float(ind.get("ROEJQ"))
                if roe is None and net_profit_yuan is not None and equity_parent_yuan:
                    roe = round((net_profit_yuan / equity_parent_yuan) * 100.0, 2)
                debt_ratio = _to_float(bal.get("DEBT_ASSET_RATIO") or ind.get("ZCFZL"))
                if debt_ratio is None and total_liab_yuan is not None and total_assets_yuan:
                    debt_ratio = round((total_liab_yuan / total_assets_yuan) * 100.0, 2)
                rev_yoy = _to_float(
                    ind.get("TOTALOPERATEREVETZ") or inc.get("TOTAL_OPERATE_INCOME_YOY")
                )
                np_yoy = _to_float(
                    ind.get("PARENTNETPROFITTZ") or inc.get("PARENT_NETPROFIT_YOY")
                )

                records.append(
                    {
                        "stock_code": code,
                        "company_name": name,
                        "industry": industry,
                        "fiscal_year": int(year),
                        "revenue_yi": _to_yi(rev_yuan),
                        "revenue_yoy_pct": round(rev_yoy, 2) if rev_yoy is not None else "",
                        "operating_cost_yi": _to_yi(cost_yuan),
                        "gross_profit_yi": _to_yi(gp_yuan),
                        "gross_margin_pct": round(gross_margin, 2) if gross_margin is not None else "",
                        "net_profit_parent_yi": _to_yi(net_profit_yuan),
                        "net_profit_yoy_pct": round(np_yoy, 2) if np_yoy is not None else "",
                        "deduct_net_profit_yi": _to_yi(deduct_np_yuan),
                        "net_margin_pct": round(net_margin, 2) if net_margin is not None else "",
                        "rd_expense_yi": _to_yi(rd_yuan),
                        "rd_ratio_pct": rd_ratio if rd_ratio is not None else "",
                        "sales_expense_yi": _to_yi(sales_exp_yuan),
                        "admin_expense_yi": _to_yi(admin_exp_yuan),
                        "operating_cashflow_yi": _to_yi(ocf_yuan),
                        "capex_yi": _to_yi(capex_yuan),
                        "accounts_receivable_yi": _to_yi(ar_yuan),
                        "total_assets_yi": _to_yi(total_assets_yuan),
                        "debt_to_asset_pct": round(debt_ratio, 2) if debt_ratio is not None else "",
                        "roe_weighted_pct": round(roe, 2) if roe is not None else "",
                    }
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise RuntimeError("未能获取到任何财务报表数据")
    fieldnames = list(records[0].keys())
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
    return records


def main() -> None:
    out_path = Path("data/real_annual_reports/financial_metrics_5companies_2022_2025.csv")
    records = build_financial_csv(out_path)
    print(f"✓ 已生成真实财务指标 CSV：{out_path}（共 {len(records)} 行）")
    for r in records:
        print(
            f"  {r['stock_code']} {r['company_name']:<5} {r['fiscal_year']} | "
            f"营收={r['revenue_yi']}亿 | 毛利率={r['gross_margin_pct']}% | "
            f"归母净利={r['net_profit_parent_yi']}亿 | 研发={r['rd_expense_yi']}亿({r['rd_ratio_pct']}%) | "
            f"经营现金流={r['operating_cashflow_yi']}亿"
        )
    summary_path = out_path.with_suffix(".meta.json")
    summary_path.write_text(
        json.dumps({"rows": len(records), "path": str(out_path.as_posix())}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
