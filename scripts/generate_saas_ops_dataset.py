"""Deterministic enterprise-scale generator for NebulaCloud (星云数科) SaaS Ops dataset.

Generates ~15,000+ tightly reconciled rows mirroring a real mid-size (~1.8B RMB/yr ARR) B2B SaaS
enterprise data warehouse across 9 relational tables:
  1. dim_customers.csv                  (~420 enterprise accounts)
  2. budget_targets.csv                 (2024-01..2024-12 monthly Budget & Forecast, 144 rows)
  3. delivery_projects.csv              (implementation projects, mandays & outsource, ~650 rows)
  4. gl_financial_entries.csv           (ERP General Ledger journal entries, ~3,000+ rows)
  5. financial_monthly.csv              (strictly aggregated from GL + AR, 252 rows)
  6. customer_contracts.csv             (CRM full-lifecycle contract ledger 2023Q1..2024Q4, ~1,600 rows)
  7. ar_invoices.csv                    (ERP billing, collections & AR aging, ~2,200 rows)
  8. product_usage_tickets_monthly.csv  (monthly seat usage, P1/P2 tickets & health, ~7,500+ rows)
  9. org_headcount.csv                  (monthly regional department HC & payroll, 84 rows)

Plus:
  - Read-only SQLite database `data/domains/saas_ops/nebula_cloud.db` (9 tables + 4 views)
  - Ground-truth verification snapshot `data/domains/saas_ops/ground_truth.json`

Usage:
    .venv/Scripts/python.exe scripts/generate_saas_ops_dataset.py
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from deep_research.domain.metrics import load_metric_dictionary

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
TABLES_DIR = DOMAIN_DIR / "tables"
DB_PATH = DOMAIN_DIR / "nebula_cloud.db"
GROUND_TRUTH_PATH = DOMAIN_DIR / "ground_truth.json"

REGIONS = ["华东", "华北", "华南", "西南"]
PRODUCTS = ["企业SaaS", "数据中台", "AI分析插件"]
TIERS = ["KA", "Mid-Market", "SMB"]
INDUSTRIES = ["智能制造", "现代物流", "零售快消", "金融科技", "生物医药", "能源化工", "互联网服务", "汽车及零部件"]
CHANNELS = ["直销", "渠道代理", "生态伙伴"]

CITIES_BY_REGION = {
    "华东": ["上海", "杭州", "南京", "苏州", "宁波", "无锡"],
    "华北": ["北京", "天津", "济南", "青岛", "石家庄", "太原"],
    "华南": ["深圳", "广州", "厦门", "佛山", "东莞", "福州"],
    "西南": ["成都", "重庆", "昆明", "贵阳"],
}
SALES_OWNERS = {
    "华东": ["林致远", "陈思涵", "周明哲", "许嘉宁", "沈浩然", "顾清雅"],
    "华北": ["赵建国", "王凯文", "刘峻峰", "孙博雅", "马天宇"],
    "华南": ["黄志强", "吴佩珊", "郑泽宇", "何俊杰"],
    "西南": ["唐子轩", "罗诗琪", "曾宇航"],
}
CSM_OWNERS = {
    "华东": ["苏婉清", "陆景深", "叶知秋"],
    "华北": ["高明朗", "韩雪梅", "宋振华"],
    "华南": ["梁嘉怡", "钟文博"],
    "西南": ["邓晨曦", "彭嘉豪"],
}

ACTUAL_QUARTERS = [
    ("2023Q1", ["2023-01", "2023-02", "2023-03"]),
    ("2023Q2", ["2023-04", "2023-05", "2023-06"]),
    ("2023Q3", ["2023-07", "2023-08", "2023-09"]),
    ("2023Q4", ["2023-10", "2023-11", "2023-12"]),
    ("2024Q1", ["2024-01", "2024-02", "2024-03"]),
    ("2024Q2", ["2024-04", "2024-05", "2024-06"]),
    ("2024Q3", ["2024-07", "2024-08", "2024-09"]),
]
ALL_2024_QUARTERS = [
    ("2024Q1", ["2024-01", "2024-02", "2024-03"]),
    ("2024Q2", ["2024-04", "2024-05", "2024-06"]),
    ("2024Q3", ["2024-07", "2024-08", "2024-09"]),
    ("2024Q4", ["2024-10", "2024-11", "2024-12"]),
]
MONTH_WEIGHTS = [0.31, 0.33, 0.36]
AS_OF_DATE = dt.date(2024, 9, 30)


def _r2(val: float) -> float:
    return round(float(val), 2)


def _r4(val: float) -> float:
    return round(float(val), 4)


# ---------------------------------------------------------------------------
# 1. Customer Master Dimension (420 realistic enterprise customers)
# ---------------------------------------------------------------------------


def _build_dim_customers(rng: random.Random) -> list[dict[str, Any]]:
    """Create 420 enterprise accounts including all named storyline accounts."""
    named_accounts = [
        # 2 North churned flagship KAs (Plotline 2)
        ("CUST-N-001", "中辰物流集团", "现代物流", "华北", "北京", "KA", "5000+", "2021-08-15", "直销", "赵建国", "高明朗"),
        ("CUST-N-002", "京华智造科技", "智能制造", "华北", "天津", "KA", "2000-5000", "2022-08-20", "直销", "王凯文", "韩雪梅"),
        # 3 North unapproved heavy-custom Data Platform projects (Plotline 1)
        ("CUST-N-003", "华北钢铁数联", "能源化工", "华北", "石家庄", "KA", "5000+", "2024-07-08", "直销", "赵建国", "高明朗"),
        ("CUST-N-004", "渤海港口物流", "现代物流", "华北", "青岛", "KA", "2000-5000", "2024-07-18", "直销", "王凯文", "韩雪梅"),
        ("CUST-N-005", "燕京医药供应链", "生物医药", "华北", "北京", "Mid-Market", "500-2000", "2024-08-02", "直销", "刘峻峰", "宋振华"),
        # 5 Q4 At-Risk upcoming renewal KAs (Plotline 2 proactive watch)
        ("CUST-N-011", "宏远冷链物流", "现代物流", "华北", "北京", "KA", "2000-5000", "2022-10-28", "直销", "赵建国", "高明朗"),
        ("CUST-N-012", "北方精工装备", "智能制造", "华北", "济南", "KA", "2000-5000", "2022-11-15", "直销", "王凯文", "韩雪梅"),
        ("CUST-N-013", "天合新能源科技", "能源化工", "华北", "天津", "KA", "5000+", "2021-11-24", "直销", "刘峻峰", "宋振华"),
        ("CUST-S-014", "岭南商贸控股", "零售快消", "华南", "广州", "KA", "2000-5000", "2022-12-08", "直销", "黄志强", "梁嘉怡"),
        ("CUST-E-015", "沪上医药流通", "生物医药", "华东", "上海", "KA", "5000+", "2021-12-19", "直销", "林致远", "苏婉清"),
        # 4 East benchmark upsell KAs (Plotline 3)
        ("CUST-E-001", "长三角精密制造", "智能制造", "华东", "苏州", "KA", "5000+", "2021-07-12", "直销", "林致远", "苏婉清"),
        ("CUST-E-002", "申通云链零售", "零售快消", "华东", "上海", "KA", "2000-5000", "2022-07-25", "直销", "陈思涵", "陆景深"),
        ("CUST-E-003", "江浙金服数科", "金融科技", "华东", "杭州", "KA", "2000-5000", "2022-08-10", "直销", "周明哲", "叶知秋"),
        ("CUST-E-004", "海韵生命科学", "生物医药", "华东", "南京", "KA", "1000-2000", "2022-09-05", "直销", "许嘉宁", "苏婉清"),
    ]

    customers: list[dict[str, Any]] = []
    for rec in named_accounts:
        customers.append(
            {
                "customer_id": rec[0],
                "customer_name": rec[1],
                "industry": rec[2],
                "region": rec[3],
                "city": rec[4],
                "tier": rec[5],
                "employee_band": rec[6],
                "acquired_date": rec[7],
                "channel": rec[8],
                "account_owner": rec[9],
                "csm_owner": rec[10],
            }
        )

    prefixes = {
        "华东": ["申城", "姑苏", "钱塘", "金陵", "甬港", "太湖", "浦江", "扬子", "明珠", "华润", "东方", "江海"],
        "华北": ["燕赵", "津门", "齐鲁", "渤海", "恒岳", "国泰", "中联", "长城", "京津", "太行", "华泰", "海河"],
        "华南": ["粤海", "鹏城", "珠江", "南粤", "羊城", "深湾", "榕城", "鹭岛", "南海", "越秀", "前海", "岭东"],
        "西南": ["锦城", "巴渝", "天府", "蜀道", "蓉城", "渝州", "云贵", "峨眉", "嘉陵", "岷江"],
    }
    middles = ["云智", "数科", "精工", "供应链", "新零售", "医药", "智造", "信息", "装备", "能源", "物流", "互联"]
    suffixes = ["集团", "股份", "科技", "实业", "有限公司"]
    emp_by_tier = {"KA": "2000-5000", "Mid-Market": "500-2000", "SMB": "100-500"}

    # Fill remaining 406 accounts across 4 regions (total = 420)
    region_targets = {"华东": 155, "华北": 115, "华南": 88, "西南": 48}
    reg_code = {"华东": "E", "华北": "N", "华南": "S", "西南": "W"}
    used_names = {c["customer_name"] for c in customers}

    for region, count in region_targets.items():
        for i in range(1, count + 1):
            cid = f"CUST-{reg_code[region]}-{100 + i:03d}"
            tier = "KA" if i <= int(count * 0.16) else ("Mid-Market" if i <= int(count * 0.48) else "SMB")
            # Build unique realistic Chinese enterprise name
            p = prefixes[region][i % len(prefixes[region])]
            m = middles[(i * 3 + len(region)) % len(middles)]
            s = suffixes[i % len(suffixes)]
            cname = f"{p}{m}{s}"
            if cname in used_names:
                cname = f"{p}{m}{i:02d}{s}"
            used_names.add(cname)

            acq_year = rng.choice([2021, 2022, 2023, 2024])
            acq_month = rng.randint(1, 9 if acq_year == 2024 else 12)
            acq_day = rng.randint(1, 28)
            channel = "直销" if tier == "KA" else rng.choices(CHANNELS, weights=[0.65, 0.25, 0.10])[0]

            customers.append(
                {
                    "customer_id": cid,
                    "customer_name": cname,
                    "industry": INDUSTRIES[(i + len(region)) % len(INDUSTRIES)],
                    "region": region,
                    "city": CITIES_BY_REGION[region][i % len(CITIES_BY_REGION[region])],
                    "tier": tier,
                    "employee_band": emp_by_tier[tier],
                    "acquired_date": f"{acq_year}-{acq_month:02d}-{acq_day:02d}",
                    "channel": channel,
                    "account_owner": SALES_OWNERS[region][i % len(SALES_OWNERS[region])],
                    "csm_owner": CSM_OWNERS[region][i % len(CSM_OWNERS[region])],
                }
            )
    return customers


# ---------------------------------------------------------------------------
# 2. Monthly Budget & Forecast Targets (2024-01..2024-12 = 144 rows)
# ---------------------------------------------------------------------------


def _build_budget_targets() -> list[dict[str, Any]]:
    """Build 2024 monthly budgets & mid-year forecasts across 4 regions x 3 products."""
    # Quarterly revenue budgets (wan) for 2024Q1..2024Q4
    q_rev_plan: dict[tuple[str, str], list[float]] = {
        ("华东", "企业SaaS"): [980.0, 1050.0, 1120.0, 1230.0],
        ("华东", "数据中台"): [490.0, 525.0, 560.0, 615.0],
        ("华东", "AI分析插件"): [140.0, 160.0, 180.0, 210.0],
        ("华北", "企业SaaS"): [720.0, 765.0, 810.0, 870.0],
        ("华北", "数据中台"): [560.0, 595.0, 630.0, 690.0],
        ("华北", "AI分析插件"): [65.0, 75.0, 85.0, 95.0],
        ("华南", "企业SaaS"): [450.0, 480.0, 510.0, 555.0],
        ("华南", "数据中台"): [295.0, 315.0, 335.0, 365.0],
        ("华南", "AI分析插件"): [45.0, 52.0, 60.0, 70.0],
        ("西南", "企业SaaS"): [165.0, 180.0, 195.0, 215.0],
        ("西南", "数据中台"): [105.0, 115.0, 125.0, 140.0],
        ("西南", "AI分析插件"): [15.0, 20.0, 25.0, 30.0],
    }
    gm_target: dict[tuple[str, str], float] = {
        ("华东", "企业SaaS"): 0.795,
        ("华东", "数据中台"): 0.625,
        ("华东", "AI分析插件"): 0.860,
        ("华北", "企业SaaS"): 0.775,
        ("华北", "数据中台"): 0.605,
        ("华北", "AI分析插件"): 0.840,
        ("华南", "企业SaaS"): 0.775,
        ("华南", "数据中台"): 0.600,
        ("华南", "AI分析插件"): 0.840,
        ("西南", "企业SaaS"): 0.760,
        ("西南", "数据中台"): 0.585,
        ("西南", "AI分析插件"): 0.820,
    }
    sales_ratio_target: dict[tuple[str, str], float] = {
        ("华东", "企业SaaS"): 0.220,
        ("华东", "数据中台"): 0.240,
        ("华东", "AI分析插件"): 0.180,
        ("华北", "企业SaaS"): 0.260,
        ("华北", "数据中台"): 0.270,
        ("华北", "AI分析插件"): 0.220,
        ("华南", "企业SaaS"): 0.275,
        ("华南", "数据中台"): 0.285,
        ("华南", "AI分析插件"): 0.230,
        ("西南", "企业SaaS"): 0.300,
        ("西南", "数据中台"): 0.310,
        ("西南", "AI分析插件"): 0.250,
    }
    q_new_cust_plan: dict[tuple[str, str], list[int]] = {
        ("华东", "企业SaaS"): [12, 13, 14, 15],
        ("华东", "数据中台"): [6, 6, 7, 8],
        ("华东", "AI分析插件"): [4, 5, 6, 7],
        ("华北", "企业SaaS"): [9, 10, 10, 11],
        ("华北", "数据中台"): [6, 6, 7, 8],
        ("华北", "AI分析插件"): [2, 3, 3, 4],
        ("华南", "企业SaaS"): [6, 7, 8, 9],
        ("华南", "数据中台"): [4, 4, 5, 6],
        ("华南", "AI分析插件"): [2, 2, 3, 3],
        ("西南", "企业SaaS"): [3, 4, 4, 5],
        ("西南", "数据中台"): [2, 2, 3, 3],
        ("西南", "AI分析插件"): [1, 1, 2, 2],
    }
    ndr_target = {
        "企业SaaS": 1.07,
        "数据中台": 1.04,
        "AI分析插件": 1.15,
    }

    rows: list[dict[str, Any]] = []
    for q_idx, (quarter, months) in enumerate(ALL_2024_QUARTERS):
        for region in REGIONS:
            for product in PRODUCTS:
                key = (region, product)
                q_rev = q_rev_plan[key][q_idx]
                q_nc = q_new_cust_plan[key][q_idx]
                gm = gm_target[key]
                sr = sales_ratio_target[key]

                m_revs = [_r2(q_rev * w) for w in MONTH_WEIGHTS]
                m_revs[2] = _r2(q_rev - m_revs[0] - m_revs[1])

                m_ncs = [q_nc // 3, q_nc // 3, q_nc - 2 * (q_nc // 3)]

                # Forecast slightly revised upward in East & downward in North after H1
                fc_mult = 1.02 if (q_idx >= 2 and region == "华东") else (0.98 if (q_idx >= 2 and region == "华北") else 1.0)

                for m_idx, month in enumerate(months):
                    m_rev = m_revs[m_idx]
                    m_gp = _r2(m_rev * gm)
                    rows.append(
                        {
                            "month": month,
                            "quarter": quarter,
                            "region": region,
                            "product_line": product,
                            "budget_revenue_wan": m_rev,
                            "forecast_revenue_wan": _r2(m_rev * fc_mult),
                            "budget_gross_profit_wan": m_gp,
                            "budget_gross_margin": _r4(m_gp / m_rev),
                            "budget_sales_expense_wan": _r2(m_rev * sr),
                            "budget_new_customers": m_ncs[m_idx],
                            "budget_ndr": ndr_target[product],
                        }
                    )
    return rows


# ---------------------------------------------------------------------------
# 3. Delivery Projects (bottom-up source of truth for GL 5003 Outsource Cost!)
# ---------------------------------------------------------------------------


def _build_delivery_projects(
    rng: random.Random,
    customers: list[dict[str, Any]],
    q_rev_actuals: dict[tuple[str, str], list[float]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], float]]:
    """Generate ~630 delivery projects whose outsource_cost_wan reconciles 100% with GL 5003."""
    custs_by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in customers:
        custs_by_reg[c["region"]].append(c)

    outsource_ratio_profile: dict[tuple[str, str], float] = {
        ("华东", "企业SaaS"): 0.024,
        ("华东", "数据中台"): 0.082,
        ("华东", "AI分析插件"): 0.015,
        ("华北", "企业SaaS"): 0.036,
        ("华北", "数据中台"): 0.112,
        ("华北", "AI分析插件"): 0.020,
        ("华南", "企业SaaS"): 0.035,
        ("华南", "数据中台"): 0.098,
        ("华南", "AI分析插件"): 0.020,
        ("西南", "企业SaaS"): 0.042,
        ("西南", "数据中台"): 0.105,
        ("西南", "AI分析插件"): 0.022,
    }
    vendors_by_region = {
        "华东": ["沪联软件外包", "苏软交付科技"],
        "华北": ["华智外包科技", "京科人力服务"],
        "华南": ["深信外包服务", "粤软交付伙伴"],
        "西南": ["蓉创软件外包"],
    }

    projects: list[dict[str, Any]] = []
    # Exact outsource sum by (quarter, region, product_line) so GL 5003 matches 100%
    outsource_totals: dict[tuple[str, str, str], float] = defaultdict(float)
    p_seq = 1

    named_north_overruns = [
        # 3 unapproved heavy-custom North Data Platform projects in 2024Q3
        # Planned total = 110 mandays; Actual total = 235 mandays (2.14x); Outsource = 135 mandays @ 2800 = 37.8 wan?
        # Wait: let's size realistic enterprise project mandays so total North Data Platform outsource == ~152 wan!
        # E.g. 3 large flagship projects: planned 120/110/90 = 320 mandays -> actual total 685 mandays (2.14x),
        # of which outsource = 185 + 160 + 115 = 460 mandays @ 2,800 yuan/day = 128.80 wan!
        # Plus 3 regular projects (~26 wan) -> Total North Data Platform outsource = ~154.8 wan (~31.6% of 490 wan rev)!
        ("PRJ-2024Q3-N01", "CTR-2024Q3-N003", "CUST-N-003", "华北钢铁数联", 120, 80, 185, "华智外包科技", 2800, "验收卡壳"),
        ("PRJ-2024Q3-N02", "CTR-2024Q3-N004", "CUST-N-004", "渤海港口物流", 110, 75, 160, "华智外包科技", 2800, "延期交付"),
        ("PRJ-2024Q3-N03", "CTR-2024Q3-N005", "CUST-N-005", "燕京医药供应链", 90, 70, 115, "京科人力服务", 2800, "延期交付"),
    ]

    for q_idx, (quarter, _) in enumerate(ACTUAL_QUARTERS):
        for region in REGIONS:
            reg_custs = custs_by_reg[region]
            for product in PRODUCTS:
                rev = q_rev_actuals[(region, product)][q_idx]
                ratio = outsource_ratio_profile[(region, product)]
                if quarter == "2024Q3":
                    if (region, product) == ("华东", "企业SaaS"):
                        ratio = 0.020
                    elif (region, product) == ("华东", "数据中台"):
                        ratio = 0.076
                    elif (region, product) == ("华东", "AI分析插件"):
                        ratio = 0.012
                    elif (region, product) == ("华北", "企业SaaS"):
                        ratio = 0.105
                    elif (region, product) == ("华北", "数据中台"):
                        ratio = 0.316  # Drives North Data Platform outsource to ~155 wan (31.6%)!

                target_outsource_wan = _r2(rev * ratio)

                # Special exact injection for 2024Q3 华北-数据中台
                remaining_outsource = target_outsource_wan
                if quarter == "2024Q3" and region == "华北" and product == "数据中台":
                    for pid, ctr_id, cid, cname, plan_d, int_d, out_d, vendor, rate, st in named_north_overruns:
                        cost_w = _r2(out_d * rate / 10000.0)
                        projects.append(
                            {
                                "project_id": pid,
                                "contract_id": ctr_id,
                                "customer_id": cid,
                                "customer_name": cname,
                                "region": region,
                                "product_line": product,
                                "quarter": quarter,
                                "is_custom_heavy": "True",
                                "vp_approved": "False",  # Violated AI-2024Q2-02!
                                "planned_mandays": plan_d,
                                "actual_internal_mandays": int_d,
                                "outsource_mandays": out_d,
                                "outsource_vendor": vendor,
                                "outsource_unit_cost_yuan": rate,
                                "outsource_cost_wan": cost_w,
                                "delivery_status": st,
                            }
                        )
                        outsource_totals[(quarter, region, product)] += cost_w
                        remaining_outsource = max(0.0, _r2(remaining_outsource - cost_w))

                # Number of standard projects per segment-quarter (~6-12)
                n_proj = {"企业SaaS": 8, "数据中台": 6, "AI分析插件": 5}[product]
                if region == "西南":
                    n_proj = max(3, n_proj - 3)
                if quarter == "2024Q3" and region == "华北" and product == "数据中台":
                    n_proj = 4  # Remaining regular projects

                unit_rate = 1800 if product != "数据中台" else 2000
                if quarter == "2024Q3" and region == "华北":
                    unit_rate = 2400

                total_out_days = max(0, round(remaining_outsource * 10000.0 / unit_rate))
                # Split outsource mandays across projects
                weights = [rng.uniform(0.6, 1.5) for _ in range(n_proj)]
                w_sum = sum(weights)
                alloc_days = [round(total_out_days * w / w_sum) for w in weights]
                diff_days = total_out_days - sum(alloc_days)
                alloc_days[0] = max(0, alloc_days[0] + diff_days)

                for i in range(n_proj):
                    cust = reg_custs[(q_idx * 17 + i * 7 + p_seq) % len(reg_custs)]
                    out_d = alloc_days[i]
                    cost_w = _r2(out_d * unit_rate / 10000.0)
                    base_plan = {"企业SaaS": rng.randint(12, 26), "数据中台": rng.randint(25, 55), "AI分析插件": rng.randint(6, 14)}[product]
                    # Regular projects stay near planned mandays (only slight normal variance)
                    actual_int = max(4, base_plan - out_d + rng.randint(-2, 4))
                    is_custom = "True" if (quarter == "2024Q3" and region == "华北" and i < 2 and out_d >= 20) else "False"
                    vp_ok = "False" if (is_custom == "True" and region == "华北" and quarter == "2024Q3") else "True"
                    status = "按期验收"
                    if (quarter == "2024Q3" and region == "华北" and is_custom == "True") or rng.random() < 0.08:
                        status = "延期交付"

                    projects.append(
                        {
                            "project_id": f"PRJ-{quarter}-{p_seq:04d}",
                            "contract_id": f"CTR-{quarter}-P{p_seq:04d}",
                            "customer_id": cust["customer_id"],
                            "customer_name": cust["customer_name"],
                            "region": region,
                            "product_line": product,
                            "quarter": quarter,
                            "is_custom_heavy": is_custom,
                            "vp_approved": vp_ok,
                            "planned_mandays": base_plan,
                            "actual_internal_mandays": actual_int,
                            "outsource_mandays": out_d,
                            "outsource_vendor": vendors_by_region[region][i % len(vendors_by_region[region])] if out_d > 0 else "无外包",
                            "outsource_unit_cost_yuan": unit_rate if out_d > 0 else 0,
                            "outsource_cost_wan": cost_w,
                            "delivery_status": status,
                        }
                    )
                    outsource_totals[(quarter, region, product)] = _r2(
                        outsource_totals[(quarter, region, product)] + cost_w
                    )
                    p_seq += 1

    return projects, outsource_totals


# ---------------------------------------------------------------------------
# 4. ERP General Ledger Entries (~3,000+ rows) + Aggregated financial_monthly (252 rows)
# ---------------------------------------------------------------------------


def _build_gl_and_financial_monthly(
    q_rev_actuals: dict[tuple[str, str], list[float]],
    outsource_totals: dict[tuple[str, str, str], float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate ERP GL entries across 10 accounts, then strictly aggregate financial_monthly."""
    base_ratios: dict[tuple[str, str], dict[str, float]] = {
        ("华东", "企业SaaS"): {"sub_share": 0.90, "cloud": 0.115, "delivery": 0.058, "sales": 0.215, "rd": 0.140, "ga": 0.072, "collect": 0.96, "dso": 40.0},
        ("华东", "数据中台"): {"sub_share": 0.72, "cloud": 0.125, "delivery": 0.162, "sales": 0.232, "rd": 0.148, "ga": 0.074, "collect": 0.94, "dso": 45.0},
        ("华东", "AI分析插件"): {"sub_share": 0.96, "cloud": 0.095, "delivery": 0.025, "sales": 0.175, "rd": 0.155, "ga": 0.070, "collect": 0.97, "dso": 36.0},
        ("华北", "企业SaaS"): {"sub_share": 0.88, "cloud": 0.120, "delivery": 0.070, "sales": 0.255, "rd": 0.145, "ga": 0.075, "collect": 0.93, "dso": 48.0},
        ("华北", "数据中台"): {"sub_share": 0.70, "cloud": 0.130, "delivery": 0.165, "sales": 0.265, "rd": 0.150, "ga": 0.075, "collect": 0.91, "dso": 52.0},
        ("华北", "AI分析插件"): {"sub_share": 0.95, "cloud": 0.105, "delivery": 0.030, "sales": 0.215, "rd": 0.155, "ga": 0.072, "collect": 0.94, "dso": 44.0},
        ("华南", "企业SaaS"): {"sub_share": 0.88, "cloud": 0.120, "delivery": 0.070, "sales": 0.270, "rd": 0.145, "ga": 0.075, "collect": 0.93, "dso": 49.0},
        ("华南", "数据中台"): {"sub_share": 0.72, "cloud": 0.130, "delivery": 0.178, "sales": 0.280, "rd": 0.150, "ga": 0.075, "collect": 0.91, "dso": 52.0},
        ("华南", "AI分析插件"): {"sub_share": 0.95, "cloud": 0.105, "delivery": 0.032, "sales": 0.225, "rd": 0.155, "ga": 0.072, "collect": 0.94, "dso": 45.0},
        ("西南", "企业SaaS"): {"sub_share": 0.86, "cloud": 0.125, "delivery": 0.080, "sales": 0.295, "rd": 0.145, "ga": 0.078, "collect": 0.91, "dso": 53.0},
        ("西南", "数据中台"): {"sub_share": 0.68, "cloud": 0.135, "delivery": 0.185, "sales": 0.305, "rd": 0.150, "ga": 0.078, "collect": 0.89, "dso": 57.0},
        ("西南", "AI分析插件"): {"sub_share": 0.94, "cloud": 0.110, "delivery": 0.035, "sales": 0.245, "rd": 0.155, "ga": 0.075, "collect": 0.92, "dso": 48.0},
    }
    cc_map = {"华东": "CC-EAST", "华北": "CC-NORTH", "华南": "CC-SOUTH", "西南": "CC-WEST"}
    cloud_vendors = {"华东": "阿里云华东节点", "华北": "阿里云华北节点", "华南": "腾讯云华南节点", "西南": "华为云西南节点"}
    outsource_vendors = {"华东": "沪联软件外包", "华北": "华智外包科技", "华南": "深信外包服务", "西南": "蓉创软件外包"}

    gl_rows: list[dict[str, Any]] = []
    fin_rows: list[dict[str, Any]] = []
    gl_seq = 1

    def post_gl(
        *,
        month: str,
        quarter: str,
        region: str,
        product: str,
        code: str,
        name: str,
        category: str,
        amount: float,
        vendor: str,
        memo: str,
        entry_id_override: str | None = None,
    ) -> float:
        nonlocal gl_seq
        amt = _r2(amount)
        if amt == 0.0:
            return 0.0
        eid = entry_id_override or f"GL-{month.replace('-', '')}-{gl_seq:05d}"
        gl_seq += 1
        gl_rows.append(
            {
                "entry_id": eid,
                "posting_date": f"{month}-28",
                "month": month,
                "quarter": quarter,
                "region": region,
                "product_line": product,
                "cost_center": cc_map[region],
                "account_code": code,
                "account_name": name,
                "account_category": category,
                "amount_wan": amt,
                "vendor_or_counterparty": vendor,
                "memo": memo,
            }
        )
        return amt

    for q_idx, (quarter, months) in enumerate(ACTUAL_QUARTERS):
        for region in REGIONS:
            for product in PRODUCTS:
                key = (region, product)
                prof = dict(base_ratios[key])
                total_q_rev = q_rev_actuals[key][q_idx]
                total_q_out = outsource_totals[(quarter, region, product)]

                # 2024Q3 storyline adjustments
                if quarter == "2024Q3":
                    if region == "华东":
                        prof["sales"] = max(0.16, prof["sales"] - 0.015)
                        prof["cloud"] = max(0.085, prof["cloud"] - 0.006)
                        prof["collect"] = min(0.98, prof["collect"] + 0.015)
                        prof["dso"] = prof["dso"] - 2.5
                    elif key == ("华北", "企业SaaS"):
                        prof["cloud"] = 0.135
                        prof["delivery"] = 0.105
                        prof["sales"] = 0.305
                        prof["collect"] = 0.855
                        prof["dso"] = 64.0
                    elif key == ("华北", "数据中台"):
                        prof["cloud"] = 0.138
                        prof["delivery"] = 0.205
                        prof["sales"] = 0.315
                        prof["collect"] = 0.785
                        prof["dso"] = 79.0

                m_revs = [_r2(total_q_rev * w) for w in MONTH_WEIGHTS]
                m_revs[2] = _r2(total_q_rev - m_revs[0] - m_revs[1])

                m_outs = [_r2(total_q_out * w) for w in MONTH_WEIGHTS]
                m_outs[2] = _r2(total_q_out - m_outs[0] - m_outs[1])

                for m_idx, month in enumerate(months):
                    rev = m_revs[m_idx]
                    sub_rev = _r2(rev * prof["sub_share"])
                    imp_rev = _r2(rev - sub_rev)

                    # Post revenue entries (4001 + 4002)
                    p_sub = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="4001", name="订阅软件确认收入", category="revenue",
                        amount=sub_rev, vendor="订阅客户汇总", memo=f"{month} {region}{product}订阅收入分摊确认",
                    )
                    p_imp = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="4002", name="实施交付确认收入", category="revenue",
                        amount=imp_rev, vendor="实施客户汇总", memo=f"{month} {region}{product}里程碑实施确认",
                    )

                    # Post COGS entries (5001 + 5002 + 5003)
                    p_cloud = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="5001", name="云基础设施与算力成本", category="cogs",
                        amount=rev * prof["cloud"], vendor=cloud_vendors[region],
                        memo=f"{month} 生产集群及IDC带宽账单",
                    )
                    p_deliv = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="5002", name="自有实施交付人工成本", category="cogs",
                        amount=rev * prof["delivery"], vendor="内部薪资归集",
                        memo=f"{month} {region}实施团队工时成本分摊",
                    )
                    out_memo = f"{month} 外部实施外包结算"
                    if quarter == "2024Q3" and key == ("华北", "数据中台"):
                        out_memo = f"{month} 华北非标定制专项外包紧急采购结算（华北钢铁/渤海港口/燕京医药）"
                    p_out = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="5003", name="第三方外包实施费", category="cogs",
                        amount=m_outs[m_idx], vendor=outsource_vendors[region], memo=out_memo,
                    )

                    # Post Sales & Marketing entries (6001 salary + 6002 marketing + 6003 travel)
                    total_sales_base = _r2(rev * prof["sales"])
                    s_sal = _r2(total_sales_base * 0.68)
                    s_mkt = _r2(total_sales_base * 0.22)
                    s_trv = _r2(total_sales_base - s_sal - s_mkt)

                    p_s1 = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="6001", name="销售薪资与业绩提成", category="sales_expense",
                        amount=s_sal, vendor="内部薪资归集", memo=f"{month} {region}销售与售前薪资提成",
                    )
                    p_s2 = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="6002", name="市场推广与展会费", category="sales_expense",
                        amount=s_mkt, vendor="线上投放与区域活动商", memo=f"{month} {region}常态化获客投放与市场活动",
                    )
                    p_s3 = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="6003", name="销售差旅与客户招待费", category="sales_expense",
                        amount=s_trv, vendor="员工报销汇总", memo=f"{month} {region}商机拜访差旅报销",
                    )

                    # Plotline 4: Unexplained +38.0 wan GL entry in 华南 2024-09!
                    p_spike = 0.0
                    if month == "2024-09" and key == ("华南", "企业SaaS"):
                        p_spike = post_gl(
                            month=month, quarter=quarter, region=region, product=product,
                            code="6002", name="市场推广与展会费", category="sales_expense",
                            amount=23.0, vendor="华南区域会展合作商",
                            memo="区域市场专项结算（待补审批附件）",
                            entry_id_override="GL-202409-S9901",
                        )
                    elif month == "2024-09" and key == ("华南", "数据中台"):
                        p_spike = post_gl(
                            month=month, quarter=quarter, region=region, product=product,
                            code="6002", name="市场推广与展会费", category="sales_expense",
                            amount=15.0, vendor="华南区域会展合作商",
                            memo="区域市场专项结算（待补审批附件）",
                            entry_id_override="GL-202409-S9902",
                        )

                    # Post R&D (6101) & G&A (6201)
                    p_rd = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="6101", name="研发费用分摊", category="rd_expense",
                        amount=rev * prof["rd"], vendor="总部产研中心分摊", memo=f"{month} 产研中心按营收比例分摊",
                    )
                    p_ga = post_gl(
                        month=month, quarter=quarter, region=region, product=product,
                        code="6201", name="管理费用分摊", category="ga_expense",
                        amount=rev * prof["ga"], vendor="总部职能中心分摊", memo=f"{month} 行政财务人力费用分摊",
                    )

                    bookings_mult = 1.06 if not (quarter == "2024Q3" and region == "华北") else 0.85
                    ar_ending = _r2((total_q_rev * prof["dso"]) / 90.0 * (0.97 + 0.015 * m_idx))
                    if m_idx == 2:
                        ar_ending = _r2((total_q_rev * prof["dso"]) / 90.0)

                    fin_rows.append(
                        {
                            "month": month,
                            "quarter": quarter,
                            "region": region,
                            "product_line": product,
                            "revenue_wan": _r2(p_sub + p_imp),
                            "subscription_rev_wan": p_sub,
                            "implementation_rev_wan": p_imp,
                            "bookings_wan": _r2((p_sub + p_imp) * bookings_mult),
                            "cash_collected_wan": _r2((p_sub + p_imp) * prof["collect"]),
                            "ar_ending_wan": ar_ending,
                            "cloud_cost_wan": p_cloud,
                            "delivery_labor_cost_wan": p_deliv,
                            "outsource_cost_wan": p_out,
                            "sales_expense_wan": _r2(p_s1 + p_s2 + p_s3 + p_spike),
                            "rd_expense_wan": p_rd,
                            "ga_expense_wan": p_ga,
                        }
                    )

    return gl_rows, fin_rows


# ---------------------------------------------------------------------------
# 5. CRM Customer Contracts Ledger (2023Q1..2024Q4 = ~1,600+ rows)
# ---------------------------------------------------------------------------


def _build_customer_contracts(
    rng: random.Random,
    customers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build multi-year CRM contract lifecycle events tied directly to dim_customers."""
    cust_by_id = {c["customer_id"]: c for c in customers}
    pool_by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reserved_ids = {
        "CUST-N-001", "CUST-N-002", "CUST-N-003", "CUST-N-004", "CUST-N-005",
        "CUST-N-011", "CUST-N-012", "CUST-N-013", "CUST-S-014", "CUST-E-015",
        "CUST-E-001", "CUST-E-002", "CUST-E-003", "CUST-E-004",
    }
    for c in customers:
        if c["customer_id"] not in reserved_ids:
            pool_by_reg[c["region"]].append(c)

    rows: list[dict[str, Any]] = []
    seq = 1

    def add_ctr(
        *,
        cid: str,
        product: str,
        quarter: str,
        sign_date: str,
        event_type: str,
        start_arr: float,
        end_arr: float,
        discount_rate: float,
        renewal_date: str,
        health_score: int,
        p1_tickets: int,
        has_custom: bool = False,
        vp_approved: bool = True,
        competitor: str = "无",
        contract_id_override: str | None = None,
    ) -> None:
        nonlocal seq
        c = cust_by_id[cid]
        s_arr = _r2(start_arr)
        e_arr = _r2(end_arr)
        disc = _r4(discount_rate)
        basis = e_arr if e_arr > 0 else s_arr
        list_p = _r2(basis / disc) if disc > 0 else basis
        ctr_id = contract_id_override or f"CTR-{quarter}-{seq:04d}"
        seq += 1
        rows.append(
            {
                "contract_id": ctr_id,
                "customer_id": cid,
                "customer_name": c["customer_name"],
                "industry": c["industry"],
                "region": c["region"],
                "product_line": product,
                "tier": c["tier"],
                "quarter": quarter,
                "sign_date": sign_date,
                "event_type": event_type,
                "billing_cycle": "年付" if c["tier"] != "SMB" else rng.choice(["年付", "季付"]),
                "start_arr_wan": s_arr,
                "end_arr_wan": e_arr,
                "arr_delta_wan": _r2(e_arr - s_arr),
                "list_price_wan": list_p,
                "discount_rate": disc,
                "has_custom_dev": "True" if has_custom else "False",
                "vp_approved": "True" if vp_approved else "False",
                "competitor_involved": competitor,
                "renewal_date": renewal_date,
                "health_score": int(health_score),
                "p1_tickets_90d": int(p1_tickets),
                "account_owner": c["account_owner"],
            }
        )

    q_sign_dates = {
        "2023Q1": ["2023-01-18", "2023-02-20", "2023-03-22"],
        "2023Q2": ["2023-04-16", "2023-05-19", "2023-06-24"],
        "2023Q3": ["2023-07-15", "2023-08-21", "2023-09-23"],
        "2023Q4": ["2023-10-18", "2023-11-20", "2023-12-22"],
        "2024Q1": ["2024-01-16", "2024-02-22", "2024-03-25"],
        "2024Q2": ["2024-04-18", "2024-05-20", "2024-06-26"],
        "2024Q3": ["2024-07-18", "2024-08-22", "2024-09-24"],
    }
    q_renew_dates = {
        "2023Q1": "2024-03-15", "2023Q2": "2024-06-15", "2023Q3": "2024-09-15", "2023Q4": "2024-12-15",
        "2024Q1": "2025-03-15", "2024Q2": "2025-06-15", "2024Q3": "2025-09-15",
    }

    # Historical 2023Q1..2024Q2 cohorts (6 quarters x ~180-210 events = ~1,150 rows!)
    for q_idx, (quarter, _) in enumerate(ACTUAL_QUARTERS[:-1]):
        for region in REGIONS:
            reg_pool = pool_by_reg[region]
            cohort_n = {"华东": 58, "华北": 46, "华南": 34, "西南": 16}[region]
            new_n = {"华东": 24, "华北": 18, "华南": 14, "西南": 7}[region]

            for i in range(cohort_n):
                c = reg_pool[(q_idx * 19 + i) % len(reg_pool)]
                product = "企业SaaS" if i % 10 < 6 else ("数据中台" if i % 10 < 9 else "AI分析插件")
                base_arr = (
                    rng.uniform(78.0, 148.0) if c["tier"] == "KA"
                    else (rng.uniform(35.0, 62.0) if c["tier"] == "Mid-Market" else rng.uniform(14.0, 30.0))
                )
                roll = rng.random()
                if region == "华东":
                    ev, end_arr = (
                        ("expansion", base_arr * rng.uniform(1.20, 1.36)) if roll < 0.34
                        else (("renewal", base_arr) if roll < 0.94 else (("contraction", base_arr * 0.85) if roll < 0.97 else ("churn", 0.0)))
                    )
                else:
                    ev, end_arr = (
                        ("expansion", base_arr * rng.uniform(1.16, 1.28)) if roll < 0.24
                        else (("renewal", base_arr) if roll < 0.91 else (("contraction", base_arr * 0.85) if roll < 0.96 else ("churn", 0.0)))
                    )
                disc = rng.uniform(0.87, 0.94) if region == "华东" else rng.uniform(0.84, 0.91)
                add_ctr(
                    cid=c["customer_id"], product=product, quarter=quarter,
                    sign_date=q_sign_dates[quarter][i % 3], event_type=ev,
                    start_arr=base_arr, end_arr=end_arr, discount_rate=disc,
                    renewal_date=q_renew_dates[quarter],
                    health_score=rng.randint(76, 95) if ev != "churn" else rng.randint(36, 52),
                    p1_tickets=0 if ev != "churn" else 1,
                )

            for j in range(new_n):
                c = reg_pool[(q_idx * 23 + cohort_n + j) % len(reg_pool)]
                product = "企业SaaS" if j % 10 < 6 else ("数据中台" if j % 10 < 9 else "AI分析插件")
                end_arr = (
                    rng.uniform(75.0, 130.0) if c["tier"] == "KA"
                    else (rng.uniform(34.0, 58.0) if c["tier"] == "Mid-Market" else rng.uniform(16.0, 30.0))
                )
                disc = rng.uniform(0.88, 0.94) if region == "华东" else rng.uniform(0.85, 0.91)
                add_ctr(
                    cid=c["customer_id"], product=product, quarter=quarter,
                    sign_date=q_sign_dates[quarter][j % 3], event_type="new",
                    start_arr=0.0, end_arr=end_arr, discount_rate=disc,
                    renewal_date=q_renew_dates[quarter],
                    health_score=rng.randint(80, 95), p1_tickets=0,
                )

    # --- 2024Q3 Primary QBR Quarter (all 4 plotlines cleanly embedded!) ---
    # 1) 华东 Q3: Strong modular upsell (AI分析插件 + 企业SaaS), NDR ~116%+, Discount ~0.91
    for cid, prod, s_arr, e_arr in [
        ("CUST-E-001", "企业SaaS", 140.0, 188.0),
        ("CUST-E-002", "企业SaaS", 125.0, 170.0),
        ("CUST-E-003", "数据中台", 160.0, 204.0),
        ("CUST-E-004", "AI分析插件", 115.0, 155.0),
    ]:
        add_ctr(
            cid=cid, product=prod, quarter="2024Q3", sign_date="2024-08-12",
            event_type="expansion", start_arr=s_arr, end_arr=e_arr,
            discount_rate=0.93, renewal_date="2025-08-15", health_score=94, p1_tickets=0,
        )
    east_pool = pool_by_reg["华东"]
    for i in range(60):
        c = east_pool[i]
        product = "企业SaaS" if i % 10 < 5 else ("AI分析插件" if i % 10 < 8 else "数据中台")
        base_arr = rng.uniform(78.0, 138.0) if c["tier"] == "KA" else (rng.uniform(36.0, 60.0) if c["tier"] == "Mid-Market" else rng.uniform(16.0, 32.0))
        if i < 24:
            ev, end_arr = "expansion", base_arr * rng.uniform(1.24, 1.40)
        elif i < 57:
            ev, end_arr = "renewal", base_arr
        elif i < 59:
            ev, end_arr = "contraction", base_arr * 0.88
        else:
            ev, end_arr = "churn", 0.0
        add_ctr(
            cid=c["customer_id"], product=product, quarter="2024Q3",
            sign_date=q_sign_dates["2024Q3"][i % 3], event_type=ev,
            start_arr=base_arr, end_arr=end_arr, discount_rate=rng.uniform(0.89, 0.95),
            renewal_date="2025-08-25", health_score=rng.randint(84, 96) if ev != "churn" else 49, p1_tickets=0,
        )
    for j in range(28):  # Beats Q3 East new customer budget (14+7+6=27)
        c = east_pool[60 + j]
        product = "企业SaaS" if j < 14 else ("数据中台" if j < 21 else "AI分析插件")
        end_arr = rng.uniform(85.0, 140.0) if c["tier"] == "KA" else (rng.uniform(42.0, 64.0) if c["tier"] == "Mid-Market" else rng.uniform(22.0, 38.0))
        add_ctr(
            cid=c["customer_id"], product=product, quarter="2024Q3",
            sign_date=q_sign_dates["2024Q3"][j % 3], event_type="new",
            start_arr=0.0, end_arr=end_arr, discount_rate=rng.uniform(0.90, 0.95),
            renewal_date="2025-09-20", health_score=rng.randint(85, 96), p1_tickets=0,
        )

    # 2) 华北 Q3: 2 Flagship KA Churns (-325 wan) + 3 Unapproved Heavy-Custom Deals + Heavy Discounting!
    add_ctr(
        cid="CUST-N-001", product="数据中台", quarter="2024Q3", sign_date="2024-08-31",
        event_type="churn", start_arr=180.0, end_arr=0.0, discount_rate=0.86,
        renewal_date="2024-08-31", health_score=34, p1_tickets=5, competitor="云帆数据",
    )
    add_ctr(
        cid="CUST-N-002", product="数据中台", quarter="2024Q3", sign_date="2024-08-31",
        event_type="churn", start_arr=145.0, end_arr=0.0, discount_rate=0.85,
        renewal_date="2024-08-31", health_score=38, p1_tickets=4, competitor="云帆数据",
    )
    # 3 unapproved heavy-custom new deals matching delivery_projects PRJ-2024Q3-N01..N03
    for ctr_id, cid, arr_val, disc_v in [
        ("CTR-2024Q3-N003", "CUST-N-003", 78.0, 0.72),
        ("CTR-2024Q3-N004", "CUST-N-004", 68.0, 0.71),
        ("CTR-2024Q3-N005", "CUST-N-005", 52.0, 0.73),
    ]:
        add_ctr(
            cid=cid, product="数据中台", quarter="2024Q3", sign_date="2024-07-15",
            event_type="new", start_arr=0.0, end_arr=arr_val, discount_rate=disc_v,
            renewal_date="2025-07-15", health_score=66, p1_tickets=1,
            has_custom=True, vp_approved=False, competitor="云帆数据",
            contract_id_override=ctr_id,
        )
    north_pool = pool_by_reg["华北"]
    for i in range(44):
        c = north_pool[i]
        product = "企业SaaS" if i % 10 < 5 else ("数据中台" if i % 10 < 9 else "AI分析插件")
        base_arr = rng.uniform(72.0, 122.0) if c["tier"] == "KA" else (rng.uniform(32.0, 56.0) if c["tier"] == "Mid-Market" else rng.uniform(16.0, 30.0))
        if i < 3:
            ev, end_arr, comp = "expansion", base_arr * 1.14, "无"
        elif i < 31:
            ev, end_arr, comp = "renewal", base_arr, "无"
        elif i < 37:
            ev, end_arr, comp = "contraction", base_arr * 0.74, "云帆数据"
        else:
            ev, end_arr, comp = "churn", 0.0, "云帆数据"
        add_ctr(
            cid=c["customer_id"], product=product, quarter="2024Q3",
            sign_date=q_sign_dates["2024Q3"][i % 3], event_type=ev,
            start_arr=base_arr, end_arr=end_arr, discount_rate=rng.uniform(0.75, 0.84),
            renewal_date="2025-08-20",
            health_score=rng.randint(66, 84) if ev in {"expansion", "renewal"} else rng.randint(36, 54),
            p1_tickets=0 if ev in {"expansion", "renewal"} else rng.randint(1, 3),
            competitor=comp,
        )
    # 16 more North Q3 new deals (mostly heavily discounted SMB -> pulls New ACV & discount RED)
    for j in range(16):
        c = north_pool[44 + j]
        product = "企业SaaS" if j < 10 else ("数据中台" if j < 14 else "AI分析插件")
        end_arr = rng.uniform(15.0, 28.0) if j >= 2 else rng.uniform(32.0, 46.0)
        add_ctr(
            cid=c["customer_id"], product=product, quarter="2024Q3",
            sign_date=q_sign_dates["2024Q3"][j % 3], event_type="new",
            start_arr=0.0, end_arr=end_arr, discount_rate=rng.uniform(0.70, 0.76),
            renewal_date="2025-09-15", health_score=rng.randint(68, 82), p1_tickets=0,
            competitor="云帆数据" if j % 2 == 0 else "无",
        )

    # 3) 华南 & 西南 Q3: Steady healthy performance
    for region, cohort_n, new_n in [("华南", 36, 16), ("西南", 18, 9)]:
        r_pool = pool_by_reg[region]
        for i in range(cohort_n):
            c = r_pool[i]
            product = "企业SaaS" if i % 10 < 6 else ("数据中台" if i % 10 < 9 else "AI分析插件")
            base_arr = rng.uniform(68.0, 118.0) if c["tier"] == "KA" else (rng.uniform(32.0, 56.0) if c["tier"] == "Mid-Market" else rng.uniform(16.0, 30.0))
            if i < int(cohort_n * 0.25):
                ev, end_arr = "expansion", base_arr * rng.uniform(1.18, 1.28)
            elif i < int(cohort_n * 0.90):
                ev, end_arr = "renewal", base_arr
            elif i < int(cohort_n * 0.95):
                ev, end_arr = "contraction", base_arr * 0.85
            else:
                ev, end_arr = "churn", 0.0
            add_ctr(
                cid=c["customer_id"], product=product, quarter="2024Q3",
                sign_date=q_sign_dates["2024Q3"][i % 3], event_type=ev,
                start_arr=base_arr, end_arr=end_arr, discount_rate=rng.uniform(0.84, 0.90),
                renewal_date="2025-09-10",
                health_score=rng.randint(76, 92) if ev != "churn" else 46, p1_tickets=0,
            )
        for j in range(new_n):
            c = r_pool[cohort_n + j]
            product = "企业SaaS" if j % 10 < 6 else ("数据中台" if j % 10 < 9 else "AI分析插件")
            end_arr = rng.uniform(68.0, 112.0) if c["tier"] == "KA" else (rng.uniform(34.0, 56.0) if c["tier"] == "Mid-Market" else rng.uniform(18.0, 32.0))
            add_ctr(
                cid=c["customer_id"], product=product, quarter="2024Q3",
                sign_date=q_sign_dates["2024Q3"][j % 3], event_type="new",
                start_arr=0.0, end_arr=end_arr, discount_rate=rng.uniform(0.84, 0.90),
                renewal_date="2025-09-18", health_score=rng.randint(78, 92), p1_tickets=0,
            )

    # --- 2024Q4 Upcoming Renewals: 5 Named At-Risk KAs (585 wan) + 45 Healthy Renewals ---
    q4_at_risk = [
        ("CUST-N-011", "数据中台", 135.0, "2024-10-28", 46, 3, "云帆数据"),
        ("CUST-N-012", "数据中台", 120.0, "2024-11-15", 52, 2, "云帆数据"),
        ("CUST-N-013", "企业SaaS", 110.0, "2024-11-24", 55, 2, "无"),
        ("CUST-S-014", "数据中台", 115.0, "2024-12-08", 54, 2, "无"),
        ("CUST-E-015", "数据中台", 105.0, "2024-12-19", 58, 2, "无"),
    ]
    for cid, prod, arr_v, rdate, hs, p1, comp in q4_at_risk:
        add_ctr(
            cid=cid, product=prod, quarter="2024Q4", sign_date="2023-11-01",
            event_type="upcoming_renewal", start_arr=arr_v, end_arr=arr_v,
            discount_rate=0.88, renewal_date=rdate, health_score=hs, p1_tickets=p1, competitor=comp,
        )

    q4_dates = ["2024-10-18", "2024-11-06", "2024-11-22", "2024-12-10", "2024-12-26"]
    for idx in range(45):
        region = REGIONS[idx % 4]
        r_pool = pool_by_reg[region]
        c = r_pool[(idx * 5) % len(r_pool)]
        product = "企业SaaS" if idx % 10 < 6 else ("数据中台" if idx % 10 < 9 else "AI分析插件")
        arr_v = rng.uniform(75.0, 140.0) if c["tier"] == "KA" else (rng.uniform(35.0, 58.0) if c["tier"] == "Mid-Market" else rng.uniform(18.0, 32.0))
        add_ctr(
            cid=c["customer_id"], product=product, quarter="2024Q4", sign_date="2023-11-15",
            event_type="upcoming_renewal", start_arr=arr_v, end_arr=arr_v,
            discount_rate=0.90, renewal_date=q4_dates[idx % len(q4_dates)],
            health_score=rng.randint(74, 96), p1_tickets=0 if c["tier"] == "KA" else rng.randint(0, 1),
        )

    return rows


# ---------------------------------------------------------------------------
# 6. ERP AR Invoices & Aging (~2,200 rows)
# ---------------------------------------------------------------------------


def _build_ar_invoices(
    rng: random.Random,
    contracts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate billing & collections ledger with realistic AR aging buckets."""
    invoices: list[dict[str, Any]] = []
    inv_seq = 1

    def aging_bucket(days: int) -> str:
        if days <= 0:
            return "未逾期"
        if days <= 30:
            return "1-30天"
        if days <= 60:
            return "31-60天"
        if days <= 90:
            return "61-90天"
        return "90天以上"

    for ctr in contracts:
        if ctr["event_type"] in {"churn", "upcoming_renewal"}:
            continue
        arr_amt = float(ctr["end_arr_wan"])
        if arr_amt <= 0:
            continue
        sign_d = dt.date.fromisoformat(ctr["sign_date"])
        # Split into 1 or 2 milestone invoices (initial 70% + acceptance 30% for Data Platform)
        splits = [0.7, 0.3] if ctr["product_line"] == "数据中台" else [1.0]
        for s_idx, ratio in enumerate(splits):
            amt = _r2(arr_amt * ratio)
            issue_d = sign_d + dt.timedelta(days=5 + s_idx * 45)
            if issue_d > AS_OF_DATE:
                continue
            due_d = issue_d + dt.timedelta(days=30)

            # Determine collection status: North Q3 Data Platform custom projects have heavy 60d+ overdue!
            is_north_stuck = (
                ctr["region"] == "华北"
                and ctr["product_line"] == "数据中台"
                and ctr["quarter"] in {"2024Q2", "2024Q3"}
                and (ctr["has_custom_dev"] == "True" or s_idx == 1)
            )
            if due_d > AS_OF_DATE:
                # Not yet due
                paid_amt = amt if rng.random() < 0.25 else 0.0
                paid_date = (issue_d + dt.timedelta(days=12)).isoformat() if paid_amt > 0 else ""
                overdue = 0
                status = "已结清" if paid_amt == amt else "未到期"
            elif is_north_stuck and rng.random() < 0.72:
                # Overdue acceptance payment!
                paid_amt = 0.0
                paid_date = ""
                overdue = max(65, (AS_OF_DATE - due_d).days) if ctr["quarter"] == "2024Q2" else max(35, (AS_OF_DATE - due_d).days)
                if ctr["contract_id"] in {"CTR-2024Q3-N003", "CTR-2024Q3-N004", "CTR-2024Q3-N005"}:
                    overdue = 68 if s_idx == 0 else 42
                status = "逾期"
            else:
                # Normal enterprise collection behavior (~92% paid on time, ~8% slight overdue in recent quarters)
                is_recent = ctr["quarter"] in {"2024Q2", "2024Q3"}
                if is_recent and rng.random() < (0.14 if ctr["region"] == "华北" else 0.07):
                    paid_amt = _r2(amt * rng.choice([0.0, 0.5]))
                    paid_date = ""
                    overdue = max(1, (AS_OF_DATE - due_d).days)
                    status = "逾期" if paid_amt == 0 else "部分回款"
                else:
                    paid_amt = amt
                    paid_date = (due_d - dt.timedelta(days=rng.randint(-8, 12))).isoformat()
                    overdue = 0
                    status = "已结清"

            outstanding = _r2(amt - paid_amt)
            invoices.append(
                {
                    "invoice_id": f"INV-{inv_seq:06d}",
                    "contract_id": ctr["contract_id"],
                    "customer_id": ctr["customer_id"],
                    "customer_name": ctr["customer_name"],
                    "region": ctr["region"],
                    "product_line": ctr["product_line"],
                    "issue_date": issue_d.isoformat(),
                    "due_date": due_d.isoformat(),
                    "paid_date": paid_date,
                    "invoice_amount_wan": amt,
                    "paid_amount_wan": paid_amt,
                    "outstanding_wan": outstanding,
                    "overdue_days": overdue if outstanding > 0 else 0,
                    "aging_bucket": aging_bucket(overdue) if outstanding > 0 else "已结清",
                    "status": status,
                }
            )
            inv_seq += 1

    return invoices


# ---------------------------------------------------------------------------
# 7. Product Usage & Support Tickets Monthly (~7,500+ rows)
# ---------------------------------------------------------------------------


def _build_product_usage_tickets(
    rng: random.Random,
    customers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate 21 months of seat usage, P1/P2 tickets & health scores for active accounts."""
    v32_impacted_ids = {
        "CUST-N-001", "CUST-N-002",
        "CUST-N-011", "CUST-N-012", "CUST-N-013", "CUST-S-014", "CUST-E-015",
    }
    rows: list[dict[str, Any]] = []
    # Assign a stable primary product line per customer
    prod_by_cid: dict[str, str] = {}
    for idx, c in enumerate(customers):
        cid = c["customer_id"]
        if cid in {"CUST-N-001", "CUST-N-002", "CUST-N-003", "CUST-N-004", "CUST-N-005", "CUST-N-011", "CUST-N-012", "CUST-S-014", "CUST-E-015", "CUST-E-003"}:
            prod_by_cid[cid] = "数据中台"
        elif cid == "CUST-E-004":
            prod_by_cid[cid] = "AI分析插件"
        elif cid in {"CUST-N-013", "CUST-E-001", "CUST-E-002"}:
            prod_by_cid[cid] = "企业SaaS"
        else:
            prod_by_cid[cid] = "企业SaaS" if idx % 10 < 6 else ("数据中台" if idx % 10 < 9 else "AI分析插件")

    for quarter, months in ACTUAL_QUARTERS:
        for month in months:
            for c in customers:
                cid = c["customer_id"]
                if c["acquired_date"][:7] > month:
                    continue
                # Churned KAs stop logging usage after 2024-08
                if cid in {"CUST-N-001", "CUST-N-002"} and month == "2024-09":
                    continue

                tier = c["tier"]
                seats_p = 200 if tier == "KA" else (80 if tier == "Mid-Market" else 25)
                base_util = rng.uniform(0.76, 0.92) if c["region"] == "华东" else rng.uniform(0.68, 0.86)
                p1 = 0
                p2 = rng.choices([0, 1, 2], weights=[0.72, 0.22, 0.06])[0]
                resolve_h = round(rng.uniform(3.5, 9.5), 1)
                health = rng.randint(78, 95)

                # Embed V3.2 July/August 2024 incident impact clearly in telemetry!
                if cid in v32_impacted_ids and month in {"2024-07", "2024-08", "2024-09"}:
                    if cid == "CUST-N-001":
                        base_util = 0.44 if month == "2024-07" else 0.31
                        p1 = 3 if month == "2024-07" else 2
                        p2 = 4
                        resolve_h = 54.0 if month == "2024-07" else 48.0
                        health = 42 if month == "2024-07" else 34
                    elif cid == "CUST-N-002":
                        base_util = 0.48 if month == "2024-07" else 0.35
                        p1 = 2
                        p2 = 3
                        resolve_h = 51.0 if month == "2024-07" else 44.0
                        health = 45 if month == "2024-07" else 38
                    else:
                        # 5 Q4 At-Risk KAs show declining seat utilization + P1 tickets in Q3
                        base_util = round(rng.uniform(0.45, 0.56), 3)
                        p1 = 2 if (cid == "CUST-N-011" and month == "2024-07") else (1 if month in {"2024-07", "2024-08"} else 0)
                        p2 = rng.randint(2, 4)
                        resolve_h = round(rng.uniform(28.0, 46.0), 1) if month == "2024-07" else round(rng.uniform(14.0, 24.0), 1)
                        health = {"CUST-N-011": 46, "CUST-N-012": 52, "CUST-N-013": 55, "CUST-S-014": 54, "CUST-E-015": 58}[cid]

                seats_a = min(seats_p, max(1, round(seats_p * base_util)))
                rows.append(
                    {
                        "month": month,
                        "quarter": quarter,
                        "customer_id": cid,
                        "region": c["region"],
                        "product_line": prod_by_cid[cid],
                        "tier": tier,
                        "seats_purchased": seats_p,
                        "seats_active": seats_a,
                        "seat_utilization": _r4(seats_a / seats_p),
                        "monthly_active_days": rng.randint(10, 17) if health < 60 else rng.randint(19, 27),
                        "p1_tickets": p1,
                        "p2_tickets": p2,
                        "avg_resolve_hours": resolve_h,
                        "health_score": health,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# 8. Monthly Org Headcount & Payroll (84 rows = 21 months x 4 regions)
# ---------------------------------------------------------------------------


def _build_org_headcount() -> list[dict[str, Any]]:
    # (sales, presales, delivery, cs) progression across 7 quarters
    hc_plan: dict[str, list[tuple[int, int, int, int]]] = {
        "华东": [(26, 8, 20, 12), (27, 8, 21, 12), (28, 9, 22, 13), (30, 9, 23, 14), (31, 10, 24, 15), (32, 10, 25, 16), (34, 11, 26, 17)],
        "华北": [(22, 7, 18, 10), (23, 7, 19, 10), (24, 7, 20, 11), (25, 8, 21, 11), (26, 8, 22, 12), (27, 8, 23, 12), (29, 8, 22, 12)],  # Delivery dropped 23->22 due to burnout attrition!
        "华南": [(15, 5, 12, 7), (16, 5, 12, 7), (16, 5, 13, 8), (17, 6, 14, 8), (18, 6, 14, 9), (19, 6, 15, 9), (20, 6, 16, 10)],
        "西南": [(6, 2, 5, 3), (6, 2, 5, 3), (7, 2, 6, 3), (7, 3, 6, 4), (8, 3, 7, 4), (8, 3, 7, 4), (9, 3, 8, 5)],
    }
    avg_monthly_cost = {"华东": 2.85, "华北": 2.80, "华南": 2.65, "西南": 2.35}

    rows: list[dict[str, Any]] = []
    for q_idx, (quarter, months) in enumerate(ACTUAL_QUARTERS):
        for region in REGIONS:
            s_hc, pre_hc, d_hc, c_hc = hc_plan[region][q_idx]
            total = s_hc + pre_hc + d_hc + c_hc
            for m_idx, month in enumerate(months):
                # North delivery burnout attrition in Aug/Sep 2024
                attrition = 2 if (region == "华北" and month in {"2024-08", "2024-09"}) else (1 if (m_idx == 1 and region != "西南") else 0)
                rows.append(
                    {
                        "month": month,
                        "quarter": quarter,
                        "region": region,
                        "sales_hc": s_hc,
                        "presales_hc": pre_hc,
                        "delivery_hc": d_hc,
                        "cs_hc": c_hc,
                        "total_hc": total,
                        "monthly_attrition_count": attrition,
                        "monthly_payroll_wan": _r2(total * avg_monthly_cost[region]),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Writers & SQLite DB Builder
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_sqlite_db(db_path: Path, tables: dict[str, list[dict[str, Any]]]) -> None:
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE dim_customers (
                customer_id TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                industry TEXT NOT NULL,
                region TEXT NOT NULL,
                city TEXT NOT NULL,
                tier TEXT NOT NULL,
                employee_band TEXT NOT NULL,
                acquired_date TEXT NOT NULL,
                channel TEXT NOT NULL,
                account_owner TEXT NOT NULL,
                csm_owner TEXT NOT NULL
            );

            CREATE TABLE budget_targets (
                month TEXT NOT NULL,
                quarter TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                budget_revenue_wan REAL NOT NULL,
                forecast_revenue_wan REAL NOT NULL,
                budget_gross_profit_wan REAL NOT NULL,
                budget_gross_margin REAL NOT NULL,
                budget_sales_expense_wan REAL NOT NULL,
                budget_new_customers INTEGER NOT NULL,
                budget_ndr REAL NOT NULL,
                PRIMARY KEY (month, region, product_line)
            );

            CREATE TABLE gl_financial_entries (
                entry_id TEXT PRIMARY KEY,
                posting_date TEXT NOT NULL,
                month TEXT NOT NULL,
                quarter TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                cost_center TEXT NOT NULL,
                account_code TEXT NOT NULL,
                account_name TEXT NOT NULL,
                account_category TEXT NOT NULL,
                amount_wan REAL NOT NULL,
                vendor_or_counterparty TEXT NOT NULL,
                memo TEXT NOT NULL
            );

            CREATE TABLE financial_monthly (
                month TEXT NOT NULL,
                quarter TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                revenue_wan REAL NOT NULL,
                subscription_rev_wan REAL NOT NULL,
                implementation_rev_wan REAL NOT NULL,
                bookings_wan REAL NOT NULL,
                cash_collected_wan REAL NOT NULL,
                ar_ending_wan REAL NOT NULL,
                cloud_cost_wan REAL NOT NULL,
                delivery_labor_cost_wan REAL NOT NULL,
                outsource_cost_wan REAL NOT NULL,
                sales_expense_wan REAL NOT NULL,
                rd_expense_wan REAL NOT NULL,
                ga_expense_wan REAL NOT NULL,
                PRIMARY KEY (month, region, product_line)
            );

            CREATE TABLE customer_contracts (
                contract_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                industry TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                tier TEXT NOT NULL,
                quarter TEXT NOT NULL,
                sign_date TEXT NOT NULL,
                event_type TEXT NOT NULL,
                billing_cycle TEXT NOT NULL,
                start_arr_wan REAL NOT NULL,
                end_arr_wan REAL NOT NULL,
                arr_delta_wan REAL NOT NULL,
                list_price_wan REAL NOT NULL,
                discount_rate REAL NOT NULL,
                has_custom_dev TEXT NOT NULL,
                vp_approved TEXT NOT NULL,
                competitor_involved TEXT NOT NULL,
                renewal_date TEXT NOT NULL,
                health_score INTEGER NOT NULL,
                p1_tickets_90d INTEGER NOT NULL,
                account_owner TEXT NOT NULL
            );

            CREATE TABLE ar_invoices (
                invoice_id TEXT PRIMARY KEY,
                contract_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                issue_date TEXT NOT NULL,
                due_date TEXT NOT NULL,
                paid_date TEXT NOT NULL,
                invoice_amount_wan REAL NOT NULL,
                paid_amount_wan REAL NOT NULL,
                outstanding_wan REAL NOT NULL,
                overdue_days INTEGER NOT NULL,
                aging_bucket TEXT NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE delivery_projects (
                project_id TEXT PRIMARY KEY,
                contract_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                quarter TEXT NOT NULL,
                is_custom_heavy TEXT NOT NULL,
                vp_approved TEXT NOT NULL,
                planned_mandays INTEGER NOT NULL,
                actual_internal_mandays INTEGER NOT NULL,
                outsource_mandays INTEGER NOT NULL,
                outsource_vendor TEXT NOT NULL,
                outsource_unit_cost_yuan INTEGER NOT NULL,
                outsource_cost_wan REAL NOT NULL,
                delivery_status TEXT NOT NULL
            );

            CREATE TABLE product_usage_tickets_monthly (
                month TEXT NOT NULL,
                quarter TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                region TEXT NOT NULL,
                product_line TEXT NOT NULL,
                tier TEXT NOT NULL,
                seats_purchased INTEGER NOT NULL,
                seats_active INTEGER NOT NULL,
                seat_utilization REAL NOT NULL,
                monthly_active_days INTEGER NOT NULL,
                p1_tickets INTEGER NOT NULL,
                p2_tickets INTEGER NOT NULL,
                avg_resolve_hours REAL NOT NULL,
                health_score INTEGER NOT NULL,
                PRIMARY KEY (month, customer_id)
            );

            CREATE TABLE org_headcount (
                month TEXT NOT NULL,
                quarter TEXT NOT NULL,
                region TEXT NOT NULL,
                sales_hc INTEGER NOT NULL,
                presales_hc INTEGER NOT NULL,
                delivery_hc INTEGER NOT NULL,
                cs_hc INTEGER NOT NULL,
                total_hc INTEGER NOT NULL,
                monthly_attrition_count INTEGER NOT NULL,
                monthly_payroll_wan REAL NOT NULL,
                PRIMARY KEY (month, region)
            );

            CREATE INDEX idx_gl_month_reg ON gl_financial_entries(month, region, account_code);
            CREATE INDEX idx_ctr_quarter_reg ON customer_contracts(quarter, region, event_type);
            CREATE INDEX idx_ar_status_reg ON ar_invoices(region, status, aging_bucket);
            CREATE INDEX idx_usage_month_cid ON product_usage_tickets_monthly(month, customer_id);

            CREATE VIEW v_quarterly_pnl AS
            SELECT
                f.quarter,
                f.region,
                f.product_line,
                ROUND(SUM(f.revenue_wan), 2) AS revenue_wan,
                ROUND(SUM(f.cloud_cost_wan + f.delivery_labor_cost_wan + f.outsource_cost_wan), 2) AS cogs_wan,
                ROUND(SUM(f.revenue_wan - (f.cloud_cost_wan + f.delivery_labor_cost_wan + f.outsource_cost_wan)), 2) AS gross_profit_wan,
                ROUND(
                    SUM(f.revenue_wan - (f.cloud_cost_wan + f.delivery_labor_cost_wan + f.outsource_cost_wan))
                    / NULLIF(SUM(f.revenue_wan), 0),
                    4
                ) AS gross_margin,
                ROUND(SUM(f.outsource_cost_wan), 2) AS outsource_cost_wan,
                ROUND(SUM(f.outsource_cost_wan) / NULLIF(SUM(f.revenue_wan), 0), 4) AS outsource_cost_ratio,
                ROUND(SUM(f.sales_expense_wan), 2) AS sales_expense_wan,
                ROUND(SUM(f.cash_collected_wan), 2) AS cash_collected_wan,
                ROUND(SUM(b.budget_revenue_wan), 2) AS budget_revenue_wan,
                ROUND(SUM(b.forecast_revenue_wan), 2) AS forecast_revenue_wan,
                ROUND(SUM(b.budget_gross_profit_wan), 2) AS budget_gross_profit_wan
            FROM financial_monthly f
            LEFT JOIN budget_targets b
                ON f.month = b.month
               AND f.region = b.region
               AND f.product_line = b.product_line
            GROUP BY f.quarter, f.region, f.product_line;

            CREATE VIEW v_q4_at_risk_ka AS
            SELECT
                contract_id,
                customer_id,
                customer_name,
                industry,
                region,
                product_line,
                start_arr_wan AS arr_at_risk_wan,
                renewal_date,
                health_score,
                p1_tickets_90d,
                competitor_involved,
                account_owner
            FROM customer_contracts
            WHERE quarter = '2024Q4'
              AND event_type = 'upcoming_renewal'
              AND tier = 'KA'
              AND (health_score < 60 OR p1_tickets_90d >= 2)
            ORDER BY start_arr_wan DESC;

            CREATE VIEW v_ar_aging_summary AS
            SELECT
                region,
                product_line,
                aging_bucket,
                COUNT(*) AS invoice_count,
                ROUND(SUM(outstanding_wan), 2) AS outstanding_wan
            FROM ar_invoices
            WHERE outstanding_wan > 0
            GROUP BY region, product_line, aging_bucket;

            CREATE VIEW v_unapproved_custom_projects AS
            SELECT
                project_id,
                contract_id,
                customer_id,
                customer_name,
                region,
                product_line,
                quarter,
                planned_mandays,
                actual_internal_mandays,
                outsource_mandays,
                outsource_vendor,
                outsource_unit_cost_yuan,
                outsource_cost_wan,
                delivery_status
            FROM delivery_projects
            WHERE is_custom_heavy = 'True' AND vp_approved = 'False'
            ORDER BY outsource_cost_wan DESC;
            """
        )

        for tname, items in tables.items():
            cols = list(items[0].keys())
            placeholders = ", ".join("?" for _ in cols)
            sql = f"INSERT INTO {tname} ({', '.join(cols)}) VALUES ({placeholders})"
            cur.executemany(sql, [[row[c] for c in cols] for row in items])
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Ground Truth Computation
# ---------------------------------------------------------------------------


def _compute_ground_truth(tables: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    mdict = load_metric_dictionary("saas_ops")
    budgets = tables["budget_targets"]
    financials = tables["financial_monthly"]
    contracts = tables["customer_contracts"]
    headcount = tables["org_headcount"]
    ar_invoices = tables["ar_invoices"]
    projects = tables["delivery_projects"]

    def summarize_fin(fin_rows: list[dict[str, Any]], bud_rows: list[dict[str, Any]]) -> dict[str, float]:
        rev = sum(r["revenue_wan"] for r in fin_rows)
        cogs = sum(r["cloud_cost_wan"] + r["delivery_labor_cost_wan"] + r["outsource_cost_wan"] for r in fin_rows)
        outsource = sum(r["outsource_cost_wan"] for r in fin_rows)
        gp = rev - cogs
        sales = sum(r["sales_expense_wan"] for r in fin_rows)
        rd = sum(r["rd_expense_wan"] for r in fin_rows)
        ga = sum(r["ga_expense_wan"] for r in fin_rows)
        op = gp - sales - rd - ga
        cash = sum(r["cash_collected_wan"] for r in fin_rows)
        last_month = max(r["month"] for r in fin_rows)
        ar_end = sum(r["ar_ending_wan"] for r in fin_rows if r["month"] == last_month)
        bud_rev = sum(b["budget_revenue_wan"] for b in bud_rows)
        fc_rev = sum(b["forecast_revenue_wan"] for b in bud_rows)
        bud_gp = sum(b["budget_gross_profit_wan"] for b in bud_rows)
        bud_gm = bud_gp / bud_rev if bud_rev else 0.0
        return {
            "revenue_wan": _r2(rev),
            "budget_revenue_wan": _r2(bud_rev),
            "forecast_revenue_wan": _r2(fc_rev),
            "revenue_gap_wan": _r2(rev - bud_rev),
            "budget_attainment_rev": _r4(rev / bud_rev) if bud_rev else 0.0,
            "cogs_wan": _r2(cogs),
            "outsource_cost_wan": _r2(outsource),
            "outsource_cost_ratio": _r4(outsource / rev) if rev else 0.0,
            "gross_profit_wan": _r2(gp),
            "budget_gross_profit_wan": _r2(bud_gp),
            "gross_margin": _r4(gp / rev) if rev else 0.0,
            "budget_gross_margin": _r4(bud_gm),
            "gross_margin_vs_budget_pct": _r4((gp / rev - bud_gm) if rev else 0.0),
            "sales_expense_wan": _r2(sales),
            "sales_expense_ratio": _r4(sales / rev) if rev else 0.0,
            "operating_profit_wan": _r2(op),
            "cash_collection_ratio": _r4(cash / rev) if rev else 0.0,
            "dso_days": _r2((ar_end / rev) * 90.0) if rev else 0.0,
        }

    def summarize_contracts(c_rows: list[dict[str, Any]]) -> dict[str, Any]:
        cohort = [c for c in c_rows if c["event_type"] in {"renewal", "expansion", "contraction", "churn"}]
        new_deals = [c for c in c_rows if c["event_type"] == "new"]
        start_arr = sum(c["start_arr_wan"] for c in cohort)
        end_arr_cohort = sum(c["end_arr_wan"] for c in cohort)
        grr_num = sum(min(c["end_arr_wan"], c["start_arr_wan"]) for c in cohort)
        expansion = sum(c["arr_delta_wan"] for c in cohort if c["event_type"] == "expansion")
        contraction = sum(c["arr_delta_wan"] for c in cohort if c["event_type"] == "contraction")
        churn = sum(c["arr_delta_wan"] for c in cohort if c["event_type"] == "churn")
        new_arr = sum(c["end_arr_wan"] for c in new_deals)
        new_list = sum(c["list_price_wan"] for c in new_deals)
        new_custs = len({c["customer_id"] for c in new_deals})
        return {
            "cohort_start_arr_wan": _r2(start_arr),
            "expansion_arr_wan": _r2(expansion),
            "contraction_arr_wan": _r2(contraction),
            "churn_arr_wan": _r2(churn),
            "new_arr_wan": _r2(new_arr),
            "ending_arr_wan": _r2(end_arr_cohort + new_arr),
            "ndr": _r4(end_arr_cohort / start_arr) if start_arr else 0.0,
            "grr": _r4(grr_num / start_arr) if start_arr else 0.0,
            "new_customers": new_custs,
            "new_acv_wan": _r2(new_arr / new_custs) if new_custs else 0.0,
            "avg_discount_rate": _r4(new_arr / new_list) if new_list else 0.0,
        }

    def avg_quarterly_hc(hc_rows: list[dict[str, Any]], region: str | None = None) -> float:
        by_m: dict[str, int] = defaultdict(int)
        for h in hc_rows:
            if region is None or h["region"] == region:
                by_m[h["month"]] += h["total_hc"]
        return sum(by_m.values()) / len(by_m) if by_m else 0.0

    q3_fin = [r for r in financials if r["quarter"] == "2024Q3"]
    q2_fin = [r for r in financials if r["quarter"] == "2024Q2"]
    yoy_fin = [r for r in financials if r["quarter"] == "2023Q3"]
    q3_bud = [b for b in budgets if b["quarter"] == "2024Q3"]
    q3_con = [c for c in contracts if c["quarter"] == "2024Q3"]
    q2_con = [c for c in contracts if c["quarter"] == "2024Q2"]
    q3_hc = [h for h in headcount if h["quarter"] == "2024Q3"]
    q3_proj = [p for p in projects if p["quarter"] == "2024Q3"]

    company_q3 = summarize_fin(q3_fin, q3_bud)
    company_q2 = summarize_fin(q2_fin, [b for b in budgets if b["quarter"] == "2024Q2"])
    company_yoy = summarize_fin(yoy_fin, [])
    company_q3_con = summarize_contracts(q3_con)
    company_q2_con = summarize_contracts(q2_con)

    company_q3["revenue_yoy"] = _r4((company_q3["revenue_wan"] - company_yoy["revenue_wan"]) / company_yoy["revenue_wan"])
    company_q3["revenue_qoq"] = _r4((company_q3["revenue_wan"] - company_q2["revenue_wan"]) / company_q2["revenue_wan"])
    company_q3["gross_margin_qoq_pct"] = _r4(company_q3["gross_margin"] - company_q2["gross_margin"])
    company_q3["cac_wan"] = _r2(company_q3["sales_expense_wan"] / company_q3_con["new_customers"])
    company_q3["revenue_per_hc_wan"] = _r2(company_q3["revenue_wan"] / avg_quarterly_hc(q3_hc))

    # AR aging & delivery overrun at company level
    total_out_ar = sum(inv["outstanding_wan"] for inv in ar_invoices if inv["outstanding_wan"] > 0)
    over_60_ar = sum(inv["outstanding_wan"] for inv in ar_invoices if inv["outstanding_wan"] > 0 and inv["overdue_days"] > 60)
    company_q3["overdue_ar_60d_ratio"] = _r4(over_60_ar / total_out_ar) if total_out_ar else 0.0

    plan_d = sum(p["planned_mandays"] for p in q3_proj)
    act_d = sum(p["actual_internal_mandays"] + p["outsource_mandays"] for p in q3_proj)
    company_q3["delivery_manday_overrun_ratio"] = _r4((act_d - plan_d) / plan_d) if plan_d else 0.0

    by_region: dict[str, Any] = {}
    for reg in REGIONS:
        rf3 = [r for r in q3_fin if r["region"] == reg]
        rf2 = [r for r in q2_fin if r["region"] == reg]
        rb3 = [b for b in q3_bud if b["region"] == reg]
        rc3 = [c for c in q3_con if c["region"] == reg]
        rc2 = [c for c in q2_con if c["region"] == reg]
        rp3 = [p for p in q3_proj if p["region"] == reg]
        fin_sum = summarize_fin(rf3, rb3)
        fin_q2 = summarize_fin(rf2, [])
        con_sum = summarize_contracts(rc3)
        con_q2 = summarize_contracts(rc2)
        fin_sum["outsource_cost_qoq"] = _r4((fin_sum["outsource_cost_wan"] - fin_q2["outsource_cost_wan"]) / fin_q2["outsource_cost_wan"])
        fin_sum["revenue_per_hc_wan"] = _r2(fin_sum["revenue_wan"] / avg_quarterly_hc(q3_hc, reg))
        r_plan = sum(p["planned_mandays"] for p in rp3)
        r_act = sum(p["actual_internal_mandays"] + p["outsource_mandays"] for p in rp3)
        fin_sum["delivery_manday_overrun_ratio"] = _r4((r_act - r_plan) / r_plan) if r_plan else 0.0
        r_ar = sum(inv["outstanding_wan"] for inv in ar_invoices if inv["region"] == reg and inv["outstanding_wan"] > 0)
        r_ar60 = sum(inv["outstanding_wan"] for inv in ar_invoices if inv["region"] == reg and inv["outstanding_wan"] > 0 and inv["overdue_days"] > 60)
        fin_sum["overdue_ar_60d_ratio"] = _r4(r_ar60 / r_ar) if r_ar else 0.0
        con_sum["new_acv_qoq"] = _r4((con_sum["new_acv_wan"] - con_q2["new_acv_wan"]) / con_q2["new_acv_wan"])
        by_region[reg] = {"financial": fin_sum, "contracts": con_sum}

    by_segment: dict[str, Any] = {}
    for reg in REGIONS:
        for prod in PRODUCTS:
            sf3 = [r for r in q3_fin if r["region"] == reg and r["product_line"] == prod]
            sf2 = [r for r in q2_fin if r["region"] == reg and r["product_line"] == prod]
            sb3 = [b for b in q3_bud if b["region"] == reg and b["product_line"] == prod]
            seg_sum = summarize_fin(sf3, sb3)
            seg_q2 = summarize_fin(sf2, [])
            seg_sum["outsource_cost_qoq"] = _r4((seg_sum["outsource_cost_wan"] - seg_q2["outsource_cost_wan"]) / seg_q2["outsource_cost_wan"]) if seg_q2["outsource_cost_wan"] else 0.0
            by_segment[f"{reg}-{prod}"] = seg_sum

    # Monthly spikes detection
    monthly_by_reg: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in financials:
        monthly_by_reg[(r["region"], r["month"])]["sales_expense_wan"] += r["sales_expense_wan"]
        monthly_by_reg[(r["region"], r["month"])]["outsource_cost_wan"] += r["outsource_cost_wan"]

    spike_rule = mdict.materiality_rules.monthly_spike
    spikes: list[dict[str, Any]] = []
    for reg in REGIONS:
        for col in spike_rule.monitored_columns:
            baseline = sum(monthly_by_reg[(reg, m)][col] for m in ["2024-06", "2024-07", "2024-08"]) / 3.0
            sept_val = monthly_by_reg[(reg, "2024-09")][col]
            diff = sept_val - baseline
            ratio = diff / baseline if baseline else 0.0
            if ratio >= spike_rule.spike_ratio_min and diff >= spike_rule.spike_abs_wan_min:
                spikes.append(
                    {
                        "region": reg,
                        "month": "2024-09",
                        "column": col,
                        "baseline_3m_avg_wan": _r2(baseline),
                        "actual_wan": _r2(sept_val),
                        "spike_abs_wan": _r2(diff),
                        "spike_ratio": _r4(ratio),
                    }
                )

    risk_rule = mdict.materiality_rules.at_risk_ka
    at_risk_kas = [
        {
            "customer_id": c["customer_id"],
            "customer_name": c["customer_name"],
            "region": c["region"],
            "product_line": c["product_line"],
            "arr_wan": c["start_arr_wan"],
            "renewal_date": c["renewal_date"],
            "health_score": c["health_score"],
            "p1_tickets_90d": c["p1_tickets_90d"],
            "account_owner": c["account_owner"],
        }
        for c in contracts
        if c["quarter"] == "2024Q4"
        and c["event_type"] == risk_rule.event_type
        and c["tier"] == risk_rule.tier
        and (c["health_score"] < risk_rule.max_health_score or c["p1_tickets_90d"] >= risk_rule.min_p1_tickets_90d)
    ]

    unapproved_projects = [
        {
            "project_id": p["project_id"],
            "customer_name": p["customer_name"],
            "region": p["region"],
            "product_line": p["product_line"],
            "planned_mandays": p["planned_mandays"],
            "actual_total_mandays": p["actual_internal_mandays"] + p["outsource_mandays"],
            "outsource_mandays": p["outsource_mandays"],
            "outsource_cost_wan": p["outsource_cost_wan"],
            "delivery_status": p["delivery_status"],
        }
        for p in q3_proj
        if p["is_custom_heavy"] == "True" and p["vp_approved"] == "False"
    ]

    return {
        "company": mdict.company_default,
        "dataset_version": mdict.version,
        "analysis_quarter": "2024Q3",
        "table_row_counts": {k: len(v) for k, v in tables.items()},
        "total_rows": sum(len(v) for v in tables.values()),
        "company_q3_financial": company_q3,
        "company_q2_financial": company_q2,
        "company_q3_contracts": company_q3_con,
        "company_q2_contracts": company_q2_con,
        "by_region_q3": by_region,
        "by_segment_q3": by_segment,
        "monthly_spikes_2024_09": spikes,
        "q3_north_churned_kas": [
            {
                "customer_id": c["customer_id"],
                "customer_name": c["customer_name"],
                "product_line": c["product_line"],
                "lost_arr_wan": c["start_arr_wan"],
                "p1_tickets_90d": c["p1_tickets_90d"],
            }
            for c in q3_con
            if c["region"] == "华北" and c["tier"] == "KA" and c["event_type"] == "churn"
        ],
        "q3_unapproved_custom_projects": unapproved_projects,
        "q4_at_risk_kas": at_risk_kas,
        "q4_at_risk_ka_total_arr_wan": _r2(sum(k["arr_wan"] for k in at_risk_kas)),
        "plotline_checks": {
            "mean_masking_triggered": (
                company_q3["budget_attainment_rev"] >= mdict.materiality_rules.mean_masking.company_attainment_min
                and by_region["华北"]["financial"]["budget_attainment_rev"]
                < mdict.materiality_rules.mean_masking.segment_attainment_max
                and abs(by_region["华北"]["financial"]["revenue_gap_wan"])
                >= mdict.materiality_rules.mean_masking.segment_gap_wan_min
            ),
            "company_gm_red": (
                mdict.get_metric("gross_margin").thresholds.evaluate(company_q3["gross_margin_vs_budget_pct"])
                == "red"
            ),
            "north_outsource_red": (
                mdict.get_metric("outsource_cost_ratio").thresholds.evaluate(
                    by_region["华北"]["financial"]["outsource_cost_ratio"]
                )
                == "red"
            ),
            "north_ndr_red": (
                mdict.get_metric("ndr").thresholds.evaluate(by_region["华北"]["contracts"]["ndr"]) == "red"
            ),
            "north_discount_red": (
                mdict.get_metric("avg_discount_rate").thresholds.evaluate(
                    by_region["华北"]["contracts"]["avg_discount_rate"]
                )
                == "red"
            ),
            "south_sept_sales_spike_detected": any(
                s["region"] == "华南" and s["column"] == "sales_expense_wan" for s in spikes
            ),
            "unapproved_custom_projects_found": len(unapproved_projects) >= 3,
        },
    }


def generate_all() -> dict[str, Any]:
    rng = random.Random(20240930)

    # Quarterly revenue actuals for 2023Q1..2024Q3 (7 quarters) across 4 regions x 3 products
    q_rev_actuals: dict[tuple[str, str], list[float]] = {
        ("华东", "企业SaaS"): [760.0, 815.0, 870.0, 930.0, 995.0, 1080.0, 1275.0],
        ("华东", "数据中台"): [380.0, 408.0, 435.0, 468.0, 498.0, 538.0, 625.0],
        ("华东", "AI分析插件"): [75.0, 90.0, 108.0, 125.0, 148.0, 174.0, 232.0],  # Modular add-on boom!
        ("华北", "企业SaaS"): [575.0, 610.0, 645.0, 685.0, 715.0, 755.0, 665.0],
        ("华北", "数据中台"): [440.0, 470.0, 498.0, 532.0, 555.0, 588.0, 490.0],
        ("华北", "AI分析插件"): [38.0, 44.0, 50.0, 58.0, 64.0, 72.0, 62.0],
        ("华南", "企业SaaS"): [350.0, 375.0, 398.0, 425.0, 452.0, 482.0, 515.0],
        ("华南", "数据中台"): [225.0, 240.0, 258.0, 276.0, 294.0, 314.0, 330.0],
        ("华南", "AI分析插件"): [25.0, 30.0, 36.0, 41.0, 46.0, 53.0, 62.0],
        ("西南", "企业SaaS"): [115.0, 128.0, 140.0, 152.0, 166.0, 182.0, 198.0],
        ("西南", "数据中台"): [72.0, 80.0, 88.0, 96.0, 106.0, 116.0, 124.0],
        ("西南", "AI分析插件"): [8.0, 10.0, 12.0, 14.0, 16.0, 21.0, 26.0],
    }

    customers = _build_dim_customers(rng)
    budgets = _build_budget_targets()
    projects, outsource_totals = _build_delivery_projects(rng, customers, q_rev_actuals)
    gl_entries, financials = _build_gl_and_financial_monthly(q_rev_actuals, outsource_totals)
    contracts = _build_customer_contracts(rng, customers)
    ar_invoices = _build_ar_invoices(rng, contracts)
    usage_tickets = _build_product_usage_tickets(rng, customers)
    headcount = _build_org_headcount()

    tables = {
        "dim_customers": customers,
        "budget_targets": budgets,
        "gl_financial_entries": gl_entries,
        "financial_monthly": financials,
        "customer_contracts": contracts,
        "ar_invoices": ar_invoices,
        "delivery_projects": projects,
        "product_usage_tickets_monthly": usage_tickets,
        "org_headcount": headcount,
    }

    for tname, rows in tables.items():
        _write_csv(TABLES_DIR / f"{tname}.csv", rows)

    _build_sqlite_db(DB_PATH, tables)
    truth = _compute_ground_truth(tables)
    GROUND_TRUTH_PATH.write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return truth


def main() -> None:
    truth = generate_all()
    print(f"Generated {truth['total_rows']} total rows across {len(truth['table_row_counts'])} tables:")
    for tname, cnt in truth["table_row_counts"].items():
        print(f"  - {tname}: {cnt} rows")
    print(f"SQLite DB: {DB_PATH} ({DB_PATH.stat().st_size / 1024:.1f} KB)")
    print("Plotline checks:", json.dumps(truth["plotline_checks"], ensure_ascii=False))


if __name__ == "__main__":
    main()
