"""Download real A-share listed company annual report PDFs from Cninfo (巨潮资讯网).

Usage:
    uv run python scripts/fetch_cninfo_reports.py
    uv run python scripts/fetch_cninfo_reports.py --codes 688111 600588 002230 300750 600519 --years 3
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pymupdf

DEFAULT_COMPANIES: list[tuple[str, str]] = [
    ("688111", "金山办公"),
    ("600588", "用友网络"),
    ("002230", "科大讯飞"),
    ("300750", "宁德时代"),
    ("600519", "贵州茅台"),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "Origin": "http://www.cninfo.com.cn",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}

EXCLUDE_KEYWORDS = (
    "摘要",
    "英文",
    "English",
    "更正公告",
    "补充公告",
    "取消",
    "半年度",
    "季度",
    "社会责任",
    "可持续发展",
    "ESG",
    "内控",
    "内部控制",
    "独立董事",
    "监事会",
    "审计报告",
    "财务报告",
    "业绩说明会",
    "提示性",
    "问询函",
)

YEAR_RE = re.compile(r"(20\d{2})\s*年?年度报告")


def resolve_org_id(client: httpx.Client, stock_code: str) -> tuple[str, str, str]:
    """Resolve A-share stock code to (orgId, secName, column) via Cninfo topSearch."""
    resp = client.post(
        "http://www.cninfo.com.cn/new/information/topSearch/query",
        data={"keyWord": stock_code, "maxNum": 10},
        timeout=20.0,
    )
    resp.raise_for_status()
    items = resp.json()
    for item in items:
        if str(item.get("code", "")).strip() == stock_code:
            org_id = str(item.get("orgId", "")).strip()
            name = str(item.get("zwjc", "")).strip() or stock_code
            category = str(item.get("category", "")).strip()
            column = "sse" if stock_code.startswith(("6", "9")) or "沪" in category else "szse"
            return org_id, name, column
    raise RuntimeError(f"无法在巨潮资讯网解析股票代码 {stock_code}")


def query_annual_reports(
    client: httpx.Client,
    stock_code: str,
    org_id: str,
    column: str,
    *,
    num_years: int = 3,
) -> list[dict[str, Any]]:
    """Query full annual report PDFs for a stock, returning the latest `num_years` distinct fiscal years."""
    payload = {
        "pageNum": 1,
        "pageSize": 30,
        "column": column,
        "tabName": "fulltext",
        "plate": "",
        "stock": f"{stock_code},{org_id}",
        "searchkey": "",
        "secid": "",
        "category": "category_ndbg_szsh",
        "trade": "",
        "seDate": "2022-01-01~2026-12-31",
        "sortName": "",
        "sortType": "",
        "isHLtitle": "true",
    }
    resp = client.post(
        "http://www.cninfo.com.cn/new/hisAnnouncement/query",
        data=payload,
        timeout=25.0,
    )
    resp.raise_for_status()
    data = resp.json()
    announcements = data.get("announcements") or []

    by_year: dict[str, dict[str, Any]] = {}
    for ann in announcements:
        title = re.sub(r"<[^>]+>", "", str(ann.get("announcementTitle") or "")).strip()
        adjunct = str(ann.get("adjunctUrl") or "").strip()
        if not adjunct.lower().endswith(".pdf"):
            continue
        if any(bad in title for bad in EXCLUDE_KEYWORDS):
            continue
        m = YEAR_RE.search(title)
        if not m:
            continue
        year = m.group(1)
        is_revised = ("修订" in title) or ("更新" in title) or ("更正" in title)
        existing = by_year.get(year)
        # Prefer revised/updated full version if multiple exist for same year; otherwise keep latest posted
        if existing is None or (is_revised and not existing.get("is_revised")):
            by_year[year] = {
                "year": year,
                "title": title,
                "adjunct_url": adjunct,
                "download_url": f"https://static.cninfo.com.cn/{adjunct.lstrip('/')}",
                "announcement_time": ann.get("announcementTime"),
                "is_revised": is_revised,
            }

    selected_years = sorted(by_year.keys(), reverse=True)[:num_years]
    return [by_year[y] for y in selected_years]


def sanitize_filename(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", text).strip("_")


def download_and_verify_pdf(client: httpx.Client, url: str, dest: Path) -> tuple[int, int]:
    """Download PDF and verify readability with PyMuPDF; returns (size_bytes, page_count)."""
    if dest.is_file() and dest.stat().st_size > 50_000:
        try:
            with pymupdf.open(dest) as doc:
                if len(doc) > 10:
                    return dest.stat().st_size, len(doc)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! 本地缓存 {dest.name} 校验失败，将重新下载: {exc}")

    with client.stream("GET", url, timeout=90.0, follow_redirects=True) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(".pdf.part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)
        tmp.replace(dest)

    with pymupdf.open(dest) as doc:
        pages = len(doc)
    return dest.stat().st_size, pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real A-share annual report PDFs from Cninfo.")
    parser.add_argument(
        "--codes",
        nargs="*",
        default=[code for code, _ in DEFAULT_COMPANIES],
        help="A-share stock codes to fetch (default: 5 representative companies).",
    )
    parser.add_argument("--years", type=int, default=3, help="Number of latest fiscal years per company.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/real_annual_reports"),
        help="Output directory for downloaded PDFs.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    with httpx.Client(headers=HEADERS, http2=False) as client:
        for code in args.codes:
            org_id, name, column = resolve_org_id(client, code)
            print(f"\n==> [{code}] {name} (orgId={org_id}, col={column})")
            reports = query_annual_reports(client, code, org_id, column, num_years=args.years)
            if not reports:
                print(f"  ! 未查到 {code} {name} 的年度报告 PDF")
                continue
            for item in reports:
                fname = sanitize_filename(f"{code}_{name}_{item['year']}年年度报告") + ".pdf"
                dest = out_dir / fname
                size_bytes, pages = download_and_verify_pdf(client, item["download_url"], dest)
                mb = size_bytes / (1024 * 1024)
                print(f"  ✓ {fname} ({mb:.2f} MB, {pages} 页)")
                manifest.append(
                    {
                        "stock_code": code,
                        "company_name": name,
                        "fiscal_year": item["year"],
                        "announcement_title": item["title"],
                        "filename": fname,
                        "local_path": str(dest.as_posix()),
                        "source_url": item["download_url"],
                        "size_bytes": size_bytes,
                        "pages": pages,
                    }
                )
                time.sleep(0.4)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    total_mb = sum(m["size_bytes"] for m in manifest) / (1024 * 1024)
    print(f"\n完成：共下载并校验 {len(manifest)} 份真实年报 PDF（合计 {total_mb:.2f} MB），清单已保存至 {manifest_path}")


if __name__ == "__main__":
    main()
