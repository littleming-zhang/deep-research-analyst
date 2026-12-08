"""Collect a diverse, 30-document bilingual long-document corpus for RAG evaluation.

Downloads publicly available, open-access / public-domain long documents across 8 domains:
1. academic             (5 PDFs) : arXiv papers (RAG, LLM reasoning, medicine, finance NLP, survey)
2. finance_macro        (5 PDFs) : FinanceBench public 10-K filings + Federal Reserve MPR reports
3. law_cn               (5 MDs)  : PRC Laws from public-domain GitHub repo LawRefBook/Laws
4. regulation_intl      (3 PDFs) : EU AI Act, EU GDPR, NIST AI RMF 1.0
5. standards_rfc        (4 PDFs) : NIST CSF 2.0, NIST SP 800-63B-4, IETF RFC 9114 & RFC 8446
6. science_engineering  (4 PDFs) : WHO Air Quality, WHO Physical Activity, IPCC AR6, NASA SE Handbook
7. whitepaper_cn        (3 PDFs) : CAICT Chinese industry/digital economy/AI whitepapers
8. software_eng         (2 PDFs) : OWASP ASVS 4.0.3 (EN) & CNCF Cloud Native Security / OWASP API Top 10

Also fetches Patronus AI's open-source `financebench_open_source.jsonl` (150 human-annotated QA pairs)
into `data/eval/external/` so questions matching our downloaded 10-K filings can be reused directly.

Usage:
    uv run python scripts/collect_eval_corpus.py
    uv run python scripts/collect_eval_corpus.py --target-count 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pymupdf as fitz

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


@dataclass
class DocSpec:
    doc_id: str
    filename: str
    domain: str
    language: str  # "zh" | "en"
    title: str
    urls: list[str]
    min_pages: int = 5
    min_chars: int = 5000
    notes: str = ""
    is_backup: bool = False


@dataclass
class CollectedDocRecord:
    doc_id: str
    filename: str
    relative_path: str
    domain: str
    language: str
    file_type: str
    title: str
    source_url: str
    file_size_bytes: int
    pages: int | None
    raw_chars: int
    sha256: str
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Static Curated Public Open-Access Document Pool
# ---------------------------------------------------------------------------

STATIC_SPECS: list[DocSpec] = [
    # 1. Academic Papers (5) — arXiv open access across AI, Medicine, Finance NLP
    DocSpec(
        doc_id="acad_01",
        filename="acad_01_rag_lewis_2020.pdf",
        domain="academic",
        language="en",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)",
        urls=["https://arxiv.org/pdf/2005.11401.pdf"],
        notes="Classic RAG paper; tables, citations, experiments",
    ),
    DocSpec(
        doc_id="acad_02",
        filename="acad_02_rag_survey_2023.pdf",
        domain="academic",
        language="en",
        title="Retrieval-Augmented Generation for Large Language Models: A Survey (Gao et al.)",
        urls=["https://arxiv.org/pdf/2312.10997.pdf"],
        notes="Two-column dense academic survey with taxonomy tables",
    ),
    DocSpec(
        doc_id="acad_03",
        filename="acad_03_deepseek_r1_2025.pdf",
        domain="academic",
        language="en",
        title="DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL (DeepSeek-AI, 2025)",
        urls=["https://arxiv.org/pdf/2501.12948.pdf"],
        notes="Long technical report with dense benchmark comparison tables",
    ),
    DocSpec(
        doc_id="acad_04",
        filename="acad_04_medpalm2_2023.pdf",
        domain="academic",
        language="en",
        title="Towards Expert-Level Medical Question Answering with LLMs (Med-PaLM 2, 2023)",
        urls=["https://arxiv.org/pdf/2305.09617.pdf"],
        notes="Biomedical/clinical AI long paper with physician evaluation tables",
    ),
    DocSpec(
        doc_id="acad_05",
        filename="acad_05_bloomberggpt_2023.pdf",
        domain="academic",
        language="en",
        title="BloombergGPT: A Large Language Model for Finance (Wu et al., 2023)",
        urls=["https://arxiv.org/pdf/2303.17564.pdf"],
        notes="65-page financial NLP paper with extensive multi-page benchmark tables",
    ),
    # 2. Macro / Central Bank Reports (2 static; +4 FinanceBench 10-Ks resolved dynamically)
    DocSpec(
        doc_id="fin_05",
        filename="fin_05_fed_mpr_2025_06.pdf",
        domain="finance_macro",
        language="en",
        title="Federal Reserve Monetary Policy Report (June 2025)",
        urls=[
            "https://www.federalreserve.gov/monetarypolicy/files/20250620_mprfullreport.pdf",
        ],
        notes="US Federal Reserve macroeconomic & inflation report (public domain)",
    ),
    DocSpec(
        doc_id="fin_06",
        filename="fin_06_fed_mpr_2024_07.pdf",
        domain="finance_macro",
        language="en",
        title="Federal Reserve Monetary Policy Report (July 2024)",
        urls=[
            "https://www.federalreserve.gov/monetarypolicy/files/20240705_mprfullreport.pdf",
        ],
        notes="2024 MPR enabling cross-year multi-hop macro comparisons",
    ),
    # 4. International Regulation & Governance (3)
    DocSpec(
        doc_id="reg_01",
        filename="reg_01_eu_ai_act_2024.pdf",
        domain="regulation_intl",
        language="en",
        title="Regulation (EU) 2024/1689 — European Union Artificial Intelligence Act",
        urls=["https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32024R1689"],
        notes="144-page official EU AI Act regulation with articles and annexes",
    ),
    DocSpec(
        doc_id="reg_02",
        filename="reg_02_eu_gdpr_2016.pdf",
        domain="regulation_intl",
        language="en",
        title="Regulation (EU) 2016/679 — General Data Protection Regulation (GDPR)",
        urls=["https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0679"],
        notes="88-page official EU GDPR text with recitals and 99 articles",
    ),
    DocSpec(
        doc_id="reg_03",
        filename="reg_03_nist_ai_rmf_1_0.pdf",
        domain="regulation_intl",
        language="en",
        title="NIST Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
        urls=["https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"],
        notes="NIST AI governance standard (GOVERN/MAP/MEASURE/MANAGE)",
    ),
    # 5. Security Standards & IETF Protocols (4)
    DocSpec(
        doc_id="std_01",
        filename="std_01_nist_csf_2_0.pdf",
        domain="standards_rfc",
        language="en",
        title="The NIST Cybersecurity Framework (CSF) 2.0 (NIST CSWP 29)",
        urls=["https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"],
        notes="Enterprise cybersecurity governance & control taxonomy",
    ),
    DocSpec(
        doc_id="std_02",
        filename="std_02_nist_sp800_63b.pdf",
        domain="standards_rfc",
        language="en",
        title="NIST SP 800-63B Digital Identity Guidelines: Authentication",
        urls=[
            "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63B-4.pdf",
            "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
        ],
        notes="AAL1/AAL2/AAL3 authentication assurance specifications & tables",
    ),
    DocSpec(
        doc_id="std_03",
        filename="std_03_rfc9114_http3.pdf",
        domain="standards_rfc",
        language="en",
        title="IETF RFC 9114 — HTTP/3 Protocol Specification",
        urls=["https://www.rfc-editor.org/rfc/rfc9114.pdf"],
        notes="Dense technical protocol spec with frame codes, error codes, state rules",
    ),
    DocSpec(
        doc_id="std_04",
        filename="std_04_rfc8446_tls13.txt",
        domain="standards_rfc",
        language="en",
        title="IETF RFC 8446 — The Transport Layer Security (TLS) Protocol Version 1.3",
        urls=["https://www.rfc-editor.org/rfc/rfc8446.txt"],
        min_pages=1,
        notes="160-page cryptographic protocol spec (TXT) with cipher suites and handshake tables",
    ),
    DocSpec(
        doc_id="std_05",
        filename="std_05_nist_zero_trust_800_207.pdf",
        domain="standards_rfc",
        language="en",
        title="NIST SP 800-207 — Zero Trust Architecture",
        urls=["https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf"],
        notes="Enterprise network & zero-trust security architecture standard",
    ),
    # 6. Healthcare, Climate, Meteorology & Aerospace Systems Engineering (4)
    DocSpec(
        doc_id="sci_01",
        filename="sci_01_ipcc_ar6_syr.pdf",
        domain="science_engineering",
        language="en",
        title="IPCC Sixth Assessment Report (AR6) Synthesis Report: Climate Change 2023",
        urls=[
            "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_LongerReport.pdf",
            "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf",
        ],
        notes="Climate science & policy synthesis with scenario tables and multi-column layout",
    ),
    DocSpec(
        doc_id="sci_02",
        filename="sci_02_nasa_systems_eng_handbook.pdf",
        domain="science_engineering",
        language="en",
        title="NASA Systems Engineering Handbook (NASA/SP-2016-6105 Rev 2)",
        urls=[
            "https://www.nasa.gov/wp-content/uploads/2018/09/nasa_systems_engineering_handbook_0.pdf",
            "https://ntrs.nasa.gov/api/citations/20170001761/downloads/20170001761.pdf",
        ],
        notes="290+ page aerospace systems engineering handbook (public domain)",
    ),
    DocSpec(
        doc_id="sci_03",
        filename="sci_03_graphcast_weather_2023.pdf",
        domain="science_engineering",
        language="en",
        title="GraphCast: Learning Skillful Medium-Range Global Weather Forecasting (DeepMind)",
        urls=["https://arxiv.org/pdf/2212.12794.pdf"],
        notes="Climate/meteorology deep-learning paper with atmospheric variable & benchmark tables",
    ),
    # 7. Chinese Industry Whitepapers & Technical Standards (3)
    DocSpec(
        doc_id="wp_cn_01",
        filename="wp_cn_01_caict_digital_econ_2025.pdf",
        domain="whitepaper_cn",
        language="zh",
        title="中国信通院《中国数字经济发展研究报告（2025年）》",
        urls=["https://www.caict.ac.cn/kxyj/qwfb/bps/202603/P020260323736507370748.pdf"],
        notes="Chinese macro digital economy report PDF with TOC, headers, charts & tables",
    ),
    DocSpec(
        doc_id="wp_cn_02",
        filename="wp_cn_02_caict_trustworthy_ai.pdf",
        domain="whitepaper_cn",
        language="zh",
        title="中国信通院《可信人工智能白皮书》",
        urls=[
            "https://www.caict.ac.cn/kxyj/qwfb/bps/202107/P020210709319866413974.pdf",
            "http://www.caict.ac.cn/kxyj/qwfb/bps/202107/P020210709319866413974.pdf",
        ],
        notes="Chinese AI governance & trustworthy AI whitepaper PDF",
    ),
    # 8. Software Engineering & Cloud-Native Security Manuals (3)
    DocSpec(
        doc_id="swe_01",
        filename="swe_01_owasp_asvs_4_0_3_en.pdf",
        domain="software_eng",
        language="en",
        title="OWASP Application Security Verification Standard (ASVS) 4.0.3 (EN)",
        urls=[
            "https://raw.githubusercontent.com/OWASP/ASVS/v4.0.3/4.0/OWASP%20Application%20Security%20Verification%20Standard%204.0.3-en.pdf"
        ],
        notes="Software security verification checklists & L1/L2/L3 requirement tables",
    ),
    DocSpec(
        doc_id="swe_02",
        filename="swe_02_owasp_asvs_4_0_3_zh.pdf",
        domain="software_eng",
        language="zh",
        title="OWASP 应用安全验证标准 (ASVS) 4.0.3 中文版",
        urls=[
            "https://raw.githubusercontent.com/OWASP/ASVS/v4.0.3/4.0/OWASP%20Application%20Security%20Verification%20Standard%204.0.3-zh-cn.pdf",
            "https://raw.githubusercontent.com/OWASP/ASVS/master/4.0/OWASP%20Application%20Security%20Verification%20Standard%204.0.3-zh-cn.pdf",
        ],
        notes="Chinese software security engineering verification standard PDF (enables cross-lingual EN/ZH tests)",
    ),
    DocSpec(
        doc_id="swe_03",
        filename="swe_03_cncf_cloud_native_security.pdf",
        domain="software_eng",
        language="en",
        title="CNCF Cloud Native Security Whitepaper v2",
        urls=[
            "https://raw.githubusercontent.com/cncf/tag-security/main/community/resources/security-whitepaper/v2/CNCF_cloud-native-security-whitepaper-May2022-v2.pdf"
        ],
        notes="Cloud-native Kubernetes & software supply chain architecture whitepaper",
    ),
    # Backups in case any external URL above fails or is rate-limited
    DocSpec(
        doc_id="bak_01",
        filename="bak_01_rfc6749_oauth2.txt",
        domain="standards_rfc",
        language="en",
        title="IETF RFC 6749 — The OAuth 2.0 Authorization Framework",
        urls=["https://www.rfc-editor.org/rfc/rfc6749.txt"],
        min_pages=1,
        notes="Backup protocol spec (TXT)",
        is_backup=True,
    ),
    DocSpec(
        doc_id="bak_02",
        filename="bak_02_attention_2017.pdf",
        domain="academic",
        language="en",
        title="Attention Is All You Need (Vaswani et al., 2017)",
        urls=["https://arxiv.org/pdf/1706.03762.pdf"],
        notes="Backup foundational Transformer paper",
        is_backup=True,
    ),
    DocSpec(
        doc_id="bak_03",
        filename="bak_03_llama2_2023.pdf",
        domain="academic",
        language="en",
        title="Llama 2: Open Foundation and Fine-Tuned Chat Models (Touvron et al., 2023)",
        urls=["https://arxiv.org/pdf/2307.09288.pdf"],
        notes="Backup 77-page LLM technical report with safety & eval tables",
        is_backup=True,
    ),
]


# ---------------------------------------------------------------------------
# Helpers: Validation & Streaming Download
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_file(
    path: Path,
    min_pages: int = 1,
    min_chars: int = 3000,
    expected_suffix: str | None = None,
) -> tuple[bool, int | None, int, str]:
    """Validate that a downloaded PDF or text/markdown file is intact and extractable."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False, None, 0, "file missing or < 1KB"

    suffix = (expected_suffix or path.suffix).lower()
    if suffix == ".pdf":
        header = path.read_bytes()[:8]
        if not header.startswith(b"%PDF-"):
            return False, None, 0, f"not a valid PDF header ({header!r})"
        try:
            with fitz.open(path) as doc:
                num_pages = len(doc)
                total_chars = 0
                for page in doc:
                    total_chars += len(page.get_text("text").strip())
        except Exception as exc:  # noqa: BLE001
            return False, None, 0, f"PyMuPDF open error: {exc}"
        if num_pages < min_pages:
            return False, num_pages, total_chars, f"too few pages ({num_pages} < {min_pages})"
        if total_chars < min_chars:
            return False, num_pages, total_chars, f"too few extractable chars ({total_chars} < {min_chars})"
        return True, num_pages, total_chars, "ok"

    # Markdown / Text
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return False, None, 0, f"UTF-8 decode error: {exc}"
    chars = len(text.strip())
    if chars < min_chars:
        return False, None, chars, f"text too short ({chars} < {min_chars})"
    return True, None, chars, "ok"


def download_file(
    client: httpx.Client,
    urls: list[str],
    dest: Path,
    min_pages: int = 1,
    min_chars: int = 3000,
    skip_existing: bool = True,
) -> tuple[str | None, int | None, int, str]:
    """Download from the first working URL in `urls` and validate the output file."""
    if skip_existing and dest.is_file():
        ok, pages, chars, reason = validate_file(dest, min_pages=min_pages, min_chars=min_chars)
        if ok:
            return "(cached_local)", pages, chars, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = "no urls"

    for url in urls:
        for attempt in range(2):
            try:
                with client.stream("GET", url, timeout=120.0) as resp:
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code} for {url}"
                        break
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                            if chunk:
                                f.write(chunk)
                ok, pages, chars, reason = validate_file(
                    tmp,
                    min_pages=min_pages,
                    min_chars=min_chars,
                    expected_suffix=dest.suffix.lower(),
                )
                if ok:
                    tmp.replace(dest)
                    return url, pages, chars, "downloaded"
                last_err = f"validation failed ({reason}) for {url}"
                tmp.unlink(missing_ok=True)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                tmp.unlink(missing_ok=True)
                if attempt == 0:
                    time.sleep(1.0)
    return None, None, 0, last_err


# ---------------------------------------------------------------------------
# Dynamic GitHub Collectors: FinanceBench (10-K PDFs + QA) & LawRefBook (CN Laws)
# ---------------------------------------------------------------------------


def resolve_financebench_specs(
    client: httpx.Client,
    external_dir: Path,
    count: int = 3,
) -> list[DocSpec]:
    """Download FinanceBench open-source QA JSONL and select `count` diverse 10-K PDFs."""
    qa_url = (
        "https://raw.githubusercontent.com/patronus-ai/financebench/main/"
        "data/financebench_open_source.jsonl"
    )
    qa_path = external_dir / "financebench_open_source.jsonl"
    qa_counts: Counter[str] = Counter()

    try:
        if not qa_path.is_file():
            resp = client.get(qa_url, timeout=60.0)
            if resp.status_code == 200 and len(resp.text) > 1000:
                qa_path.parent.mkdir(parents=True, exist_ok=True)
                qa_path.write_text(resp.text, encoding="utf-8")
                print(f"[INFO] Saved FinanceBench QA reference -> {qa_path}")
        if qa_path.is_file():
            for line in qa_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc_name = str(obj.get("doc_name", "")).strip()
                if doc_name:
                    qa_counts[doc_name] += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Could not fetch FinanceBench JSONL metadata: {exc}")

    # List actual PDFs in patronus-ai/financebench/pdfs via GitHub API
    specs: list[DocSpec] = []
    try:
        api_url = "https://api.github.com/repos/patronus-ai/financebench/contents/pdfs"
        resp = client.get(api_url, timeout=30.0)
        resp.raise_for_status()
        items = resp.json()
        # Filter 10-K PDFs of reasonable size (1MB ~ 15MB) and prioritize diverse companies with QA pairs
        candidates = []
        for item in items:
            name = str(item.get("name", ""))
            size = int(item.get("size", 0))
            dl_url = str(item.get("download_url", ""))
            if not name.lower().endswith(".pdf") or not dl_url:
                continue
            if "10K" not in name.upper():
                continue
            if not (400_000 <= size <= 18_000_000):
                continue
            stem = name[:-4]
            company = stem.split("_")[0].upper()
            candidates.append((qa_counts.get(stem, 0), -abs(size - 3_500_000), company, name, dl_url))

        # Sort by number of official FinanceBench QA pairs desc, then comfortable file size
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked_companies: set[str] = set()
        idx = 1
        for qa_n, _, company, name, dl_url in candidates:
            if company in picked_companies:
                continue
            picked_companies.add(company)
            safe_name = name.lower().replace(" ", "_")
            specs.append(
                DocSpec(
                    doc_id=f"fin_{idx:02d}",
                    filename=f"fin_{idx:02d}_{safe_name}",
                    domain="finance_macro",
                    language="en",
                    title=f"SEC 10-K Annual Report: {name[:-4]} (FinanceBench, {qa_n} official QAs)",
                    urls=[dl_url],
                    min_pages=15,
                    min_chars=20000,
                    notes=f"FinanceBench official 10-K filing; {qa_n} paired human QAs in financebench_open_source.jsonl",
                )
            )
            idx += 1
            if len(specs) >= count:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] GitHub API lookup for FinanceBench PDFs failed: {exc}")

    return specs


def resolve_chinese_law_specs(client: httpx.Client, count: int = 5) -> list[DocSpec]:
    """Locate 5 major PRC long-form law Markdown files in LawRefBook/Laws via GitHub tree API."""
    # Priority list of diverse, substantial Chinese statutes
    desired_laws = [
        ("law_cn_01", "law_cn_01_securities_law.md", "中华人民共和国证券法", "证券法"),
        ("law_cn_02", "law_cn_02_patent_law.md", "中华人民共和国专利法", "专利法"),
        ("law_cn_03", "law_cn_03_pipl.md", "中华人民共和国个人信息保护法", "个人信息保护法"),
        ("law_cn_04", "law_cn_04_data_security.md", "中华人民共和国数据安全法", "数据安全法"),
        ("law_cn_05", "law_cn_05_labor_contract.md", "中华人民共和国劳动合同法", "劳动合同法"),
        ("law_cn_06", "law_cn_06_cybersecurity.md", "中华人民共和国网络安全法", "网络安全法"),
        ("law_cn_07", "law_cn_07_antimonopoly.md", "中华人民共和国反垄断法", "反垄断法"),
        ("law_cn_08", "law_cn_08_copyright_law.md", "中华人民共和国著作权法", "著作权法"),
        ("law_cn_09", "law_cn_09_env_protection.md", "中华人民共和国环境保护法", "环境保护法"),
    ]

    tree_paths: list[str] = []
    default_branch = "master"
    for branch in ("master", "main"):
        try:
            url = f"https://api.github.com/repos/LawRefBook/Laws/git/trees/{branch}?recursive=1"
            resp = client.get(url, timeout=30.0)
            if resp.status_code == 200:
                default_branch = branch
                tree_paths = [
                    str(node["path"])
                    for node in resp.json().get("tree", [])
                    if node.get("type") == "blob" and str(node.get("path", "")).endswith(".md")
                ]
                break
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] LawRefBook tree lookup ({branch}) failed: {exc}")

    specs: list[DocSpec] = []
    for doc_id, filename, full_title, short_kw in desired_laws:
        matches = [
            p
            for p in tree_paths
            if (
                p.endswith((f"/{short_kw}.md", f"/{full_title}.md"))
                or p == f"{short_kw}.md"
            )
            and "修正" not in p
            and "草案" not in p
            and "解释" not in p
        ]
        if not matches:
            matches = [
                p
                for p in tree_paths
                if short_kw in Path(p).stem and "草案" not in p and "解释" not in p and "司法" not in p
            ]
        if not matches:
            continue
        # Prefer shortest canonical path (usually the main statute file)
        matches.sort(key=lambda p: (len(Path(p).stem), len(p)))
        best_path = matches[0]
        encoded_path = "/".join(quote(seg) for seg in best_path.split("/"))
        raw_url = f"https://raw.githubusercontent.com/LawRefBook/Laws/{default_branch}/{encoded_path}"
        specs.append(
            DocSpec(
                doc_id=doc_id,
                filename=filename,
                domain="law_cn",
                language="zh",
                title=f"《{full_title}》（LawRefBook 公有领域法规文本）",
                urls=[raw_url],
                min_pages=1,
                min_chars=5000,
                notes=f"Public-domain PRC statute Markdown ({best_path})",
                is_backup=len(specs) >= count,
            )
        )

    return specs


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect 30+ diverse long documents for RAG evaluation.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval/corpus"),
        help="Destination directory for downloaded documents",
    )
    ap.add_argument(
        "--external-dir",
        type=Path,
        default=Path("data/eval/external"),
        help="Destination directory for external public QA reference files",
    )
    ap.add_argument(
        "--target-count",
        type=int,
        default=30,
        help="Target total number of validated documents",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present and valid",
    )
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.external_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    with httpx.Client(follow_redirects=True, headers=headers) as client:
        print("Resolving dynamic public repositories (FinanceBench & LawRefBook/Laws)...")
        fb_specs = resolve_financebench_specs(client, args.external_dir, count=4)
        law_specs = resolve_chinese_law_specs(client, count=7)
        print(f"  -> FinanceBench 10-K specs: {len(fb_specs)}")
        print(f"  -> Chinese Law specs      : {len(law_specs)}")

        primary_specs = [s for s in STATIC_SPECS if not s.is_backup]
        primary_specs.extend(fb_specs)
        primary_specs.extend([s for s in law_specs if not s.is_backup])

        backup_specs = [s for s in STATIC_SPECS if s.is_backup]
        backup_specs.extend([s for s in law_specs if s.is_backup])

        # Also add OWASP ASVS Chinese & CNCF Cloud Native Security into primary to reach 30 cleanly
        # (22 static non-backup + 3 FinanceBench + 5 CN laws = 30 primary!)
        print(f"Primary targets: {len(primary_specs)} | Backups available: {len(backup_specs)}\n")

        records: list[CollectedDocRecord] = []
        failed: list[tuple[str, str]] = []

        def _process_spec(spec: DocSpec) -> bool:
            dest = out_dir / spec.domain / spec.filename
            url_used, pages, chars, status = download_file(
                client=client,
                urls=spec.urls,
                dest=dest,
                min_pages=spec.min_pages,
                min_chars=spec.min_chars,
                skip_existing=not args.force,
            )
            if url_used is None:
                print(f"  [FAIL] {spec.doc_id} ({spec.filename}) -> {status}")
                failed.append((spec.doc_id, status))
                return False

            size_mb = dest.stat().st_size / (1024 * 1024)
            pg_str = f"{pages}p" if pages is not None else "md"
            print(
                f"  [OK  ] {spec.doc_id:<9} | {spec.domain:<19} | {spec.language} | "
                f"{pg_str:>5} | {chars:>8,} chars | {size_mb:5.2f} MB | {status} | {spec.filename}"
            )
            records.append(
                CollectedDocRecord(
                    doc_id=spec.doc_id,
                    filename=spec.filename,
                    relative_path=dest.as_posix(),
                    domain=spec.domain,
                    language=spec.language,
                    file_type=(
                        "pdf"
                        if dest.suffix.lower() == ".pdf"
                        else ("markdown" if dest.suffix.lower() == ".md" else "text")
                    ),
                    title=spec.title,
                    source_url=spec.urls[0] if url_used == "(cached_local)" else url_used,
                    file_size_bytes=dest.stat().st_size,
                    pages=pages,
                    raw_chars=chars,
                    sha256=_sha256_file(dest)[:16],
                    notes=spec.notes,
                )
            )
            return True

        for spec in primary_specs:
            _process_spec(spec)

        # Top up from backup specs if any primary failed or target_count not yet reached
        for bspec in backup_specs:
            if len(records) >= args.target_count:
                break
            _process_spec(bspec)

    # Save manifest.json
    manifest_path = out_dir / "manifest.json"
    domain_counts = dict(Counter(r.domain for r in records))
    lang_counts = dict(Counter(r.language for r in records))
    manifest = {
        "total_documents": len(records),
        "total_pages_pdf": sum(r.pages or 0 for r in records),
        "total_raw_chars": sum(r.raw_chars for r in records),
        "domain_distribution": domain_counts,
        "language_distribution": lang_counts,
        "documents": [asdict(r) for r in records],
        "failed_attempts": [{"doc_id": d, "reason": msg} for d, msg in failed],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"Collection complete: {len(records)}/{args.target_count} documents validated.")
    print(f"Total PDF pages    : {manifest['total_pages_pdf']:,}")
    print(f"Total raw chars    : {manifest['total_raw_chars']:,}")
    print(f"Domains            : {domain_counts}")
    print(f"Languages          : {lang_counts}")
    print(f"Manifest saved to  : {manifest_path.as_posix()}")
    if failed:
        print(f"Failed attempts ({len(failed)}): {failed}")
    if len(records) < args.target_count:
        sys.exit(2)


if __name__ == "__main__":
    main()
