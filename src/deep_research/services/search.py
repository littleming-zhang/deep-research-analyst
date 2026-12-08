"""Resilient Web Search services: Tavily primary + keyless DuckDuckGo fallback + URL dedup.

Completely decoupled from LangGraph (implements `SearchService` Protocol).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx

from deep_research.core.config import AppSettings
from deep_research.core.observability import record_fallback, record_tool_call
from deep_research.services.interfaces import SearchResult, SearchService
from deep_research.services.stubs import StubSearchService

logger = logging.getLogger(__name__)

TRACKING_QUERY_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "spm",
        "ref",
        "fbclid",
        "gclid",
        "msclkid",
    }
)

AUTHORITATIVE_EXACT_DOMAINS = frozenset(
    {
        "arxiv.org",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "sec.gov",
        "federalreserve.gov",
        "imf.org",
        "worldbank.org",
        "oecd.org",
        "who.int",
        "nist.gov",
        "ietf.org",
        "github.com",
        "huggingface.co",
        "pytorch.org",
        "openai.com",
        "anthropic.com",
        "deepmind.google",
        "ai.google.dev",
        "deepseek.com",
        "langchain.com",
        "python.org",
        "w3.org",
        "gov.cn",
        "stats.gov.cn",
        "pbc.gov.cn",
        "csrc.gov.cn",
    }
)

REPUTABLE_EXACT_DOMAINS = frozenset(
    {
        "reuters.com",
        "bloomberg.com",
        "ft.com",
        "wsj.com",
        "economist.com",
        "cnbc.com",
        "techcrunch.com",
        "theverge.com",
        "wired.com",
        "arstechnica.com",
        "infoq.com",
        "wikipedia.org",
        "mckinsey.com",
        "gartner.com",
        "bcg.com",
        "bain.com",
        "deloitte.com",
        "pwc.com",
        "kpmg.com",
        "caixin.com",
        "cls.cn",
        "36kr.com",
        "wallstreetcn.com",
        "jiqizhixin.com",
        "qbitai.com",
        "semianalysis.com",
    }
)

LOW_PRIORITY_DOMAINS = frozenset(
    {
        "baijiahao.baidu.com",
        "sohu.com",
        "163.com",
        "sina.com.cn",
        "medium.com",
    }
)

_DDG_TIMELIMIT_MAP = {
    "day": "d",
    "week": "w",
    "month": "m",
    "year": "y",
}

_TIER_RANK = {
    "authoritative": 4,
    "reputable": 3,
    "standard": 2,
    "low": 1,
    "blocked": 0,
}

_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})[-/.年](\d{1,2})(?:[-/.月](\d{1,2}))?")
_YEAR_ONLY_RE = re.compile(r"^\s*((?:19|20)\d{2})\s*$")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ACADEMIC_QUERY_RE = re.compile(
    r"(?:\barxiv\b|\bpaper\b|\bpreprint\b|\bbenchmark\b|\bstate[- ]of[- ]the[- ]art\b|\bsota\b|"
    r"\btransformer\b|\battention\b|\bquantization\b|\bablation\b|\bneural\b|\bllm\b|"
    r"论文|综述|预印本|基准测试|消融实验|算法原理|模型架构|学术研究)",
    flags=re.IGNORECASE,
)

_TItem = TypeVar("_TItem", SearchResult, dict[str, Any])


def parse_published_date(date_str: str) -> date | None:
    """Parse heterogeneous web/search published date strings into a `date` object."""
    raw = (date_str or "").strip()
    if not raw:
        return None

    # 1. Fast path: ISO 8601 datetime or YYYY-MM-DD / YYYY年MM月DD日
    m = _ISO_DATE_RE.search(raw)
    if m:
        year = int(m.group(1))
        month = int(m.group(2))
        day = int(m.group(3)) if m.group(3) else 15
        try:
            return date(year, month, day)
        except ValueError:
            pass

    # 2. RFC 2822 / HTTP-date (e.g. "Tue, 18 Nov 2026 09:00:00 GMT")
    try:
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            return dt.date()
    except (TypeError, ValueError):
        pass

    # 3. Common textual English dates (e.g. "Nov 18, 2026", "November 18, 2026")
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw[:32], fmt).date()
        except ValueError:
            continue

    # 4. Bare year fallback (e.g. "2025")
    ym = _YEAR_ONLY_RE.match(raw)
    if ym:
        return date(int(ym.group(1)), 7, 1)

    return None


def compute_recency_multiplier(
    published_date: str,
    *,
    reference_date: date | None = None,
    half_life_days: float = 180.0,
    time_sensitive: bool = False,
) -> float:
    """Compute an exponential time-decay multiplier from `published_date`.

    - Missing/unparseable dates return `1.0` (neutral, avoiding penalizing evergreen docs).
    - Standard queries apply a gentle decay in `[0.92, 1.08]`.
    - Time-sensitive queries (`time_range` set or `topic == "news"`) apply a stronger decay
      in `[0.75, 1.18]` so fresh disclosures decisively outrank stale articles.
    """
    parsed = parse_published_date(published_date)
    if parsed is None:
        return 1.0

    ref = reference_date or date.today()
    age_days = max(0, (ref - parsed).days)
    hl = max(7.0, float(half_life_days))
    decay = math.exp(-math.log(2.0) * (age_days / hl))

    if time_sensitive:
        return round(0.75 + 0.43 * decay, 4)
    return round(0.92 + 0.16 * decay, 4)


def _extract_text_shingles(text: str) -> set[str]:
    """Build bilingual (EN word 2-grams + ZH char 3-grams) shingles for near-duplicate detection."""
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip().lower())
    if not cleaned:
        return set()

    shingles: set[str] = set()
    en_words = _WORD_RE.findall(cleaned)
    if len(en_words) >= 2:
        for i in range(len(en_words) - 1):
            shingles.add(f"w:{en_words[i]}_{en_words[i + 1]}")
    else:
        for w in en_words:
            shingles.add(f"w:{w}")

    for run in _CJK_RUN_RE.findall(cleaned):
        if len(run) < 3:
            shingles.add(f"c:{run}")
        else:
            for i in range(len(run) - 2):
                shingles.add(f"c:{run[i : i + 3]}")

    return shingles


def compute_simhash(text: str) -> int:
    """Compute a deterministic 64-bit SimHash fingerprint over bilingual shingles."""
    shingles = _extract_text_shingles(text)
    if not shingles:
        return 0
    weights = [0] * 64
    for token in shingles:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    fingerprint = 0
    for bit, total in enumerate(weights):
        if total >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def simhash_similarity(hash_a: int, hash_b: int) -> float:
    """Return normalized SimHash similarity in `[0.0, 1.0]` based on 64-bit Hamming distance."""
    if hash_a == 0 or hash_b == 0:
        return 0.0
    dist = (hash_a ^ hash_b).bit_count()
    return 1.0 - (dist / 64.0)


def compute_content_similarity(text_a: str, text_b: str) -> float:
    """Estimate near-duplicate similarity between two web texts (handles syndicated reposts).

    Combines shingle Jaccard and containment (`|A & B| / min(|A|, |B|)`) so that a repost
    wrapped with extra site header/footer boilerplate is still accurately detected.
    """
    shingles_a = _extract_text_shingles(text_a)
    shingles_b = _extract_text_shingles(text_b)
    if len(shingles_a) < 8 or len(shingles_b) < 8:
        return 0.0
    inter = len(shingles_a & shingles_b)
    if inter == 0:
        return 0.0
    union = len(shingles_a | shingles_b)
    jaccard = inter / union
    containment = inter / min(len(shingles_a), len(shingles_b))
    # Weight containment higher so syndications with boilerplate wrappers are caught cleanly,
    # while requiring meaningful Jaccard overlap when lengths differ drastically.
    len_ratio = min(len(shingles_a), len(shingles_b)) / max(len(shingles_a), len(shingles_b))
    if len_ratio < 0.35:
        return jaccard
    return max(jaccard, 0.7 * containment + 0.3 * jaccard)


def _item_field(item: SearchResult | dict[str, Any], name: str, default: Any = "") -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _dedup_quality_key(item: SearchResult | dict[str, Any]) -> tuple[int, int, float, int]:
    """Preference order when collapsing near-duplicate syndicated articles."""
    tier = str(_item_field(item, "credibility_tier", "standard") or "standard")
    fetched = 1 if _item_field(item, "fetched_full_text", False) else 0
    score = float(_item_field(item, "score", 0.0) or 0.0)
    parsed = parse_published_date(str(_item_field(item, "published_date", "") or ""))
    # Earlier original publication wins ties when dates are known; unknown date ranks lowest.
    earliest_bonus = -parsed.toordinal() if parsed is not None else -10_000_000
    return (_TIER_RANK.get(tier, 2), fetched, score, earliest_bonus)


def deduplicate_near_duplicate_results(
    items: Sequence[_TItem],
    *,
    similarity_threshold: float = 0.78,
    min_chars: int = 60,
) -> list[_TItem]:
    """Collapse syndicated/reposted web results with near-identical content across different URLs.

    Preserves input ranking order while upgrading a kept slot when a later duplicate has higher
    source credibility / fetched full text.
    """
    kept: list[_TItem] = []
    kept_texts: list[str] = []
    kept_hashes: list[int] = []

    for item in items:
        body = str(_item_field(item, "content", "") or _item_field(item, "snippet", "") or "").strip()
        if len(body) < min_chars:
            kept.append(item)
            kept_texts.append(body)
            kept_hashes.append(0)
            continue

        cur_hash = compute_simhash(body)
        dup_idx: int | None = None
        for idx, prev_text in enumerate(kept_texts):
            if len(prev_text) < min_chars:
                continue
            # Fast SimHash pre-filter before exact shingle comparison
            prev_hash = kept_hashes[idx]
            if prev_hash and cur_hash and simhash_similarity(cur_hash, prev_hash) < 0.62:
                continue
            if compute_content_similarity(body, prev_text) >= similarity_threshold:
                dup_idx = idx
                break

        if dup_idx is None:
            kept.append(item)
            kept_texts.append(body)
            kept_hashes.append(cur_hash)
        elif _dedup_quality_key(item) > _dedup_quality_key(kept[dup_idx]):
            kept[dup_idx] = item
            kept_texts[dup_idx] = body
            kept_hashes[dup_idx] = cur_hash

    return kept


def is_academic_query(query: str) -> bool:
    """Heuristic detector for queries that benefit from vertical arXiv academic paper search."""
    return bool(_ACADEMIC_QUERY_RE.search(query or ""))


def extract_domain(url: str) -> str:
    """Return canonical lowercase domain without leading `www.`."""
    host = (urlparse((url or "").strip()).hostname or "").lower()
    return host.removeprefix("www.")


def _domain_matches(domain: str, candidate: str) -> bool:
    return domain == candidate or domain.endswith(f".{candidate}")


def classify_domain_credibility(
    url_or_domain: str,
    blocked_domains: Sequence[str] = (),
) -> tuple[str, float]:
    """Classify a web source into credibility tiers and return `(tier, multiplier)`.

    Tiers:
        - `blocked` (0.0): explicitly excluded low-value / login-wall sites
        - `authoritative` (1.25): official gov/edu/standards/papers/vendor docs
        - `reputable` (1.12): mainstream financial/tech media & consulting firms
        - `low` (0.82): noisy UGC / content aggregator farms
        - `standard` (1.0): neutral web sources
    """
    domain = (
        extract_domain(url_or_domain)
        if "://" in url_or_domain
        else url_or_domain.strip().lower().removeprefix("www.")
    )
    if not domain:
        return "standard", 1.0

    for blocked in blocked_domains:
        b = blocked.strip().lower().removeprefix("www.")
        if b and _domain_matches(domain, b):
            return "blocked", 0.0

    if (
        domain.endswith((".gov", ".gov.cn", ".edu", ".edu.cn", ".ac.uk", ".mil"))
        or domain.startswith(("docs.", "developer.", "developers.", "ir.", "investor."))
        or any(_domain_matches(domain, d) for d in AUTHORITATIVE_EXACT_DOMAINS)
    ):
        return "authoritative", 1.25

    if any(_domain_matches(domain, d) for d in REPUTABLE_EXACT_DOMAINS):
        return "reputable", 1.12

    if any(_domain_matches(domain, d) for d in LOW_PRIORITY_DOMAINS):
        return "low", 0.82

    return "standard", 1.0


def fuse_and_rank_web_results(
    query_hits: Sequence[tuple[str, Sequence[SearchResult]]],
    *,
    top_k: int = 6,
    max_results_per_domain: int = 2,
    rrf_k: int = 60,
    enable_credibility_boost: bool = True,
    blocked_domains: Sequence[str] = (),
    enable_time_decay: bool = True,
    time_sensitive: bool = False,
    time_decay_half_life_days: float = 180.0,
    reference_date: date | None = None,
    enable_content_dedup: bool = True,
    content_dedup_threshold: float = 0.78,
) -> list[SearchResult]:
    """Cross-query RRF fusion + credibility + time decay + content dedup + domain diversity cap.

    - Deduplicates by canonical normalized URL across all queries and hops.
    - Filters out `blocked_domains`.
    - Boosts authoritative/reputable sources and penalizes noisy aggregator farms.
    - Applies exponential time-decay weighting based on `published_date`.
    - Collapses syndicated near-duplicate content across different domains.
    - Caps results per domain (`max_results_per_domain`) so one website cannot monopolize context.
    """
    rrf_scores: dict[str, float] = {}
    best_item_map: dict[str, SearchResult] = {}
    best_query_map: dict[str, tuple[str, float]] = {}

    for query_str, hits in query_hits:
        for rank_idx, item in enumerate(hits, start=1):
            domain = item.domain or extract_domain(item.url)
            tier, _mult = classify_domain_credibility(domain, blocked_domains=blocked_domains)
            if tier == "blocked":
                continue

            key = normalize_url(item.url) or f"title:{item.title.strip().lower()}"
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank_idx)

            prev = best_item_map.get(key)
            item_len = len(item.content or item.snippet)
            if prev is None:
                best_item_map[key] = item
                best_query_map[key] = (query_str, item.score)
            else:
                prev_len = len(prev.content or prev.snippet)
                # Keep full fetched text if already enriched, otherwise prefer higher score / richer text
                if not prev.fetched_full_text and (
                    item.fetched_full_text or (item.score, item_len) > (prev.score, prev_len)
                ):
                    best_item_map[key] = item
                if item.score > best_query_map[key][1]:
                    best_query_map[key] = (query_str, item.score)

    scored_entries: list[tuple[float, str, str, SearchResult]] = []
    for key, item in best_item_map.items():
        domain = item.domain or extract_domain(item.url)
        tier, mult = classify_domain_credibility(domain, blocked_domains=blocked_domains)
        if not enable_credibility_boost:
            mult = 1.0
        # Combine cross-query RRF (normalized around ~0.016 per hit) with provider relevance score
        base_score = rrf_scores[key] * 25.0 + max(0.0, min(1.0, item.score)) * 0.6
        recency_mult = (
            compute_recency_multiplier(
                item.published_date,
                reference_date=reference_date,
                half_life_days=time_decay_half_life_days,
                time_sensitive=time_sensitive,
            )
            if enable_time_decay
            else 1.0
        )
        final_score = base_score * mult * recency_mult
        scored_entries.append((final_score, domain, tier, item))

    scored_entries.sort(key=lambda entry: entry[0], reverse=True)

    candidates: list[SearchResult] = []
    for final_score, domain, tier, item in scored_entries:
        key = normalize_url(item.url) or f"title:{item.title.strip().lower()}"
        src_query = item.source_query or best_query_map[key][0]
        candidates.append(
            SearchResult(
                title=item.title.strip(),
                url=item.url.strip(),
                snippet=item.snippet.strip(),
                content=(item.content or item.snippet).strip(),
                score=round(final_score, 4),
                published_date=item.published_date,
                domain=domain,
                credibility_tier=tier,
                fetched_full_text=item.fetched_full_text,
                source_query=src_query,
            )
        )

    if enable_content_dedup and len(candidates) > 1:
        candidates = deduplicate_near_duplicate_results(
            candidates,
            similarity_threshold=content_dedup_threshold,
        )

    selected: list[SearchResult] = []
    domain_counts: dict[str, int] = {}
    for item in candidates:
        if len(selected) >= top_k:
            break
        if item.domain and domain_counts.get(item.domain, 0) >= max_results_per_domain:
            continue
        if item.domain:
            domain_counts[item.domain] = domain_counts.get(item.domain, 0) + 1
        selected.append(item)

    return selected


def normalize_url(url: str) -> str:
    """Canonicalize URLs so tracking parameters or trailing slashes don't cause duplicate hits."""
    raw = url.strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            "",
            urlencode(clean_query, doseq=True),
            "",
        )
    )


def deduplicate_and_trim_results(
    results: Sequence[SearchResult],
    top_k: int = 6,
    max_chars_per_result: int = 1600,
    max_total_chars: int = 9000,
) -> list[SearchResult]:
    """Deduplicate by canonical URL, rank by relevance score, and enforce context char budgets."""
    by_url: dict[str, SearchResult] = {}
    for item in results:
        key = normalize_url(item.url) or f"title:{item.title.strip().lower()}"
        existing = by_url.get(key)
        if existing is None:
            by_url[key] = item
        else:
            # Prefer higher relevance score, or richer content on tie
            item_len = len(item.content or item.snippet)
            existing_len = len(existing.content or existing.snippet)
            if (item.score, item_len) > (existing.score, existing_len):
                by_url[key] = item

    ranked = sorted(by_url.values(), key=lambda r: r.score, reverse=True)

    cleaned: list[SearchResult] = []
    used_chars = 0
    for item in ranked:
        if len(cleaned) >= top_k:
            break
        remaining = max_total_chars - used_chars
        if remaining <= 120:
            break

        budget = min(max_chars_per_result, remaining)
        raw_body = (item.content or item.snippet or "").strip()
        if len(raw_body) > budget:
            raw_body = raw_body[: budget - 12].rstrip() + "...[已截断]"

        cleaned.append(
            SearchResult(
                title=item.title.strip(),
                url=item.url.strip(),
                snippet=item.snippet.strip()[:400],
                content=raw_body,
                score=item.score,
            )
        )
        used_chars += len(raw_body) + len(item.title) + len(item.url)

    return cleaned


class TavilySearchService:
    """Primary web search provider backed by Tavily REST API with exponential retry."""

    ENDPOINT = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str,
        search_depth: str = "basic",
        timeout_seconds: int = 20,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.search_depth = search_depth
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self._http_client = http_client

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        if not self.api_key:
            raise ValueError("未配置 TAVILY_API_KEY")

        payload: dict[str, object] = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": self.search_depth,
            "max_results": max_results,
            "topic": "news" if topic == "news" else "general",
            "include_answer": False,
            "include_raw_content": self.search_depth == "advanced",
        }
        if time_range in {"day", "week", "month", "year"}:
            payload["time_range"] = time_range

        last_exc: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.ENDPOINT, json=payload, timeout=self.timeout_seconds
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(self.ENDPOINT, json=payload)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Tavily transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                record_tool_call(
                    "search.tavily",
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                )
                return self._parse_response(data)
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                is_retryable = not isinstance(exc, httpx.HTTPStatusError) or (
                    exc.response.status_code in {429, 500, 502, 503, 504}
                )
                if not is_retryable or attempt >= self.max_retries:
                    break
                backoff = 0.5 * (2**attempt)
                logger.warning(
                    "Tavily search attempt %d failed (%s); retrying in %.1fs",
                    attempt + 1,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

        record_tool_call(
            "search.tavily",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error=True,
        )
        raise RuntimeError(f"Tavily 搜索失败: {last_exc}") from last_exc

    @staticmethod
    def _parse_response(data: dict) -> list[SearchResult]:
        results: list[SearchResult] = []
        for item in data.get("results", []):
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            snippet = str(item.get("content") or "").strip()
            raw_content = str(item.get("raw_content") or "").strip()
            pub_date = str(item.get("published_date") or "").strip()
            score = float(item.get("score") or 0.0)
            if not url:
                continue
            domain = extract_domain(url)
            tier, _ = classify_domain_credibility(domain)
            results.append(
                SearchResult(
                    title=title or url,
                    url=url,
                    snippet=snippet,
                    content=raw_content or snippet,
                    score=score,
                    published_date=pub_date,
                    domain=domain,
                    credibility_tier=tier,
                    fetched_full_text=bool(raw_content),
                )
            )
        return results


class DuckDuckGoSearchService:
    """Keyless fallback web search provider using `ddgs`."""

    def __init__(self, timeout_seconds: int = 15) -> None:
        self.timeout_seconds = timeout_seconds

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        from ddgs import DDGS

        timelimit = _DDG_TIMELIMIT_MAP.get(time_range or "")
        started = time.perf_counter()
        try:
            ddgs = DDGS(timeout=self.timeout_seconds)
            if topic == "news" and hasattr(ddgs, "news"):
                raw_items = ddgs.news(query, max_results=max_results, timelimit=timelimit)
            else:
                raw_items = ddgs.text(query, max_results=max_results, timelimit=timelimit)
        except Exception:
            record_tool_call(
                "search.ddg",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error=True,
            )
            raise
        record_tool_call(
            "search.ddg",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        results: list[SearchResult] = []
        for idx, item in enumerate(raw_items or []):
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or url).strip()
            body = str(item.get("body") or item.get("snippet") or "").strip()
            pub_date = str(item.get("date") or "").strip()
            if not url:
                continue
            # Assign descending synthetic rank score so top DDG results stay prioritized
            score = max(0.1, 0.8 - idx * 0.05)
            domain = extract_domain(url)
            tier, _ = classify_domain_credibility(domain)
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=body,
                    content=body,
                    score=score,
                    published_date=pub_date,
                    domain=domain,
                    credibility_tier=tier,
                )
            )
        return results


class FallbackSearchService:
    """Tries configured SearchService providers in priority order with transparent fallback."""

    def __init__(self, providers: list[tuple[str, SearchService]]) -> None:
        if not providers:
            raise ValueError("FallbackSearchService requires at least one search provider.")
        self.providers = providers

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        errors: list[str] = []
        for idx, (name, provider) in enumerate(self.providers):
            next_name = self.providers[idx + 1][0] if idx + 1 < len(self.providers) else ""
            try:
                try:
                    results = provider.search(
                        query,
                        max_results=max_results,
                        time_range=time_range,
                        topic=topic,
                    )
                except TypeError:
                    # Backward compatibility for simple custom/mock SearchService providers
                    results = provider.search(query, max_results=max_results)
                if results:
                    return results
                logger.warning("Search provider '%s' returned 0 results; trying fallback.", name)
                if next_name:
                    record_fallback(
                        "search",
                        from_provider=name,
                        to_provider=next_name,
                        reason="empty_results",
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Search provider '%s' failed (%s); trying fallback.", name, exc)
                errors.append(f"{name}: {exc}")
                if next_name:
                    record_fallback(
                        "search",
                        from_provider=name,
                        to_provider=next_name,
                        reason=str(exc),
                    )

        if errors:
            raise RuntimeError("所有联网搜索源均调用失败: " + " | ".join(errors))
        return []


class ArxivSearchService:
    """Keyless vertical academic search provider backed by arXiv Atom API."""

    ENDPOINT = "https://export.arxiv.org/api/query"
    _ATOM_NS: ClassVar[dict[str, str]] = {"atom": "http://www.w3.org/2005/Atom"}

    def __init__(
        self,
        timeout_seconds: int = 12,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search(
        self,
        query: str,
        max_results: int = 3,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        params = {
            "search_query": f"all:{clean_q}",
            "start": 0,
            "max_results": max(1, min(max_results, 10)),
            "sortBy": "submittedDate" if time_range in {"day", "week", "month"} else "relevance",
            "sortOrder": "descending",
        }

        started = time.perf_counter()
        try:
            if self._http_client is not None:
                resp = self._http_client.get(
                    self.ENDPOINT, params=params, timeout=self.timeout_seconds
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    resp = client.get(self.ENDPOINT, params=params)
            resp.raise_for_status()
            record_tool_call(
                "search.arxiv",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            return self._parse_atom(resp.text)
        except Exception:
            record_tool_call(
                "search.arxiv",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error=True,
            )
            raise

    @classmethod
    def _parse_atom(cls, xml_text: str) -> list[SearchResult]:
        if not xml_text or not xml_text.strip():
            return []
        root = ET.fromstring(xml_text)
        results: list[SearchResult] = []
        entries = root.findall("atom:entry", cls._ATOM_NS)
        for idx, entry in enumerate(entries):
            title = _WHITESPACE_RE.sub(
                " ", (entry.findtext("atom:title", default="", namespaces=cls._ATOM_NS) or "").strip()
            )
            summary = _WHITESPACE_RE.sub(
                " ",
                (entry.findtext("atom:summary", default="", namespaces=cls._ATOM_NS) or "").strip(),
            )
            published_raw = (
                entry.findtext("atom:published", default="", namespaces=cls._ATOM_NS) or ""
            ).strip()
            pub_date = published_raw[:10] if len(published_raw) >= 10 else published_raw

            entry_id = (entry.findtext("atom:id", default="", namespaces=cls._ATOM_NS) or "").strip()
            pdf_url = ""
            for link in entry.findall("atom:link", cls._ATOM_NS):
                if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                    pdf_url = link.attrib.get("href", "").strip()
                    break
            url = pdf_url or entry_id
            if not url:
                continue

            authors = [
                (a.findtext("atom:name", default="", namespaces=cls._ATOM_NS) or "").strip()
                for a in entry.findall("atom:author", cls._ATOM_NS)
            ]
            authors = [a for a in authors if a]
            author_prefix = f"Authors: {', '.join(authors[:5])}. " if authors else ""
            body = f"{author_prefix}{summary}".strip()
            score = max(0.55, 0.90 - idx * 0.05)

            results.append(
                SearchResult(
                    title=title or url,
                    url=url,
                    snippet=body[:400],
                    content=body,
                    score=score,
                    published_date=pub_date,
                    domain="arxiv.org",
                    credibility_tier="authoritative",
                )
            )
        return results


class ExaSearchService:
    """Semantic web search provider backed by Exa REST API (optional, enabled via EXA_API_KEY)."""

    ENDPOINT = "https://api.exa.ai/search"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: int = 20,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        if not self.api_key:
            raise ValueError("未配置 EXA_API_KEY")

        payload: dict[str, Any] = {
            "query": query,
            "numResults": max_results,
            "type": "auto",
            "contents": {"highlights": {"numSentences": 4}},
        }
        if topic == "news":
            payload["category"] = "news"

        headers = {"x-api-key": self.api_key, "Content-Type": "application/json"}
        started = time.perf_counter()
        try:
            if self._http_client is not None:
                resp = self._http_client.post(
                    self.ENDPOINT, json=payload, headers=headers, timeout=self.timeout_seconds
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(self.ENDPOINT, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            record_tool_call(
                "search.exa",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception:
            record_tool_call(
                "search.exa",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error=True,
            )
            raise

        results: list[SearchResult] = []
        for idx, item in enumerate(data.get("results", [])):
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            title = str(item.get("title") or url).strip()
            highlights = item.get("highlights") or []
            highlight_text = " ".join(str(h).strip() for h in highlights if str(h).strip())
            text = str(item.get("text") or highlight_text or "").strip()
            pub_date = str(item.get("publishedDate") or "").strip()[:10]
            score = float(item.get("score") or max(0.2, 0.88 - idx * 0.05))
            domain = extract_domain(url)
            tier, _ = classify_domain_credibility(domain)
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=(highlight_text or text)[:400],
                    content=text or highlight_text,
                    score=score,
                    published_date=pub_date,
                    domain=domain,
                    credibility_tier=tier,
                )
            )
        return results


class MultiSourceSearchService:
    """Concurrently queries a primary search stack plus optional semantic/vertical providers.

    Each routed provider runs in parallel; secondary provider failures are logged and ignored
    so the primary search flow remains resilient.
    """

    def __init__(
        self,
        primary: SearchService,
        supplemental: list[tuple[str, SearchService, Callable[[str], bool] | None]] | None = None,
        max_workers: int = 3,
    ) -> None:
        self.primary = primary
        self.supplemental = supplemental or []
        self.max_workers = max(1, max_workers)

    def _call_provider(
        self,
        provider: SearchService,
        query: str,
        max_results: int,
        time_range: str | None,
        topic: str,
    ) -> list[SearchResult]:
        try:
            return provider.search(
                query,
                max_results=max_results,
                time_range=time_range,
                topic=topic,
            )
        except TypeError:
            return provider.search(query, max_results=max_results)

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        active: list[tuple[str, SearchService, int]] = [("primary", self.primary, max_results)]
        for name, provider, predicate in self.supplemental:
            if predicate is None or predicate(query):
                sub_limit = max(2, min(3, max_results))
                active.append((name, provider, sub_limit))

        if len(active) == 1:
            return self._call_provider(self.primary, query, max_results, time_range, topic)

        results_by_idx: dict[int, list[SearchResult]] = {}
        primary_error: Exception | None = None

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(active))) as pool:
            future_map = {
                pool.submit(
                    self._call_provider, provider, query, limit, time_range, topic
                ): (idx, name)
                for idx, (name, provider, limit) in enumerate(active)
            }
            for fut in as_completed(future_map):
                idx, name = future_map[fut]
                try:
                    results_by_idx[idx] = fut.result() or []
                except Exception as exc:  # noqa: BLE001
                    if idx == 0:
                        primary_error = exc
                    logger.warning("多源搜索子源 '%s' 失败（已忽略并继续）: %s", name, exc)

        merged: list[SearchResult] = []
        seen_urls: set[str] = set()
        for idx in range(len(active)):
            for hit in results_by_idx.get(idx, []):
                norm = normalize_url(hit.url) or hit.url
                if norm in seen_urls:
                    continue
                seen_urls.add(norm)
                merged.append(hit)

        if not merged and primary_error is not None:
            raise primary_error
        return merged


def create_search_service(settings: AppSettings) -> SearchService:
    """Factory that builds the configured search stack from AppSettings."""
    cfg = settings.search
    if cfg.mode == "stub":
        return StubSearchService()

    providers: list[tuple[str, SearchService]] = []
    if cfg.mode == "tavily":
        api_key = settings.env.tavily_api_key.strip()
        if api_key:
            providers.append(
                (
                    "tavily",
                    TavilySearchService(
                        api_key=api_key,
                        search_depth=cfg.tavily_search_depth,
                        timeout_seconds=cfg.timeout_seconds,
                        max_retries=cfg.max_retries,
                    ),
                )
            )
        else:
            logger.warning("未检测到 TAVILY_API_KEY，自动回退到免 Key DuckDuckGo 搜索。")

    if cfg.mode == "ddg" or cfg.enable_ddg_fallback or not providers:
        providers.append(("duckduckgo", DuckDuckGoSearchService(timeout_seconds=cfg.timeout_seconds)))

    primary: SearchService = (
        providers[0][1] if len(providers) == 1 else FallbackSearchService(providers)
    )

    supplemental: list[tuple[str, SearchService, Callable[[str], bool] | None]] = []
    if cfg.enable_exa_search and settings.env.exa_api_key.strip():
        supplemental.append(
            (
                "exa",
                ExaSearchService(
                    api_key=settings.env.exa_api_key.strip(),
                    timeout_seconds=cfg.timeout_seconds,
                ),
                None,
            )
        )
    if cfg.enable_vertical_routing:
        supplemental.append(
            (
                "arxiv",
                ArxivSearchService(timeout_seconds=min(cfg.timeout_seconds, 12)),
                is_academic_query,
            )
        )

    if supplemental:
        return MultiSourceSearchService(
            primary=primary,
            supplemental=supplemental,
            max_workers=min(cfg.search_max_workers, 1 + len(supplemental)),
        )
    return primary
