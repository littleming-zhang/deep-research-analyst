"""Resilient Web Content Fetcher & Online Mini-RAG passage extractor.

Capabilities:
1. SSRF-hardened concurrent HTML fetching (`httpx` + `trafilatura` main content & date extraction).
2. Automatic fallback to Tavily `/extract` API when primary fetch hits JS-rendering or anti-bot walls.
3. In-memory URL cache + response byte-size ceiling + content-type guardrails.
4. Online Mini-RAG (`extract_relevant_passages`): splits long web pages into paragraph chunks and
   reuses the project's `tokenize_zh_en` + `BM25Okapi` + `DashScopeReranker` pipeline so the LLM
   reads the highest-relevance paragraphs instead of brutally truncated page headers.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from rank_bm25 import BM25Okapi

from deep_research.core.config import AppSettings
from deep_research.core.observability import record_fallback, record_tool_call
from deep_research.services.interfaces import FetchedPage, WebContentFetcher
from deep_research.services.rag import DashScopeReranker, RerankerProvider, tokenize_zh_en
from deep_research.services.search import (
    classify_domain_credibility,
    extract_domain,
    normalize_url,
)

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "text/plain",
    "text/markdown",
    "application/xhtml+xml",
    "application/pdf",
)

_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})
_HTML_SCRIPT_STYLE_RE = re.compile(
    r"<(?:script|style|noscript|svg|header|footer|nav|aside)\b[^>]*>.*?</(?:script|style|noscript|svg|header|footer|nav|aside)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ARTICLE_MAIN_RE = re.compile(
    r"<(?:article|main)\b[^>]*>(.*?)</(?:article|main)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_ANCHOR_HREF_RE = re.compile(
    r"""<a\b[^>]*?\bhref\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""",
    flags=re.IGNORECASE | re.DOTALL,
)
_PDF_DATE_RE = re.compile(r"D:(\d{4})(\d{2})?(\d{2})?")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_NON_CONTENT_LINK_DOMAINS = frozenset(
    {
        "twitter.com",
        "x.com",
        "facebook.com",
        "linkedin.com",
        "instagram.com",
        "youtube.com",
        "youtu.be",
        "t.me",
        "weibo.com",
        "pinterest.com",
    }
)


# ---------------------------------------------------------------------------
# SSRF Guardrail & HTML Text Extraction Helpers
# ---------------------------------------------------------------------------


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def is_safe_public_url(url: str, *, verify_dns: bool = True) -> tuple[bool, str]:
    """Validate that a URL uses HTTP(S) and does not point to private/loopback networks (SSRF guard)."""
    raw = (url or "").strip()
    if not raw:
        return False, "empty_url"
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False, f"disallowed_scheme:{parsed.scheme}"

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "missing_hostname"
    if host in _BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        return False, f"blocked_hostname:{host}"

    # Reject literal private/loopback IP addresses immediately
    try:
        ipaddress.ip_address(host)
        if not _is_public_ip(host):
            return False, f"private_ip:{host}"
        return True, ""
    except ValueError:
        pass

    if not verify_dns:
        return True, ""

    try:
        addr_infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError:
        # Let httpx surface real network/DNS errors cleanly later unless explicitly blocked
        return True, ""

    for info in addr_infos:
        resolved_ip = info[4][0]
        if not _is_public_ip(resolved_ip):
            return False, f"dns_resolved_private_ip:{resolved_ip}"

    return True, ""


def _fallback_html_to_text(html: str) -> str:
    """Lightweight regex fallback if trafilatura is unavailable or yields empty text."""
    cleaned = _HTML_SCRIPT_STYLE_RE.sub("\n", html)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    lines = [line.strip() for line in cleaned.splitlines() if len(line.strip()) > 1]
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def _parse_pdf_date(raw_date: str) -> str:
    """Convert PDF metadata dates like `D:20260315120000Z` into `YYYY-MM-DD`."""
    m = _PDF_DATE_RE.search(raw_date or "")
    if not m:
        return ""
    year = m.group(1)
    month = m.group(2) or "01"
    day = m.group(3) or "01"
    return f"{year}-{month}-{day}"


def extract_text_from_pdf_bytes(
    pdf_bytes: bytes,
    *,
    max_pages: int = 25,
) -> tuple[str, str, str]:
    """Extract `(markdown_text, title, published_date)` from in-memory PDF bytes via PyMuPDF."""
    if not pdf_bytes:
        return "", "", ""
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        meta = doc.metadata or {}
        title = str(meta.get("title") or "").strip()
        pub_date = _parse_pdf_date(
            str(meta.get("creationDate") or meta.get("modDate") or "")
        )

        page_blocks: list[str] = []
        limit = min(len(doc), max(1, max_pages))
        for page_idx in range(limit):
            page = doc.load_page(page_idx)
            raw_page_text = (page.get_text("text") or "").strip()
            if not raw_page_text:
                continue
            lines = [ln.strip() for ln in raw_page_text.splitlines() if ln.strip()]
            cleaned_page = "\n".join(lines)
            if cleaned_page:
                page_blocks.append(f"[Page {page_idx + 1}]\n{cleaned_page}")

        full_text = _MULTI_NEWLINE_RE.sub("\n\n", "\n\n".join(page_blocks)).strip()
        return full_text, title, pub_date
    finally:
        doc.close()


def extract_primary_source_links(
    html: str,
    base_url: str,
    *,
    max_links: int = 5,
) -> tuple[str, ...]:
    """Extract high-value primary-source outbound links (PDF reports, papers, official docs).

    Prefers cross-domain links pointing to `.pdf` documents or `authoritative` domains while
    excluding navigation boilerplate and social sharing links.
    """
    if not html or not base_url or max_links <= 0:
        return ()

    article_matches = _ARTICLE_MAIN_RE.findall(html)
    scope_html = "\n".join(article_matches) if article_matches else _HTML_SCRIPT_STYLE_RE.sub(" ", html)

    base_norm = normalize_url(base_url)
    base_domain = extract_domain(base_url)
    scored: list[tuple[int, int, str]] = []
    seen: set[str] = set()

    for order_idx, match in enumerate(_ANCHOR_HREF_RE.finditer(scope_html)):
        raw_href = unescape(match.group(1) or match.group(2) or match.group(3) or "").strip()
        if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, raw_href)
        safe, _reason = is_safe_public_url(abs_url, verify_dns=False)
        if not safe:
            continue

        norm = normalize_url(abs_url) or abs_url
        if norm == base_norm or norm in seen:
            continue

        domain = extract_domain(abs_url)
        if not domain or domain in _NON_CONTENT_LINK_DOMAINS:
            continue

        path_lower = urlparse(abs_url).path.lower()
        is_pdf = path_lower.endswith(".pdf") or "/pdf/" in path_lower
        tier, _mult = classify_domain_credibility(domain)
        is_cross_domain = domain != base_domain

        priority = 0
        if is_pdf and tier == "authoritative":
            priority = 4
        elif is_pdf:
            priority = 3
        elif tier == "authoritative" and is_cross_domain:
            priority = 2

        if priority <= 0:
            continue

        seen.add(norm)
        scored.append((priority, -order_idx, abs_url))

    scored.sort(reverse=True)
    return tuple(url for _prio, _neg_idx, url in scored[:max_links])


def extract_main_content_from_html(html: str, url: str = "") -> tuple[str, str, str]:
    """Extract `(main_markdown_or_text, title, published_date)` from raw HTML using trafilatura."""
    if not html or not html.strip():
        return "", "", ""

    try:
        import trafilatura

        title = ""
        pub_date = ""
        try:
            meta = trafilatura.extract_metadata(html, default_url=url or None)
            if meta is not None:
                title = str(getattr(meta, "title", "") or "").strip()
                pub_date = str(getattr(meta, "date", "") or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("trafilatura metadata extraction skipped for %s: %s", url, exc)

        md_text = trafilatura.extract(
            html,
            url=url or None,
            output_format="markdown",
            include_tables=True,
            include_formatting=True,
            include_comments=False,
            include_links=False,
            favor_precision=False,
            deduplicate=True,
        )
        if md_text and md_text.strip():
            return _MULTI_NEWLINE_RE.sub("\n\n", md_text.strip()), title, pub_date

        extracted = trafilatura.bare_extraction(
            html,
            url=url or None,
            include_tables=True,
            include_comments=False,
            include_links=False,
            favor_precision=False,
            deduplicate=True,
        )
        if extracted is not None:
            if isinstance(extracted, dict):
                text = str(extracted.get("text") or "").strip()
                title = title or str(extracted.get("title") or "").strip()
                pub_date = pub_date or str(extracted.get("date") or "").strip()
            else:
                text = str(getattr(extracted, "text", "") or "").strip()
                title = title or str(getattr(extracted, "title", "") or "").strip()
                pub_date = pub_date or str(getattr(extracted, "date", "") or "").strip()
            if text:
                return text, title, pub_date
    except Exception as exc:  # noqa: BLE001
        logger.debug("trafilatura extraction fallback for %s: %s", url, exc)

    return _fallback_html_to_text(html), "", ""


# ---------------------------------------------------------------------------
# Online Mini-RAG: Paragraph Chunking + BM25 + Optional Rerank
# ---------------------------------------------------------------------------


def split_web_passages(
    text: str,
    chunk_size: int = 650,
    overlap: int = 100,
) -> list[str]:
    """Split a long web article into clean paragraph-aligned chunks for online passage selection."""
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if not paragraphs:
        paragraphs = [cleaned]

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for para in paragraphs:
        # Handle single huge paragraph by sentence/fixed slicing
        if len(para) > chunk_size:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_len = [], 0
            step = max(120, chunk_size - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                if start + chunk_size >= len(para):
                    break
            continue

        projected = buf_len + len(para) + (2 if buf else 0)
        if projected <= chunk_size:
            buf.append(para)
            buf_len = projected
        else:
            if buf:
                chunks.append("\n\n".join(buf))
            # Keep short trailing context overlap from previous paragraph if possible
            if overlap > 0 and buf and len(buf[-1]) <= overlap * 2:
                buf = [buf[-1], para]
                buf_len = len(buf[0]) + len(para) + 2
            else:
                buf = [para]
                buf_len = len(para)

    if buf:
        chunks.append("\n\n".join(buf))

    # Deduplicate identical chunks while preserving order
    return list(dict.fromkeys(chunks))


def select_relevant_passages(
    query: str,
    page_text: str,
    *,
    max_passages: int = 2,
    chunk_size: int = 650,
    reranker: RerankerProvider | None = None,
) -> list[str]:
    """Online Mini-RAG: pick the highest-relevance passages from a fetched web page.

    1. Short pages (<= max_passages chunks) are returned intact with zero extra API calls.
    2. Long pages are scored by `tokenize_zh_en` + `BM25Okapi` to shortlist top candidates.
    3. If a `RerankerProvider` is attached, rerank the shortlist to select `max_passages`.
    """
    chunks = split_web_passages(page_text, chunk_size=chunk_size)
    if not chunks:
        return []
    if len(chunks) <= max_passages:
        return chunks

    tokenized_corpus = [tokenize_zh_en(ch) for ch in chunks]
    query_tokens = tokenize_zh_en(query)

    if query_tokens and any(tokenized_corpus):
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda idx: (float(scores[idx]), -idx),
            reverse=True,
        )
    else:
        ranked_indices = list(range(len(chunks)))

    shortlist_size = min(len(chunks), max(max_passages * 4, 8))
    shortlist_indices = ranked_indices[:shortlist_size]

    chosen_indices: list[int]
    if reranker is not None and len(shortlist_indices) > max_passages:
        shortlist_docs = [chunks[idx] for idx in shortlist_indices]
        try:
            reranked = reranker.rerank(query=query, documents=shortlist_docs, top_n=max_passages)
            chosen_indices = [
                shortlist_indices[local_idx]
                for local_idx, _score in reranked
                if 0 <= local_idx < len(shortlist_indices)
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("网页正文在线 Rerank 失败，降级使用 BM25 选段: %s", exc)
            chosen_indices = shortlist_indices[:max_passages]
    else:
        chosen_indices = shortlist_indices[:max_passages]

    if not chosen_indices:
        chosen_indices = shortlist_indices[:max_passages]

    # Preserve original document order so adjacent context reads naturally
    chosen_indices = sorted(dict.fromkeys(chosen_indices))[:max_passages]
    return [chunks[idx] for idx in chosen_indices]


# ---------------------------------------------------------------------------
# Fetcher Implementations
# ---------------------------------------------------------------------------


class TrafilaturaWebFetcher:
    """Concurrent HTTP fetcher + trafilatura/PyMuPDF extractor with SSRF protection and URL cache."""

    def __init__(
        self,
        timeout_seconds: int = 12,
        max_fetch_bytes: int = 2_000_000,
        max_workers: int = 4,
        min_valid_chars: int = 200,
        reranker: RerankerProvider | None = None,
        http_client: httpx.Client | None = None,
        verify_dns: bool | None = None,
        enable_pdf_fetch: bool = True,
        pdf_max_pages: int = 25,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_fetch_bytes = max_fetch_bytes
        self.max_workers = max(1, max_workers)
        self.min_valid_chars = min_valid_chars
        self.reranker = reranker
        self._http_client = http_client
        # Skip live DNS checks automatically when a mock httpx.Client is injected in tests
        self._verify_dns = (http_client is None) if verify_dns is None else verify_dns
        self.enable_pdf_fetch = enable_pdf_fetch
        self.pdf_max_pages = max(1, pdf_max_pages)
        self._cache: dict[str, FetchedPage] = {}
        self._cache_lock = threading.Lock()

    def _fetch_single(self, url: str, timeout_seconds: int) -> FetchedPage:
        norm = normalize_url(url) or url
        with self._cache_lock:
            cached = self._cache.get(norm)
        if cached is not None:
            return FetchedPage(
                url=url,
                success=cached.success,
                content=cached.content,
                title=cached.title,
                published_date=cached.published_date,
                extractor="cache" if cached.success else cached.extractor,
                error=cached.error,
                outbound_links=cached.outbound_links,
            )

        safe, reason = is_safe_public_url(url, verify_dns=self._verify_dns)
        if not safe:
            page = FetchedPage(url=url, success=False, extractor="blocked", error=reason)
            with self._cache_lock:
                self._cache[norm] = page
            return page

        started = time.perf_counter()
        try:
            raw_bytes, encoding, content_type = self._download_bounded(url, timeout_seconds)
            is_pdf = (
                "application/pdf" in content_type
                or raw_bytes.startswith(b"%PDF-")
                or urlparse(url).path.lower().endswith(".pdf")
            )
            if is_pdf:
                if not self.enable_pdf_fetch:
                    page = FetchedPage(
                        url=url,
                        success=False,
                        extractor="pdf",
                        error="pdf_fetch_disabled",
                    )
                else:
                    text, title, pub_date = extract_text_from_pdf_bytes(
                        raw_bytes, max_pages=self.pdf_max_pages
                    )
                    ok = len(text) >= self.min_valid_chars
                    page = FetchedPage(
                        url=url,
                        success=ok,
                        content=text,
                        title=title,
                        published_date=pub_date,
                        extractor="pdf",
                        error="" if ok else "pdf_extracted_text_too_short",
                    )
            elif content_type and not any(ct in content_type for ct in _ALLOWED_CONTENT_TYPES):
                page = FetchedPage(
                    url=url,
                    success=False,
                    extractor="trafilatura",
                    error=f"unsupported_content_type:{content_type}",
                )
            elif "text/plain" in content_type or "text/markdown" in content_type:
                cleaned = raw_bytes.decode(encoding, errors="replace").strip()
                page = FetchedPage(
                    url=url,
                    success=len(cleaned) >= self.min_valid_chars,
                    content=cleaned,
                    extractor="plain_text",
                    error="" if len(cleaned) >= self.min_valid_chars else "content_too_short",
                )
            else:
                raw_text = raw_bytes.decode(encoding, errors="replace")
                text, title, pub_date = extract_main_content_from_html(raw_text, url=url)
                outbound = extract_primary_source_links(raw_text, base_url=url, max_links=5)
                ok = len(text) >= self.min_valid_chars
                page = FetchedPage(
                    url=url,
                    success=ok,
                    content=text,
                    title=title,
                    published_date=pub_date,
                    extractor="trafilatura",
                    error="" if ok else "extracted_text_too_short",
                    outbound_links=outbound,
                )
        except Exception as exc:  # noqa: BLE001
            page = FetchedPage(url=url, success=False, extractor="trafilatura", error=str(exc))

        record_tool_call(
            "fetch.trafilatura",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error=not page.success,
        )
        with self._cache_lock:
            self._cache[norm] = page
        return page

    def _download_bounded(self, url: str, timeout_seconds: int) -> tuple[bytes, str, str]:
        """Download response bytes while enforcing a hard byte ceiling."""
        if self._http_client is not None:
            resp = self._http_client.get(
                url,
                headers=_DEFAULT_HEADERS,
                timeout=timeout_seconds,
                follow_redirects=True,
            )
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            raw_bytes = resp.content[: self.max_fetch_bytes]
            encoding = resp.encoding or "utf-8"
            return raw_bytes, encoding, content_type

        with (
            httpx.Client(
                timeout=timeout_seconds,
                follow_redirects=True,
                headers=_DEFAULT_HEADERS,
            ) as client,
            client.stream("GET", url) as resp,
        ):
            resp.raise_for_status()
            # Re-validate final redirect destination against SSRF
            final_url = str(resp.url)
            if final_url != url:
                safe, reason = is_safe_public_url(final_url, verify_dns=self._verify_dns)
                if not safe:
                    raise ValueError(f"redirect_blocked:{reason}")

            content_type = resp.headers.get("content-type", "").lower()
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                remaining = self.max_fetch_bytes - total
                if remaining <= 0:
                    break
                chunks.append(chunk[:remaining])
                total += min(len(chunk), remaining)
                if total >= self.max_fetch_bytes:
                    break
            encoding = resp.encoding or "utf-8"
            return b"".join(chunks), encoding, content_type

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        if not urls:
            return {}
        unique_urls = list(dict.fromkeys(u.strip() for u in urls if u and u.strip()))
        timeout = timeout_seconds or self.timeout_seconds
        results: dict[str, FetchedPage] = {}

        if len(unique_urls) == 1:
            u = unique_urls[0]
            results[u] = self._fetch_single(u, timeout)
            return results

        workers = min(self.max_workers, len(unique_urls))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(self._fetch_single, u, timeout): u for u in unique_urls
            }
            for fut in as_completed(future_map):
                u = future_map[fut]
                try:
                    results[u] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    results[u] = FetchedPage(url=u, success=False, extractor="trafilatura", error=str(exc))
        return results

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        return select_relevant_passages(
            query=query,
            page_text=page_text,
            max_passages=max_passages,
            chunk_size=chunk_size,
            reranker=self.reranker,
        )


class TavilyExtractFetcher:
    """Fallback batch content extractor using Tavily `/extract` REST API (handles JS-rendered pages)."""

    ENDPOINT = "https://api.tavily.com/extract"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: int = 20,
        reranker: RerankerProvider | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self.reranker = reranker
        self._http_client = http_client

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        if not urls or not self.api_key:
            return {
                u: FetchedPage(url=u, success=False, extractor="tavily_extract", error="missing_api_key")
                for u in urls
            }

        unique_urls = list(dict.fromkeys(u.strip() for u in urls if u and u.strip()))
        safe_urls: list[str] = []
        results: dict[str, FetchedPage] = {}
        for u in unique_urls:
            safe, reason = is_safe_public_url(u, verify_dns=False)
            if not safe:
                results[u] = FetchedPage(url=u, success=False, extractor="blocked", error=reason)
            else:
                safe_urls.append(u)

        if not safe_urls:
            return results

        timeout = timeout_seconds or self.timeout_seconds
        payload: dict[str, Any] = {"api_key": self.api_key, "urls": safe_urls}

        started = time.perf_counter()
        try:
            if self._http_client is not None:
                resp = self._http_client.post(self.ENDPOINT, json=payload, timeout=timeout)
            else:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(self.ENDPOINT, json=payload)
            resp.raise_for_status()
            data = resp.json()
            record_tool_call(
                "fetch.tavily_extract",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                units=len(safe_urls),
            )
        except Exception as exc:  # noqa: BLE001
            record_tool_call(
                "fetch.tavily_extract",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                units=len(safe_urls),
                error=True,
            )
            for u in safe_urls:
                results[u] = FetchedPage(
                    url=u, success=False, extractor="tavily_extract", error=str(exc)
                )
            return results

        returned_by_norm: dict[str, dict[str, Any]] = {}
        for item in data.get("results", []):
            item_url = str(item.get("url") or "").strip()
            if item_url:
                returned_by_norm[normalize_url(item_url) or item_url] = item

        for u in safe_urls:
            norm = normalize_url(u) or u
            hit = returned_by_norm.get(norm)
            raw_content = str((hit or {}).get("raw_content") or "").strip()
            if raw_content:
                results[u] = FetchedPage(
                    url=u,
                    success=True,
                    content=raw_content,
                    extractor="tavily_extract",
                )
            else:
                results[u] = FetchedPage(
                    url=u,
                    success=False,
                    extractor="tavily_extract",
                    error="empty_extract_result",
                )
        return results

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        return select_relevant_passages(
            query=query,
            page_text=page_text,
            max_passages=max_passages,
            chunk_size=chunk_size,
            reranker=self.reranker,
        )


class JinaReaderFetcher:
    """Optional Markdown fallback fetcher using Jina Reader (`https://r.jina.ai/<url>`)."""

    BASE_URL = "https://r.jina.ai/"

    def __init__(
        self,
        api_key: str = "",
        timeout_seconds: int = 20,
        max_workers: int = 3,
        min_valid_chars: int = 120,
        reranker: RerankerProvider | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self.max_workers = max(1, max_workers)
        self.min_valid_chars = min_valid_chars
        self.reranker = reranker
        self._http_client = http_client

    def _fetch_one(self, url: str, timeout_seconds: int) -> FetchedPage:
        safe, reason = is_safe_public_url(url, verify_dns=False)
        if not safe:
            return FetchedPage(url=url, success=False, extractor="blocked", error=reason)

        headers: dict[str, str] = {"Accept": "text/plain"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        target = f"{self.BASE_URL}{url}"
        started = time.perf_counter()
        try:
            if self._http_client is not None:
                resp = self._http_client.get(target, headers=headers, timeout=timeout_seconds)
            else:
                with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                    resp = client.get(target, headers=headers)
            resp.raise_for_status()
            raw = resp.text.strip()
            record_tool_call(
                "fetch.jina",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001
            record_tool_call(
                "fetch.jina",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error=True,
            )
            return FetchedPage(url=url, success=False, extractor="jina_reader", error=str(exc))

        title = ""
        body = raw
        if raw.startswith("Title:"):
            lines = raw.splitlines()
            title = lines[0].removeprefix("Title:").strip()
            marker = "Markdown Content:"
            if marker in raw:
                body = raw.split(marker, 1)[1].strip()
        ok = len(body) >= self.min_valid_chars
        return FetchedPage(
            url=url,
            success=ok,
            content=body,
            title=title,
            extractor="jina_reader",
            error="" if ok else "jina_content_too_short",
        )

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        if not urls:
            return {}
        unique_urls = list(dict.fromkeys(u.strip() for u in urls if u and u.strip()))
        timeout = timeout_seconds or self.timeout_seconds
        if len(unique_urls) == 1:
            u = unique_urls[0]
            return {u: self._fetch_one(u, timeout)}

        results: dict[str, FetchedPage] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(unique_urls))) as pool:
            fmap = {pool.submit(self._fetch_one, u, timeout): u for u in unique_urls}
            for fut in as_completed(fmap):
                u = fmap[fut]
                try:
                    results[u] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    results[u] = FetchedPage(
                        url=u, success=False, extractor="jina_reader", error=str(exc)
                    )
        return results

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        return select_relevant_passages(
            query=query,
            page_text=page_text,
            max_passages=max_passages,
            chunk_size=chunk_size,
            reranker=self.reranker,
        )


class FallbackWebFetcher:
    """Multi-tier web content fetcher: local trafilatura/PDF first, then ordered fallbacks."""

    def __init__(
        self,
        primary: WebContentFetcher,
        fallback: WebContentFetcher | None = None,
        reranker: RerankerProvider | None = None,
        fallbacks: list[WebContentFetcher] | None = None,
    ) -> None:
        self.primary = primary
        self.fallbacks: list[WebContentFetcher] = []
        if fallback is not None:
            self.fallbacks.append(fallback)
        if fallbacks:
            self.fallbacks.extend(fallbacks)
        self.fallback = self.fallbacks[0] if self.fallbacks else None
        self.reranker = reranker

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        merged = dict(self.primary.fetch_many(urls, timeout_seconds=timeout_seconds))
        if not self.fallbacks:
            return merged

        for fb in self.fallbacks:
            # Never retry SSRF-blocked URLs through fallback!
            retry_urls = [
                u
                for u, page in merged.items()
                if (not page.success) and page.extractor != "blocked"
            ]
            if not retry_urls:
                break
            logger.debug("主路抓取 %d 个网页失败，降级尝试 %s", len(retry_urls), type(fb).__name__)
            record_fallback(
                "web_fetch",
                from_provider=type(self.primary).__name__,
                to_provider=type(fb).__name__,
                reason=f"{len(retry_urls)} 个网页主路抓取失败",
            )
            fallback_results = fb.fetch_many(retry_urls, timeout_seconds=timeout_seconds)
            for u, fb_page in fallback_results.items():
                if fb_page.success:
                    merged[u] = fb_page
        return merged

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        if self.reranker is not None:
            return select_relevant_passages(
                query=query,
                page_text=page_text,
                max_passages=max_passages,
                chunk_size=chunk_size,
                reranker=self.reranker,
            )
        return self.primary.extract_relevant_passages(
            query=query,
            page_text=page_text,
            max_passages=max_passages,
            chunk_size=chunk_size,
        )


def create_web_fetcher(
    settings: AppSettings,
    reranker: RerankerProvider | None = None,
) -> WebContentFetcher:
    """Factory wiring TrafilaturaWebFetcher + optional Tavily/Jina fallbacks + DashScopeReranker."""
    cfg = settings.search
    if cfg.mode == "stub":
        from deep_research.services.stubs import StubWebFetcherService

        return StubWebFetcherService()

    active_reranker: RerankerProvider | None = None
    if cfg.enable_web_rerank:
        if reranker is not None:
            active_reranker = reranker
        elif settings.env.dashscope_api_key.strip():
            active_reranker = DashScopeReranker(
                api_key=settings.env.dashscope_api_key.strip(),
                model=settings.env.dashscope_rerank_model,
                timeout_seconds=settings.rag.timeout_seconds,
            )

    primary = TrafilaturaWebFetcher(
        timeout_seconds=cfg.fetch_timeout_seconds,
        max_fetch_bytes=cfg.max_fetch_bytes,
        reranker=active_reranker,
        enable_pdf_fetch=cfg.enable_pdf_fetch,
        pdf_max_pages=cfg.pdf_max_pages,
    )

    fallbacks: list[WebContentFetcher] = []
    tavily_key = settings.env.tavily_api_key.strip()
    if tavily_key and cfg.mode == "tavily":
        fallbacks.append(
            TavilyExtractFetcher(
                api_key=tavily_key,
                timeout_seconds=cfg.timeout_seconds,
                reranker=active_reranker,
            )
        )
    if cfg.enable_jina_reader_fallback:
        fallbacks.append(
            JinaReaderFetcher(
                api_key=settings.env.jina_api_key.strip(),
                timeout_seconds=cfg.timeout_seconds,
                reranker=active_reranker,
            )
        )

    if fallbacks:
        return FallbackWebFetcher(primary=primary, fallbacks=fallbacks, reranker=active_reranker)

    return primary
