"""Deterministic checks for quotes and numbers in RAG claim drafts."""

from __future__ import annotations

import re
import unicodedata

_NUMBER_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![0-9A-Za-z])"
)


def find_source_quote(source: str, proposed_quote: str) -> tuple[str, int, int] | None:
    """Return a span from the real source, allowing only whitespace differences.

    The returned text is always sliced from ``source``. Digits, units, punctuation,
    and negation words must match exactly; fuzzy similarity is deliberately avoided.
    """
    quote = proposed_quote.strip()
    if not source or not quote:
        return None

    parts = re.split(r"\s+", quote)
    pattern = r"\s+".join(re.escape(part) for part in parts)
    if quote[0].isdigit():
        pattern = r"(?<!\d)" + pattern
    if quote[-1].isdigit():
        pattern += r"(?!\d)"
    match = re.search(pattern, source)
    if match is None:
        return None
    return source[match.start() : match.end()], match.start(), match.end()


def numeric_tokens(text: str) -> set[str]:
    """Extract Arabic numeric values for a conservative magnitude check."""
    normalized = unicodedata.normalize("NFKC", text)
    return {
        match.group().replace(",", "").rstrip("%")
        for match in _NUMBER_RE.finditer(normalized)
    }


def claim_numbers_supported(claim: str, source_quote: str, calculation_result: str = "") -> bool:
    """Reject numbers introduced by a claim that appear in neither evidence nor calculation."""
    available = numeric_tokens(source_quote) | numeric_tokens(calculation_result)
    return numeric_tokens(claim) <= available
