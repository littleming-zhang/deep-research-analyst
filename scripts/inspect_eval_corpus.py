"""Profile the downloaded evaluation corpus with DocumentParser + StructureAwareChunker.

Runs 100% locally in parallel across CPU cores (no network, no LLM/Embedding API calls),
populates `data/eval/parsed_cache` for instant reuse in later QA generation & ablation runs,
and enriches `data/eval/corpus/manifest.json` with structural stats.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from deep_research.core.schemas import FileMeta
from deep_research.services.chunker import StructureAwareChunker
from deep_research.services.doc_parser import DocumentParser

CACHE_DIR = "data/eval/parsed_cache"


def _profile_one(rec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Worker function executed in a separate process for one document."""
    doc_t0 = time.perf_counter()
    parser = DocumentParser(
        enable_advanced_pdf=True,
        enable_vision=False,
        cache_dir=CACHE_DIR,
    )
    chunker = StructureAwareChunker(
        parent_chunk_size=1100,
        child_chunk_size=320,
        child_chunk_overlap=60,
        max_table_chunk_size=1200,
        enable_parent_child=True,
        enable_contextual_prefix=True,
    )
    meta = FileMeta(
        file_id=rec["doc_id"],
        filename=rec["filename"],
        file_type=rec["file_type"],
        file_path=rec["relative_path"],
    )
    parsed = parser.parse_file(meta)
    chunks = chunker.chunk_document(parsed)

    parent_ids = {c.parent_id for c in chunks}
    sections = {c.section_path for c in chunks if c.section_path}
    table_parents = len({c.parent_id for c in chunks if c.chunk_kind == "table"})
    figure_parents = len({c.parent_id for c in chunks if c.chunk_kind == "figure"})
    footnote_parents = len({c.parent_id for c in chunks if c.chunk_kind == "footnote"})

    elapsed = time.perf_counter() - doc_t0
    stats = {
        "indexable_pages": len(parsed.indexable_pages()),
        "skipped_pages_count": len(parsed.skipped_pages),
        "section_count": len(sections),
        "parent_chunks": len(parent_ids),
        "child_chunks": len(chunks),
        "table_chunks": table_parents,
        "figure_chunks": figure_parents,
        "footnote_chunks": footnote_parents,
        "parse_seconds": round(elapsed, 2),
    }
    return rec["doc_id"], stats


def _clean_corrupt_cache(cache_dir: Path) -> None:
    if not cache_dir.is_dir():
        return
    for p in cache_dir.glob("*.json"):
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            p.unlink(missing_ok=True)


def main() -> None:
    manifest_path = Path("data/eval/corpus/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = manifest["documents"]

    _clean_corrupt_cache(Path(CACHE_DIR))

    workers = min(6, max(2, (os.cpu_count() or 4) - 1))
    print(f"Profiling {len(docs)} documents using {workers} parallel workers...", flush=True)
    t0 = time.perf_counter()

    by_id = {rec["doc_id"]: rec for rec in docs}
    done_count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_profile_one, rec): rec["doc_id"] for rec in docs}
        for fut in as_completed(future_map):
            doc_id, stats = fut.result()
            rec = by_id[doc_id]
            rec["parsed_stats"] = stats
            done_count += 1
            print(
                f"[{done_count:>2}/{len(docs)}] {doc_id:<9} | {rec['domain']:<19} | {rec['language']} | "
                f"idx_p={stats['indexable_pages']:>3} skip={stats['skipped_pages_count']:>2} | "
                f"sec={stats['section_count']:>3} | par={stats['parent_chunks']:>4} child={stats['child_chunks']:>4} | "
                f"tbl={stats['table_chunks']:>3} fig={stats['figure_chunks']:>2} | {stats['parse_seconds']:5.2f}s",
                flush=True,
            )

    total_parents = sum(r["parsed_stats"]["parent_chunks"] for r in docs)
    total_children = sum(r["parsed_stats"]["child_chunks"] for r in docs)
    total_tables = sum(r["parsed_stats"]["table_chunks"] for r in docs)
    total_sections = sum(r["parsed_stats"]["section_count"] for r in docs)
    total_skipped = sum(r["parsed_stats"]["skipped_pages_count"] for r in docs)

    # Check how many FinanceBench official QAs match our downloaded 10-Ks
    fb_path = Path("data/eval/external/financebench_open_source.jsonl")
    fb_matched: dict[str, int] = {}
    if fb_path.is_file():
        stems = {
            rec["filename"][len(rec["doc_id"]) + 1 : -4].upper(): rec["doc_id"]
            for rec in docs
            if rec["doc_id"].startswith("fin_0") and rec["filename"].endswith(".pdf")
        }
        for line in fb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            dname = str(row.get("doc_name", "")).upper()
            if dname in stems:
                fb_matched[dname] = fb_matched.get(dname, 0) + 1

    manifest["parsed_summary"] = {
        "total_parent_chunks": total_parents,
        "total_child_chunks": total_children,
        "total_table_chunks": total_tables,
        "total_sections": total_sections,
        "total_skipped_noise_pages": total_skipped,
        "total_parse_seconds": round(time.perf_counter() - t0, 2),
        "financebench_matched_official_qas": fb_matched,
        "financebench_matched_total": sum(fb_matched.values()),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 88, flush=True)
    print(f"Parsed {len(docs)} documents in {manifest['parsed_summary']['total_parse_seconds']:.1f}s (parallel)", flush=True)
    print(f"Parent chunks : {total_parents:,} | Child chunks : {total_children:,}", flush=True)
    print(f"Sections      : {total_sections:,} | Table chunks : {total_tables:,} | Skipped noise pages: {total_skipped:,}", flush=True)
    print(f"FinanceBench official human QAs matching our 10-Ks: {sum(fb_matched.values())} ({fb_matched})", flush=True)


if __name__ == "__main__":
    main()
