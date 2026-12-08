"""Compare legacy PyMuPDF `get_text('text')` vs new Hybrid `DocumentParser` on any local PDF.

Usage:
    uv run python scripts/compare_pdf_parse.py path/to/paper.pdf
    uv run python scripts/compare_pdf_parse.py path/to/paper.pdf --vision
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf as fitz

from deep_research.core.config import load_settings
from deep_research.core.schemas import FileMeta
from deep_research.services.doc_parser import DashScopeVisionParser, DocumentParser


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare legacy vs hybrid PDF parsing output.")
    ap.add_argument("pdf_path", type=Path, help="Path to a local PDF file (e.g. two-column paper)")
    ap.add_argument(
        "--vision",
        action="store_true",
        help="Enable DashScope Qwen-VL vision fallback for scanned pages / figures",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/parse_compare"),
        help="Directory to write old/new markdown comparison files",
    )
    args = ap.parse_args()

    pdf_path: Path = args.pdf_path.resolve()
    if not pdf_path.is_file():
        raise SystemExit(f"File not found: {pdf_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem

    # 1. Legacy plain get_text("text")
    legacy_parts: list[str] = []
    with fitz.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            legacy_parts.append(f"<!-- Legacy Page {idx} -->\n\n{txt}")
    legacy_out = args.out_dir / f"{stem}_legacy.md"
    legacy_out.write_text("\n\n---\n\n".join(legacy_parts), encoding="utf-8")

    # 2. New Hybrid DocumentParser
    vision_provider = None
    if args.vision:
        settings = load_settings()
        api_key = settings.env.dashscope_api_key.strip()
        if api_key and api_key != "your_dashscope_api_key_here":
            vision_provider = DashScopeVisionParser(
                api_key=api_key,
                base_url=settings.env.dashscope_embedding_base_url,
                model=settings.env.dashscope_vision_model,
            )
        else:
            print("[WARN] --vision requested but DASHSCOPE_API_KEY is not configured; falling back to fast path.")

    parser = DocumentParser(
        vision_provider=vision_provider,
        enable_vision=args.vision and vision_provider is not None,
        cache_dir=None,
    )
    meta = FileMeta(
        file_id=stem,
        filename=pdf_path.name,
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parsed = parser.parse_file(meta)

    new_parts: list[str] = []
    for p in parsed.pages:
        status = "SKIPPED" if p.skip_indexing else "INDEXED"
        vision_tag = " | VISION" if p.used_vision else ""
        sections = sorted({ " > ".join(el.section_path) for el in p.elements if el.section_path })
        sec_str = f" | sections={sections}" if sections else ""
        header = f"<!-- Page {p.page_num} | role={p.page_role} | {status}{vision_tag}{sec_str} -->"
        new_parts.append(f"{header}\n\n{p.markdown}")

    new_out = args.out_dir / f"{stem}_hybrid.md"
    new_out.write_text("\n\n---\n\n".join(new_parts), encoding="utf-8")

    print(f"PDF: {pdf_path.name}")
    print(f"Total pages parsed : {len(parsed.pages)}")
    print(f"Indexable pages    : {len(parsed.indexable_pages())}")
    print(f"Skipped noise pages: {parsed.skipped_pages}")
    print(f"Detected TOC items : {len(parsed.toc_outline)}")
    for lvl, title, pno in parsed.toc_outline[:15]:
        print(f"  {'  ' * (lvl - 1)}- [p.{pno}] {title}")
    print(f"\nLegacy output -> {legacy_out}")
    print(f"Hybrid output -> {new_out}")


if __name__ == "__main__":
    main()
