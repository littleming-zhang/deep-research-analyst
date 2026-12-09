"""Import downloaded real A-share annual report PDFs and financial CSV into the Web file library.

Idempotent: deduplicates by SHA-256 content hash via `UploadStore` + `RunRepository`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from deep_research.web.services.run_repository import RunRepository
from deep_research.web.services.upload_store import UploadStore


async def import_directory(src_dir: Path, project_root: Path) -> None:
    uploads = UploadStore(project_root / "data" / "uploads")
    repo = RunRepository(project_root / "data" / "web_runs.db")

    files = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".csv"}
    )
    if not files:
        print(f"目录 {src_dir} 中未找到 PDF 或 CSV 文件")
        return

    added = 0
    reused = 0
    for path in files:
        raw = path.read_bytes()
        offset = 0

        async def _reader(size: int, _data: bytes = raw) -> bytes:
            nonlocal offset
            if offset >= len(_data):
                return b""
            chunk = _data[offset : offset + size]
            offset += len(chunk)
            return chunk

        saved = await uploads.save_library_file(path.name, _reader)
        stored, created = repo.upsert_file(saved)
        if created:
            added += 1
            tag = "新增"
        else:
            reused += 1
            tag = "已存在"
        print(f"  [{tag}] {stored['file_id']} -> {stored['filename']} ({stored['size'] / 1024:.1f} KB)")

    print(f"\n完成：新增 {added} 份，复用 {reused} 份，共 {len(files)} 份真实上市公司资料已进入 Web 资料库。")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "data" / "real_annual_reports"
    asyncio.run(import_directory(src_dir, project_root))


if __name__ == "__main__":
    main()
