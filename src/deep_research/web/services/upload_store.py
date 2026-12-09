"""Content-addressed upload storage and deterministic file metadata."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from uuid import uuid4

from deep_research.core.schemas import FileMeta
from deep_research.services.file_loader import inspect_uploaded_files

SUFFIX_TYPES = {
    ".pdf": "pdf",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".csv": "csv",
    ".xlsx": "excel",
    ".xls": "excel",
    ".db": "sqlite",
    ".sqlite": "sqlite",
    ".sqlite3": "sqlite",
}
MAX_FILE_BYTES = 50 * 1024 * 1024


class UploadStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    async def save_library_file(
        self, filename: str, read: Callable[[int], Awaitable[bytes]]
    ) -> dict:
        original = Path(filename).name
        suffix = Path(original).suffix.lower()
        if suffix not in SUFFIX_TYPES:
            raise ValueError("仅支持 PDF、Markdown、TXT、CSV、XLSX、XLS 和 SQLite (.db) 文件")
        safe_name = re.sub(r"[^\w.\- ]", "_", original, flags=re.UNICODE).strip(". ")
        if not safe_name:
            raise ValueError("文件名无效")

        folder = self.root / "library"
        folder.mkdir(parents=True, exist_ok=True)
        tmp_path = folder / f".tmp_{uuid4().hex}{suffix}"
        hasher = hashlib.sha256()
        size = 0
        head = b""
        try:
            with tmp_path.open("wb") as target:
                while chunk := await read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise ValueError("单个文件不能超过 50 MB")
                    if not head:
                        head = chunk[:16]
                    hasher.update(chunk)
                    target.write(chunk)
            if size == 0:
                raise ValueError("不能上传空文件")
            if suffix == ".pdf" and not head.startswith(b"%PDF-"):
                raise ValueError("文件内容不是有效的 PDF")
            if suffix == ".xlsx" and not head.startswith(b"PK"):
                raise ValueError("文件内容不是有效的 XLSX")
            if suffix == ".xls" and not head.startswith(bytes.fromhex("D0CF11E0")):
                raise ValueError("文件内容不是有效的 XLS")
            if suffix in {".db", ".sqlite", ".sqlite3"} and not head.startswith(b"SQLite format 3\x00"):
                raise ValueError("文件内容不是有效的 SQLite 数据库")

            content_hash = hasher.hexdigest()[:16]
            if suffix in {".db", ".sqlite", ".sqlite3"}:
                prefix = "db"
            elif suffix in {".csv", ".xlsx", ".xls"}:
                prefix = "csv"
            else:
                prefix = "doc"
            file_id = f"{prefix}_{content_hash[:12]}"
            final_path = folder / f"{file_id}{suffix}"
            if final_path.exists() and final_path.stat().st_size == size:
                tmp_path.unlink(missing_ok=True)
            else:
                tmp_path.replace(final_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        return {
            "file_id": file_id,
            "content_hash": content_hash,
            "filename": safe_name,
            "file_type": SUFFIX_TYPES[suffix],
            "path": str(final_path.resolve()),
            "size": size,
        }

    async def save(
        self, run_id: str, filename: str, read: Callable[[int], Awaitable[bytes]]
    ) -> dict:
        item = await self.save_library_file(filename, read)
        return {**item, "run_id": run_id}

    @staticmethod
    def to_file_meta(item: dict) -> FileMeta:
        preview = inspect_uploaded_files([item["path"]])[0]
        return preview.model_copy(
            update={"file_id": item["file_id"], "filename": item["filename"]}
        )
