"""Non-LLM file inspection utilities for extracting lightweight FileMeta previews."""

from __future__ import annotations

import csv
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from deep_research.core.schemas import FileMeta, FileType

_CELL_COL_RE = re.compile(r"^([A-Za-z]+)")
_XML_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XML_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XML_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _preview_xlsx(path: Path, max_rows: int = 3, max_sheets: int = 3) -> str:
    """Zero-dependency .xlsx schema preview via stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{_XML_MAIN_NS}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{_XML_MAIN_NS}}}t")]
                shared_strings.append("".join(parts))

        rel_targets: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f"{{{_XML_PKG_REL_NS}}}Relationship"):
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").lstrip("/")
                if rid and target:
                    if not target.startswith("xl/"):
                        target = f"xl/{target}"
                    rel_targets[rid] = target

        sheet_specs: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for idx, sheet in enumerate(wb_root.findall(f".//{{{_XML_MAIN_NS}}}sheet"), start=1):
                title = sheet.attrib.get("name", f"Sheet{idx}")
                rid = sheet.attrib.get(f"{{{_XML_REL_NS}}}id", "")
                target = rel_targets.get(rid) or f"xl/worksheets/sheet{idx}.xml"
                if target in names:
                    sheet_specs.append((title, target))
        if not sheet_specs and "xl/worksheets/sheet1.xml" in names:
            sheet_specs.append(("Sheet1", "xl/worksheets/sheet1.xml"))

        if not sheet_specs:
            return "Empty XLSX workbook"

        all_sheet_names = [title for title, _ in sheet_specs]
        sections: list[str] = [f"Excel Sheets: [{', '.join(all_sheet_names)}]"]
        for title, target in sheet_specs[:max_sheets]:
            ws_root = ET.fromstring(zf.read(target))
            parsed_rows: list[list[str]] = []
            for row_el in ws_root.findall(f".//{{{_XML_MAIN_NS}}}sheetData/{{{_XML_MAIN_NS}}}row"):
                row_vals: dict[int, str] = {}
                next_col = 0
                for cell in row_el.findall(f"{{{_XML_MAIN_NS}}}c"):
                    ref = cell.attrib.get("r", "")
                    m = _CELL_COL_RE.match(ref)
                    col_idx = _col_letters_to_index(m.group(1)) if m else next_col
                    next_col = col_idx + 1
                    cell_type = cell.attrib.get("t", "")
                    val = ""
                    if cell_type == "s":
                        v_el = cell.find(f"{{{_XML_MAIN_NS}}}v")
                        if v_el is not None and v_el.text and v_el.text.isdigit():
                            si_idx = int(v_el.text)
                            if 0 <= si_idx < len(shared_strings):
                                val = shared_strings[si_idx]
                    elif cell_type == "inlineStr":
                        val = "".join(
                            t.text or "" for t in cell.iter(f"{{{_XML_MAIN_NS}}}t")
                        )
                    else:
                        v_el = cell.find(f"{{{_XML_MAIN_NS}}}v")
                        if v_el is not None and v_el.text is not None:
                            val = v_el.text
                    row_vals[col_idx] = val.strip()
                if not row_vals:
                    continue
                max_col = max(row_vals)
                row_list = [row_vals.get(i, "") for i in range(max_col + 1)]
                if any(row_list):
                    parsed_rows.append(row_list)
                if len(parsed_rows) > max_rows:
                    break
            if not parsed_rows:
                sections.append(f"Sheet '{title}': (empty)")
                continue
            header = ", ".join(parsed_rows[0])
            samples = "\n".join(
                f"  row {i}: {r}" for i, r in enumerate(parsed_rows[1 : max_rows + 1], start=1)
            )
            block = f"Sheet '{title}' Columns: [{header}]"
            if samples:
                block += f"\nSample rows:\n{samples}"
            sections.append(block)
        return "\n".join(sections)


def _preview_excel(path: Path, max_rows: int = 3) -> str:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        try:
            return _preview_xlsx(path, max_rows=max_rows)
        except Exception:  # noqa: BLE001
            size_kb = path.stat().st_size / 1024
            return f"EXCEL (.xlsx) file ({size_kb:.1f} KB)"
    elif suffix == ".xls":
        try:
            import xlrd  # type: ignore[import-not-found]

            book = xlrd.open_workbook(str(path))
            sheet_names = book.sheet_names()
            sections = [f"Excel Sheets: [{', '.join(sheet_names)}]"]
            for name in sheet_names[:3]:
                sheet = book.sheet_by_name(name)
                if sheet.nrows == 0:
                    sections.append(f"Sheet '{name}': (empty)")
                    continue
                header = ", ".join(str(v) for v in sheet.row_values(0))
                sample_lines = [
                    f"  row {i}: {[str(v) for v in sheet.row_values(i)]}"
                    for i in range(1, min(sheet.nrows, max_rows + 1))
                ]
                block = f"Sheet '{name}' Columns: [{header}]"
                if sample_lines:
                    block += "\nSample rows:\n" + "\n".join(sample_lines)
                sections.append(block)
            return "\n".join(sections)
        except Exception:  # noqa: BLE001
            size_kb = path.stat().st_size / 1024
            return (
                f"Legacy Excel (.xls) file ({size_kb:.1f} KB) | "
                "提示：请在沙箱内使用 pandas.read_excel(..., sheet_name=None, engine='xlrd') 检查工作表与列名"
            )
    size_kb = path.stat().st_size / 1024
    return f"EXCEL file ({size_kb:.1f} KB)"


def _detect_file_type(path: Path) -> FileType:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".csv":
        return "csv"
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        return "sqlite"
    return "text"


def _preview_sqlite(path: Path) -> str:
    try:
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA query_only = ON;")
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            views = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name"
                ).fetchall()
            ]
            counts = []
            for t in tables[:12]:
                (cnt,) = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()
                counts.append(f"{t}({cnt}行)")
        finally:
            conn.close()
        view_str = f" | Views: [{', '.join(views)}]" if views else ""
        return f"Read-Only SQLite DB | Tables: [{', '.join(counts)}]{view_str}"
    except Exception:  # noqa: BLE001
        size_kb = path.stat().st_size / 1024
        return f"SQLite DB ({size_kb:.1f} KB)"


def _preview_csv(path: Path, max_rows: int = 3) -> str:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        rows = []
        for idx, row in enumerate(reader):
            rows.append(row)
            if idx >= max_rows:
                break
    if not rows:
        return "Empty CSV file"
    header = ", ".join(rows[0])
    samples = "\n".join(f"  row {i}: {r}" for i, r in enumerate(rows[1:], start=1))
    return f"Columns: [{header}]\nSample rows:\n{samples}" if samples else f"Columns: [{header}]"


def _preview_text(path: Path, max_chars: int = 400) -> str:
    content = path.read_text(encoding="utf-8", errors="replace")
    snippet = content[:max_chars].strip().replace("\n", " ")
    return f"Length: {len(content)} chars | Preview: {snippet}"


def _preview_pdf(path: Path, max_chars: int = 350) -> str:
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            page_count = len(doc)
            first_text = doc[0].get_text("text").strip().replace("\n", " ") if page_count > 0 else ""
            snippet = first_text[:max_chars]
        return f"PDF ({page_count} pages) | Page 1 preview: {snippet}"
    except Exception:  # noqa: BLE001
        size_kb = path.stat().st_size / 1024
        return f"PDF file ({size_kb:.1f} KB)"


def inspect_uploaded_files(file_paths: list[str]) -> list[FileMeta]:
    """Convert raw file paths into structured FileMeta cards without invoking any LLM."""
    metas: list[FileMeta] = []
    doc_idx = 0
    csv_idx = 0

    for raw_path in file_paths:
        path = Path(raw_path)
        file_type = _detect_file_type(path)

        if file_type in {"csv", "excel", "sqlite"}:
            csv_idx += 1
            file_id = f"db_{csv_idx}" if file_type == "sqlite" else f"csv_{csv_idx}"
        else:
            doc_idx += 1
            file_id = f"doc_{doc_idx}"

        if not path.exists():
            preview = "[Warning: file not found on disk]"
        elif file_type == "csv":
            preview = _preview_csv(path)
        elif file_type == "excel":
            preview = _preview_excel(path)
        elif file_type == "sqlite":
            preview = _preview_sqlite(path)
        elif file_type == "pdf":
            preview = _preview_pdf(path)
        elif file_type in {"markdown", "text"}:
            preview = _preview_text(path)
        else:
            size_kb = path.stat().st_size / 1024
            preview = f"{file_type.upper()} file ({size_kb:.1f} KB)"

        metas.append(
            FileMeta(
                file_id=file_id,
                filename=path.name,
                file_type=file_type,
                file_path=str(path),
                schema_preview=preview,
            )
        )

    return metas
