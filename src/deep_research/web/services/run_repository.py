"""SQLite metadata for runs, global library files, and run-file associations."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

ACTIVE_RUN_STATUSES = ("queued", "running", "waiting_clarification", "waiting_plan")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _legacy_content_hash(path_str: str, fallback_file_id: str) -> str:
    path = Path(path_str)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return f"legacy_{fallback_file_id}"


class RunRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, query TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT,
                    metrics_json TEXT, options_json TEXT, report_override TEXT
                );
                CREATE TABLE IF NOT EXISTS files (
                    file_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_files (
                    run_id TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    attached_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, file_id),
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
                    FOREIGN KEY (file_id) REFERENCES files(file_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS report_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    markdown TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(runs)").fetchall()}
            if "metrics_json" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN metrics_json TEXT")
            if "options_json" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN options_json TEXT")
            if "report_override" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN report_override TEXT")
            self._migrate_legacy_uploads(db)

    def _migrate_legacy_uploads(self, db: sqlite3.Connection) -> None:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='uploads'"
        ).fetchone()
        if not exists:
            return
        now = _now()
        rows = db.execute("SELECT * FROM uploads ORDER BY rowid").fetchall()
        for row in rows:
            file_id = str(row["file_id"])
            content_hash = _legacy_content_hash(str(row["path"]), file_id)
            existing = db.execute(
                "SELECT file_id FROM files WHERE file_id=? OR content_hash=?",
                (file_id, content_hash),
            ).fetchone()
            target_file_id = str(existing["file_id"]) if existing else file_id
            if existing is None:
                db.execute(
                    "INSERT OR IGNORE INTO files "
                    "(file_id, content_hash, filename, file_type, path, size, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        file_id,
                        content_hash,
                        row["filename"],
                        row["file_type"],
                        row["path"],
                        row["size"],
                        now,
                    ),
                )
            db.execute(
                "INSERT OR IGNORE INTO run_files (run_id, file_id, attached_at) VALUES (?, ?, ?)",
                (row["run_id"], target_file_id, now),
            )
        db.execute("DROP TABLE uploads")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def _parse_options(raw: str | None) -> dict:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def create(self, run_id: str, query: str, options: dict | None = None) -> None:
        now = _now()
        options_json = json.dumps(options, ensure_ascii=False) if options else None
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs "
                "(id, query, status, created_at, updated_at, error, metrics_json, options_json) "
                "VALUES (?, ?, 'draft', ?, ?, NULL, NULL, ?)",
                (run_id, query, now, now, options_json),
            )

    def get(self, run_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, query, status, created_at, updated_at, error, options_json "
                "FROM runs WHERE id=?",
                (run_id,),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        options = self._parse_options(data.pop("options_json", None))
        data["options"] = options
        return data

    def delete(self, run_id: str) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM runs WHERE id=?", (run_id,))
        return cursor.rowcount > 0

    def list(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, query, status, created_at, updated_at, error, options_json "
                "FROM runs ORDER BY created_at DESC LIMIT 100"
            ).fetchall()
        items: list[dict] = []
        for row in rows:
            data = dict(row)
            data["options"] = self._parse_options(data.pop("options_json", None))
            items.append(data)
        return items

    def get_report_override(self, run_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT report_override FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row or not row["report_override"]:
            return None
        return str(row["report_override"])

    def save_report_override(self, run_id: str, markdown: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET report_override=?, updated_at=? WHERE id=?",
                (markdown, _now(), run_id),
            )

    def push_report_history(self, run_id: str, previous_markdown: str) -> int:
        with self._connect() as db:
            db.execute(
                "INSERT INTO report_history (run_id, markdown, created_at) VALUES (?, ?, ?)",
                (run_id, previous_markdown, _now()),
            )
            row = db.execute(
                "SELECT COUNT(*) AS cnt FROM report_history WHERE run_id=?", (run_id,)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def pop_report_history(self, run_id: str) -> tuple[str | None, int]:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, markdown FROM report_history WHERE run_id=? ORDER BY id DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if not row:
                return None, 0
            db.execute("DELETE FROM report_history WHERE id=?", (row["id"],))
            cnt_row = db.execute(
                "SELECT COUNT(*) AS cnt FROM report_history WHERE run_id=?", (run_id,)
            ).fetchone()
        return str(row["markdown"]), (int(cnt_row["cnt"]) if cnt_row else 0)

    def report_history_count(self, run_id: str) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS cnt FROM report_history WHERE run_id=?", (run_id,)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_metrics(self, run_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT metrics_json FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row or not row["metrics_json"]:
            return None
        try:
            data = json.loads(row["metrics_json"])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def save_metrics(self, run_id: str, metrics: dict) -> None:
        payload = json.dumps(metrics, ensure_ascii=False)
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET metrics_json=?, updated_at=? WHERE id=?",
                (payload, _now(), run_id),
            )

    def incomplete(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id FROM runs WHERE status IN ('queued', 'running')"
            ).fetchall()
        return [row["id"] for row in rows]

    def set_status(self, run_id: str, status: str, error: str | None = None) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET status=?, updated_at=?, error=? WHERE id=?",
                (status, _now(), error, run_id),
            )

    def set_query(self, run_id: str, query: str, options: dict | None = None) -> None:
        with self._connect() as db:
            if options is not None:
                db.execute(
                    "UPDATE runs SET query=?, options_json=?, updated_at=? WHERE id=?",
                    (query, json.dumps(options, ensure_ascii=False), _now(), run_id),
                )
            else:
                db.execute(
                    "UPDATE runs SET query=?, updated_at=? WHERE id=?", (query, _now(), run_id)
                )

    # ------------------------------------------------------------------
    # Global File Library & Run Associations
    # ------------------------------------------------------------------

    def upsert_file(self, item: dict) -> tuple[dict, bool]:
        """Insert a file into the global library or return the existing deduplicated record."""
        now = _now()
        with self._connect() as db:
            existing = db.execute(
                "SELECT * FROM files WHERE file_id=? OR content_hash=?",
                (item["file_id"], item["content_hash"]),
            ).fetchone()
            if existing is not None:
                row_dict = dict(existing)
                if not Path(row_dict["path"]).is_file() and Path(item["path"]).is_file():
                    db.execute(
                        "UPDATE files SET path=?, size=? WHERE file_id=?",
                        (item["path"], item["size"], row_dict["file_id"]),
                    )
                    row_dict["path"] = item["path"]
                    row_dict["size"] = item["size"]
                return row_dict, False

            db.execute(
                "INSERT INTO files "
                "(file_id, content_hash, filename, file_type, path, size, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    item["file_id"],
                    item["content_hash"],
                    item["filename"],
                    item["file_type"],
                    item["path"],
                    item["size"],
                    now,
                ),
            )
            created = db.execute(
                "SELECT * FROM files WHERE file_id=?", (item["file_id"],)
            ).fetchone()
        return dict(created), True

    def get_file(self, file_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM files WHERE file_id=?", (file_id,)).fetchone()
        return dict(row) if row else None

    def list_files(self) -> list[dict]:
        placeholders = ", ".join("?" for _ in ACTIVE_RUN_STATUSES)
        with self._connect() as db:
            rows = db.execute(
                f"""
                SELECT
                    f.file_id,
                    f.content_hash,
                    f.filename,
                    f.file_type,
                    f.path,
                    f.size,
                    f.created_at,
                    COUNT(rf.run_id) AS run_count,
                    COALESCE(
                        SUM(CASE WHEN r.status IN ({placeholders}) THEN 1 ELSE 0 END),
                        0
                    ) AS active_run_count
                FROM files f
                LEFT JOIN run_files rf ON rf.file_id = f.file_id
                LEFT JOIN runs r ON r.id = rf.run_id
                GROUP BY f.file_id
                ORDER BY f.created_at DESC
                """,
                ACTIVE_RUN_STATUSES,
            ).fetchall()
        return [dict(row) for row in rows]

    def file_references(self, file_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT r.id AS run_id, r.query, r.status, r.created_at
                FROM run_files rf
                JOIN runs r ON r.id = rf.run_id
                WHERE rf.file_id = ?
                ORDER BY r.created_at DESC
                """,
                (file_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def attach_file(self, run_id: str, file_id: str) -> dict:
        with self._connect() as db:
            row = db.execute("SELECT * FROM files WHERE file_id=?", (file_id,)).fetchone()
            if row is None:
                raise KeyError("文件不存在")
            db.execute(
                "INSERT OR IGNORE INTO run_files (run_id, file_id, attached_at) VALUES (?, ?, ?)",
                (run_id, file_id, _now()),
            )
        return dict(row)

    def detach_file(self, run_id: str, file_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT f.*
                FROM run_files rf
                JOIN files f ON f.file_id = rf.file_id
                WHERE rf.run_id = ? AND rf.file_id = ?
                """,
                (run_id, file_id),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "DELETE FROM run_files WHERE run_id=? AND file_id=?", (run_id, file_id)
            )
        return dict(row)

    def delete_library_file(self, file_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM files WHERE file_id=?", (file_id,)).fetchone()
            if row is None:
                return None
            db.execute("DELETE FROM run_files WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM files WHERE file_id=?", (file_id,))
        return dict(row)

    def files(self, run_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT f.*
                FROM run_files rf
                JOIN files f ON f.file_id = rf.file_id
                WHERE rf.run_id = ?
                ORDER BY rf.rowid
                """,
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # Backward-compatible aliases
    def add_file(self, item: dict) -> None:
        stored, _ = self.upsert_file(item)
        self.attach_file(item["run_id"], stored["file_id"])

    def delete_file(self, run_id: str, file_id: str) -> dict | None:
        return self.detach_file(run_id, file_id)
