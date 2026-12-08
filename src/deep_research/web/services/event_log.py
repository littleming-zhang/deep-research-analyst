"""Durable, ordered UI events for reconnectable SSE clients."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class EventLog:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        with sqlite3.connect(db_path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS run_events (
                    run_id TEXT NOT NULL, seq INTEGER NOT NULL, event TEXT NOT NULL,
                    payload TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq)
                )
            """)

    def append(self, run_id: str, event: str, payload: dict) -> int:
        with sqlite3.connect(self.db_path, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            seq = db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_events WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            db.execute(
                "INSERT INTO run_events VALUES (?, ?, ?, ?, ?)",
                (
                    run_id,
                    seq,
                    event,
                    json.dumps(payload, ensure_ascii=False),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return seq

    def after(self, run_id: str, seq: int) -> list[dict]:
        with sqlite3.connect(self.db_path, timeout=30) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT * FROM run_events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 200",
                (run_id, seq),
            ).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def delete(self, run_id: str) -> None:
        with sqlite3.connect(self.db_path, timeout=30) as db:
            db.execute("DELETE FROM run_events WHERE run_id=?", (run_id,))
