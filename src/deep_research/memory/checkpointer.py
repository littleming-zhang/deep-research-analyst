"""Checkpointer factories (SqliteSaver for M1 local persistence, InMemorySaver for tests)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver


@contextmanager
def sqlite_checkpointer(db_path: str | Path) -> Iterator[SqliteSaver]:
    """Open a thread-safe SQLite checkpointer, creating parent folders if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


def memory_checkpointer() -> InMemorySaver:
    """In-memory checkpointer for fast unit & smoke tests."""
    return InMemorySaver()
