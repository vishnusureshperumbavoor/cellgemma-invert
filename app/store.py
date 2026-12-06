"""SQLite-backed job store. One row per screen.

Deliberately plain: a screen is a row, a run is a directory, and the JSONL cache
that `cellgemma_invert` already writes is the source of truth for scores. This
table only tracks *what was asked* and *how far it got*.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS screens (
    id          TEXT PRIMARY KEY,
    target      TEXT NOT NULL,
    direction   TEXT NOT NULL,
    dataset     TEXT NOT NULL,
    scorer      TEXT NOT NULL,
    status      TEXT NOT NULL,
    phase       TEXT,
    done        INTEGER NOT NULL DEFAULT 0,
    total       INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    candidates  TEXT NOT NULL,
    created     REAL NOT NULL,
    updated     REAL NOT NULL
)
"""


class Store:
    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(SCHEMA)
            self._conn.commit()

    def create(
        self,
        *,
        target: str,
        direction: str,
        dataset: str,
        scorer: str,
        candidates: list[dict[str, Any]],
    ) -> str:
        screen_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO screens (id, target, direction, dataset, scorer, status,"
                " phase, done, total, error, candidates, created, updated)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    screen_id, target.upper(), direction, dataset, scorer,
                    "queued", None, 0, len(candidates), None,
                    json.dumps(candidates), now, now,
                ),
            )
            self._conn.commit()
        return screen_id

    def update(self, screen_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated"] = time.time()
        columns = ", ".join(f"{name} = ?" for name in fields)
        with self._lock:
            self._conn.execute(
                f"UPDATE screens SET {columns} WHERE id = ?",
                (*fields.values(), screen_id),
            )
            self._conn.commit()

    def get(self, screen_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM screens WHERE id = ?", (screen_id,)
            ).fetchone()
        return _to_dict(row) if row else None

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM screens ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_to_dict(row) for row in rows]

    def requeue_running(self) -> int:
        """A killed server leaves rows in `running`. Re-run them: the JSONL
        cache makes a re-run cheap, and skipping them would strand the job."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE screens SET status = 'queued', phase = NULL WHERE status = 'running'"
            )
            self._conn.commit()
            return cursor.rowcount

    def queued(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM screens WHERE status = 'queued' ORDER BY created LIMIT 1"
            ).fetchall()
        return [_to_dict(row) for row in rows]


def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["candidates"] = json.loads(data["candidates"])
    return data
