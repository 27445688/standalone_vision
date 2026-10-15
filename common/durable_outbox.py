"""Small SQLite-backed outbox for low-rate reliable room events.

Rows are removed only after the WebSocket ``send`` call succeeds, or when a
row is no longer safe/useful to replay (an expired gesture or the configured
retention deadline).  This is transport durability, not an application-level
ACK: the room protocol currently has no delivery acknowledgement contract.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DEFAULT_RELIABLE_RETENTION_MS = 48 * 60 * 60 * 1000


@dataclass(frozen=True)
class OutboxRecord:
    row_id: int
    payload: dict[str, Any]
    created_at_ms: int
    expires_at_ms: int | None
    retention_until_ms: int


class DurableOutbox:
    """Thread-safe FIFO outbox with explicit send acknowledgement."""

    def __init__(
        self,
        path: str | Path,
        *,
        retention_ms: int = DEFAULT_RELIABLE_RETENTION_MS,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_ms = max(1, int(retention_ms))
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(self.path),
            timeout=5.0,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS reliable_outbox (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                payload_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER,
                retention_until_ms INTEGER NOT NULL
            )
            """
        )
        self._connection.commit()
        self._closed = False

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    @staticmethod
    def _expires_at(payload: Mapping[str, Any]) -> int | None:
        value = payload.get("expires_at_ms")
        if isinstance(value, bool):
            return None
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError, OverflowError):
            return None

    def _purge_locked(self, at_ms: int) -> int:
        cursor = self._connection.execute(
            """
            DELETE FROM reliable_outbox
            WHERE (expires_at_ms IS NOT NULL AND expires_at_ms <= ?)
               OR retention_until_ms <= ?
            """,
            (int(at_ms), int(at_ms)),
        )
        self._connection.commit()
        return max(0, int(cursor.rowcount or 0))

    def enqueue(
        self,
        payload: Mapping[str, Any],
        *,
        created_at_ms: int | None = None,
    ) -> int | None:
        """Persist a message and return its row id.

        An already-expired event is intentionally not persisted and must not
        be replayed after a reconnect.
        """

        created = self._now_ms() if created_at_ms is None else int(created_at_ms)
        expires_at = self._expires_at(payload)
        if expires_at is not None and expires_at <= created:
            return None
        retention_until = created + self.retention_ms
        if expires_at is not None:
            retention_until = min(retention_until, expires_at)
        encoded = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._purge_locked(created)
            cursor = self._connection.execute(
                """
                INSERT INTO reliable_outbox
                    (payload_json, created_at_ms, expires_at_ms, retention_until_ms)
                VALUES (?, ?, ?, ?)
                """,
                (encoded, created, expires_at, retention_until),
            )
            self._connection.commit()
            return int(cursor.lastrowid)

    def peek(self, *, at_ms: int | None = None) -> OutboxRecord | None:
        current = self._now_ms() if at_ms is None else int(at_ms)
        with self._lock:
            self._purge_locked(current)
            row = self._connection.execute(
                """
                SELECT row_id, payload_json, created_at_ms,
                       expires_at_ms, retention_until_ms
                FROM reliable_outbox
                ORDER BY row_id ASC
                LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(str(row[1]))
        except (TypeError, ValueError, json.JSONDecodeError):
            # A corrupt row cannot be delivered safely.  Remove only that row
            # and let the next valid message proceed.
            self.ack(int(row[0]))
            return None
        if not isinstance(payload, dict):
            self.ack(int(row[0]))
            return None
        return OutboxRecord(
            row_id=int(row[0]),
            payload=payload,
            created_at_ms=int(row[2]),
            expires_at_ms=None if row[3] is None else int(row[3]),
            retention_until_ms=int(row[4]),
        )

    def ack(self, row_id: int) -> None:
        """Delete one row after the transport send has returned successfully."""

        with self._lock:
            self._connection.execute(
                "DELETE FROM reliable_outbox WHERE row_id = ?",
                (int(row_id),),
            )
            self._connection.commit()

    def purge(self, *, at_ms: int | None = None) -> int:
        current = self._now_ms() if at_ms is None else int(at_ms)
        with self._lock:
            return self._purge_locked(current)

    def count(self, *, at_ms: int | None = None) -> int:
        current = self._now_ms() if at_ms is None else int(at_ms)
        with self._lock:
            self._purge_locked(current)
            row = self._connection.execute(
                "SELECT COUNT(*) FROM reliable_outbox"
            ).fetchone()
        return int(row[0] if row else 0)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True
