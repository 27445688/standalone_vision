"""Durable identity bindings and latest registration/deletion state per face."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any


class FaceOperationStore:
    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS face_records (face_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.connection.commit()

    def load(self) -> dict[str, dict[str, Any]]:
        return {face_id: json.loads(payload) for face_id, payload in
                self.connection.execute("SELECT face_id, payload FROM face_records")}

    def save(self, face_id: str, record: dict[str, Any] | None) -> None:
        if self.connection is None:
            return
        with self.connection:
            if record is None:
                self.connection.execute("DELETE FROM face_records WHERE face_id=?", (face_id,))
            else:
                self.connection.execute("INSERT OR REPLACE INTO face_records VALUES (?, ?)",
                                        (face_id, json.dumps(record, ensure_ascii=False)))

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
