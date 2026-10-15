"""Thread-safe readiness, independent of whether the HTTP thread is alive."""
from __future__ import annotations

import threading
import time
from typing import Any


class RuntimeHealth:
    def __init__(self, stale_ms: int = 5000, *, required=("input", "inference")) -> None:
        self.stale_ms = max(100, int(stale_ms))
        self._lock = threading.Lock()
        self._stages: dict[str, dict[str, Any]] = {}
        self._stopped = False
        self.required = tuple(required)

    def mark(self, stage: str, *, at_ms: int | None = None, error: str | None = None) -> None:
        with self._lock:
            self._stages[stage] = {
                "updated_at_ms": int(time.time() * 1000) if at_ms is None else int(at_ms),
                "error": error,
            }

    def stop(self) -> None:
        with self._lock:
            self._stopped = True

    def snapshot(self, *, at_ms: int | None = None) -> dict[str, Any]:
        now = int(time.time() * 1000) if at_ms is None else int(at_ms)
        with self._lock:
            stages = {
                stage: {**value, "age_ms": max(0, now - value["updated_at_ms"]),
                        "healthy": value["error"] is None
                        and 0 <= now - value["updated_at_ms"] <= self.stale_ms}
                for stage, value in self._stages.items()
            }
            ready = not self._stopped and all(
                stages.get(stage, {}).get("healthy", False) for stage in self.required
            )
            return {"ready": ready, "stopped": self._stopped, "stages": stages}
