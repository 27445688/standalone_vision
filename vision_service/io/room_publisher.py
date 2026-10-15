"""Publish JSON to one Room WebSocket channel, keeping only the newest message per key.

Real-time state (people, gaze face, gesture, scene facts) is only useful when
fresh, so each key holds one slot that newer messages overwrite.  Sending is
woken by ``publish`` instead of polling.  The connection reconnects with
exponential backoff; nothing is persisted across restarts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

logger = logging.getLogger(__name__)


def _default_connect(url: str) -> Any:
    from websockets.legacy.client import connect

    return connect(url, open_timeout=5, close_timeout=2, ping_interval=20, ping_timeout=10, max_queue=1)


class RoomPublisher:
    def __init__(self, url: str, *, name: str = "room",
                 connect: Callable[[str], Any] = _default_connect,
                 min_backoff_s: float = 1.0, max_backoff_s: float = 10.0) -> None:
        self.url = url
        self.name = name
        self._connect = connect
        self.min_backoff_s = min_backoff_s
        self.max_backoff_s = max_backoff_s
        self._slots: OrderedDict[str, tuple[dict[str, Any], int | None]] = OrderedDict()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.sent = 0
        self.dropped_expired = 0
        self.last_sent_at_ms: int | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------ producer
    def publish(self, key: str, payload: dict[str, Any], *, expires_at_ms: int | None = None) -> None:
        with self._lock:
            self._slots.pop(key, None)
            self._slots[key] = (payload, expires_at_ms)
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    def _take(self) -> tuple[str, dict[str, Any]] | None:
        now = int(time.time() * 1000)
        with self._lock:
            while self._slots:
                key, (payload, expires) = self._slots.popitem(last=False)
                if expires is not None and now >= expires:
                    self.dropped_expired += 1
                    continue
                return key, payload
        return None

    def _requeue(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if key not in self._slots:  # a newer message wins over a failed resend
                self._slots[key] = (payload, None)
                self._slots.move_to_end(key, last=False)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=lambda: asyncio.run(self._run()),
                                            name=f"room-{self.name}", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pending = len(self._slots)
        return {"url": self.url, "connected": self.connected, "sent": self.sent, "pending": pending,
                "dropped_expired": self.dropped_expired, "last_sent_at_ms": self.last_sent_at_ms,
                "last_error": self.last_error}

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        backoff = self.min_backoff_s
        while not self._stop.is_set():
            try:
                async with self._connect(self.url) as websocket:
                    self.connected, backoff, self.last_error = True, self.min_backoff_s, None
                    logger.info("room %s connected %s", self.name, self.url)
                    drain = asyncio.create_task(self._drain(websocket))
                    try:
                        await self._send_loop(websocket, drain)
                    finally:
                        drain.cancel()
            except Exception as exc:  # network errors are expected; keep retrying
                self.last_error = str(exc) or type(exc).__name__
                logger.warning("room %s disconnected: %s; retry in %.1fs", self.name, self.last_error, backoff)
            finally:
                self.connected = False
            if self._stop.is_set():
                break
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            backoff = min(self.max_backoff_s, backoff * 2)

    async def _send_loop(self, websocket: Any, drain: asyncio.Task) -> None:
        while not self._stop.is_set():
            if drain.done():
                raise ConnectionError("room connection closed")
            item = self._take()
            if item is None:
                self._wake.clear()
                if self._take_peek_empty():
                    try:
                        await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
                continue
            key, payload = item
            try:
                await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            except Exception:
                self._requeue(key, payload)
                raise
            self.sent += 1
            self.last_sent_at_ms = int(time.time() * 1000)

    def _take_peek_empty(self) -> bool:
        with self._lock:
            return not self._slots

    @staticmethod
    async def _drain(websocket: Any) -> None:
        async for _message in websocket:  # Rooms echo traffic; keep the receive buffer empty
            pass
