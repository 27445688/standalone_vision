"""Publish JSON to one Room WebSocket channel, keeping only the newest message per key.

Real-time state (people, gaze face, gesture, scene facts) is only useful when
fresh, so each key holds one slot that newer messages overwrite.  Sending is
woken by ``publish`` instead of polling.  The connection reconnects with
exponential backoff; nothing is persisted across restarts.  The last few sent
messages per key are kept in memory for the local viewer (``outbox``).

Rooms echo every message on a channel to everyone connected to it.  Channels we
only write to just drain that echo; with ``on_message`` each incoming text is
handed over (on the publisher's thread, so the handler must return quickly).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable

logger = logging.getLogger(__name__)

HISTORY_PER_KEY = 20


def _default_connect(url: str) -> Any:
    from websockets.legacy.client import connect

    return connect(url, open_timeout=5, close_timeout=2, ping_interval=20, ping_timeout=10, max_queue=1)


class RoomPublisher:
    def __init__(self, url: str, *, name: str = "room",
                 connect: Callable[[str], Any] = _default_connect,
                 min_backoff_s: float = 1.0, max_backoff_s: float = 10.0,
                 on_message: Callable[[str], None] | None = None) -> None:
        self.url = url
        self.name = name
        self._connect = connect
        self._on_message = on_message
        self.min_backoff_s = min_backoff_s
        self.max_backoff_s = max_backoff_s
        self._slots: OrderedDict[str, tuple[dict[str, Any], int | None]] = OrderedDict()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._closing: asyncio.Event | None = None  # cuts a reconnect backoff short; new messages do not
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.sent = 0
        self.dropped_expired = 0
        self.last_sent_at_ms: int | None = None
        self.last_error: str | None = None
        self._history: dict[str, deque] = {}
        self._sent_by_key: dict[str, int] = {}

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
        loop = self._loop
        for event in (self._wake, self._closing):
            if loop is not None and event is not None:
                try:
                    loop.call_soon_threadsafe(event.set)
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

    def outbox(self) -> dict[str, Any]:
        """Connection state plus the most recent sent messages per key, newest last."""
        state = self.snapshot()
        with self._lock:
            state["keys"] = {key: {"sent": self._sent_by_key.get(key, 0), "messages": list(history)}
                             for key, history in self._history.items()}
        return state

    def _remember(self, key: str, payload: dict[str, Any], sent_at_ms: int) -> None:
        with self._lock:
            self._sent_by_key[key] = self._sent_by_key.get(key, 0) + 1
            self._history.setdefault(key, deque(maxlen=HISTORY_PER_KEY)).append(
                {"sent_at_ms": sent_at_ms, "payload": payload})

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._closing = asyncio.Event()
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
            try:  # waiting on _wake here would retry on every published frame while the Room is down
                await asyncio.wait_for(self._closing.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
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
            self._remember(key, payload, self.last_sent_at_ms)

    def _take_peek_empty(self) -> bool:
        with self._lock:
            return not self._slots

    async def _drain(self, websocket: Any) -> None:
        async for message in websocket:  # read everything, so the echo never fills the receive buffer
            if self._on_message is None:
                continue
            if isinstance(message, bytes):
                message = message.decode("utf-8", errors="replace")
            try:
                self._on_message(message)
            except Exception:  # a bad message must not drop the connection
                logger.exception("room %s: incoming message handler failed", self.name)
