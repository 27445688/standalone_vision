"""Reusable reconnecting WebSocket room subscriber.

The face/object runtimes use a command-specific adapter, while the attention
arbiter also needs to consume rich perception events.  This class keeps the
transport concern independent from either protocol.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import Callable, Mapping
from typing import Any


class RoomMessageSubscriber:
    """Read JSON messages from a room and expose them through a queue.

    ``latest_only`` is useful for high-rate perception streams.  A bounded
    command queue preserves arrival order while capacity is available;
    ``protect_control_messages`` additionally prevents ordinary traffic from
    evicting a pending clear/safety decision.
    """

    def __init__(
        self,
        url: str | None,
        message_queue: queue.Queue[dict[str, Any]],
        *,
        source: str = "room",
        latest_only: bool = False,
        protect_control_messages: bool = False,
        message_filter: Callable[[Mapping[str, Any]], bool] | None = None,
        max_size: int = 8 * 1024 * 1024,
    ) -> None:
        self.url = str(url or "").strip()
        self.message_queue = message_queue
        self.source = str(source or "room").strip()
        self.latest_only = bool(latest_only)
        self.protect_control_messages = bool(protect_control_messages)
        self.message_filter = message_filter
        self.max_size = int(max_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped = 0

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    @property
    def dropped_messages(self) -> int:
        return self._dropped

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._thread_main,
            name=f"{self.source}-room-subscriber",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[ROOM_SUB] stopped source={self.source}: {exc}", flush=True)

    async def _run(self) -> None:
        try:
            from websockets.legacy.client import connect
        except ImportError:
            print("[ROOM_SUB] disabled: install websockets>=12,<16", flush=True)
            return

        retry_delay = 1.0
        while not self._stop.is_set():
            try:
                async with connect(
                    self.url,
                    open_timeout=5,
                    close_timeout=2,
                    ping_interval=20,
                    ping_timeout=10,
                    max_queue=32 if not self.latest_only else 1,
                    max_size=self.max_size,
                ) as websocket:
                    retry_delay = 1.0
                    print(
                        f"[ROOM_SUB] connected source={self.source} url={self.url}",
                        flush=True,
                    )
                    async for message in websocket:
                        if self._stop.is_set():
                            break
                        payload = self._decode(message)
                        if payload is not None:
                            self._put(payload)
            except Exception as exc:
                if self._stop.is_set():
                    break
                print(
                    f"[ROOM_SUB] disconnected source={self.source}: {exc}; "
                    f"retry={retry_delay:.1f}s",
                    flush=True,
                )
                # Poll the stop event so close() does not wait for a long
                # backoff interval.
                await self._sleep_or_stop(retry_delay)
                retry_delay = min(10.0, retry_delay * 1.8)

    async def _sleep_or_stop(self, seconds: float) -> None:
        deadline = asyncio.get_running_loop().time() + max(0.0, seconds)
        while not self._stop.is_set():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.2, remaining))

    @staticmethod
    def _decode(message: Any) -> dict[str, Any] | None:
        if isinstance(message, bytes):
            try:
                message = message.decode("utf-8")
            except UnicodeDecodeError:
                return None
        if not isinstance(message, str):
            return None
        try:
            payload = json.loads(message)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, Mapping):
            return None
        return dict(payload)

    def _put(self, payload: dict[str, Any]) -> None:
        # Filtering must happen before latest-only replacement.  Otherwise an
        # unrelated high-rate room message could clear the retained execution
        # decision even though that message is not consumable by this client.
        if self.message_filter is not None and not self.message_filter(payload):
            return
        if self.latest_only:
            # Replace stale perception data until a consumer catches up.
            while True:
                try:
                    self.message_queue.get_nowait()
                except queue.Empty:
                    break

        if self.protect_control_messages and self._is_protected_control(payload):
            # A new clear/safety decision supersedes all queued commands and
            # must be observed before older tracking work.
            while True:
                try:
                    self.message_queue.get_nowait()
                except queue.Empty:
                    break
        try:
            self.message_queue.put_nowait(payload)
            return
        except queue.Full:
            self._dropped += 1

        if (
            self.protect_control_messages
            and self._queue_contains_protected_control()
        ):
            # Preserve a pending stop/safety decision.  This subscriber does
            # not dedupe before enqueue, so a dropped ordinary command remains
            # retryable by its producer.
            return

        if (
            self.protect_control_messages
            and self._priority(payload) < self._highest_pending_priority()
        ):
            # Attention has its own priority gate, so transport saturation
            # must not discard a queued winner for a command that the gate
            # would reject after dequeue.
            return

        # Non-control streams retain their bounded newest-message behavior.
        try:
            self.message_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.message_queue.put_nowait(payload)
        except queue.Full:
            self._dropped += 1

    @staticmethod
    def _priority(payload: Mapping[str, Any]) -> int:
        try:
            return int(payload.get("priority") or 0)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _is_protected_control(cls, payload: Mapping[str, Any]) -> bool:
        action = str(payload.get("action") or "").strip().lower()
        source = str(payload.get("source") or "").strip().lower()
        return (
            action == "clear_tracking"
            or source == "safety"
            or cls._priority(payload) >= 100
        )

    def _queue_contains_protected_control(self) -> bool:
        with self.message_queue.mutex:
            return any(
                self._is_protected_control(item)
                for item in list(self.message_queue.queue)
                if isinstance(item, Mapping)
            )

    def _highest_pending_priority(self) -> int:
        with self.message_queue.mutex:
            return max(
                (
                    self._priority(item)
                    for item in list(self.message_queue.queue)
                    if isinstance(item, Mapping)
                ),
                default=0,
            )
