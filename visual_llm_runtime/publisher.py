"""Exact three-field publisher for the reb_visualllm room."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import suppress
from typing import Any


class VisualDescriptionPublisher:
    def __init__(
        self,
        url: str,
        *,
        publish_interval_s: float = 1.0,
        maximum_description_age_ms: int = 30_000,
    ) -> None:
        self.url = str(url or "").strip()
        self.publish_interval_s = max(0.1, float(publish_interval_s))
        self.maximum_description_age_ms = max(1000, int(maximum_description_age_ms))
        self._lock = threading.Lock()
        self._latest: tuple[str, int] | None = None
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._websocket: Any = None
        self._thread: threading.Thread | None = None
        self.connected = False
        self.last_sent_at_ms = 0

    @staticmethod
    def payload(description: str, timestamp: int) -> dict[str, Any]:
        return {
            "type": "visualllm",
            "description": str(description),
            "timestamp": int(timestamp),
        }

    def update(self, description: str, timestamp: int) -> None:
        text = " ".join(str(description or "").split())
        if not text:
            return
        with self._lock:
            self._latest = (text, int(timestamp))

    def start(self) -> None:
        if not self.url or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="visual-description-room-publisher",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._loop is not None and self._loop.is_running() and self._websocket is not None:
            websocket = self._websocket
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(
                    lambda: asyncio.create_task(websocket.close())
                )
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[VISUAL_LLM_ROOM] publisher stopped: {exc}", flush=True)

    async def _run(self) -> None:
        from websockets.legacy.client import connect

        self._loop = asyncio.get_running_loop()
        retry_delay = 1.0
        while not self._stop.is_set():
            incoming = None
            try:
                async with connect(
                    self.url,
                    open_timeout=5,
                    close_timeout=2,
                    ping_interval=20,
                    ping_timeout=10,
                    max_queue=1,
                ) as websocket:
                    self._websocket = websocket
                    self.connected = True
                    retry_delay = 1.0
                    incoming = asyncio.create_task(self._drain_incoming(websocket))
                    print(f"[VISUAL_LLM_ROOM] connected url={self.url}", flush=True)
                    next_send = 0.0
                    while not self._stop.is_set():
                        if incoming.done():
                            error = incoming.exception()
                            if error is not None:
                                raise error
                            raise ConnectionError("description room connection closed")
                        now = time.monotonic()
                        if now < next_send:
                            await asyncio.sleep(min(0.05, next_send - now))
                            continue
                        next_send = now + self.publish_interval_s
                        with self._lock:
                            latest = self._latest
                        if latest is None:
                            continue
                        description, timestamp = latest
                        age_ms = int(time.time() * 1000) - timestamp
                        if age_ms > self.maximum_description_age_ms:
                            continue
                        wire = json.dumps(
                            self.payload(description, timestamp),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        await websocket.send(wire)
                        self.last_sent_at_ms = int(time.time() * 1000)
            except Exception as exc:
                if not self._stop.is_set():
                    print(
                        f"[VISUAL_LLM_ROOM] disconnected: {exc}; retry={retry_delay:.1f}s",
                        flush=True,
                    )
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(10.0, retry_delay * 1.8)
            finally:
                self.connected = False
                self._websocket = None
                if incoming is not None:
                    incoming.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await incoming

    async def _drain_incoming(self, websocket: Any) -> None:
        async for _message in websocket:
            if self._stop.is_set():
                break
