from __future__ import annotations

import asyncio
import json
import hashlib
import os
import queue
import threading
import time
from contextlib import suppress
from typing import Any

from .command_queue import admit, is_management

from .vision_protocol import (
    COMMAND_MESSAGE_TYPE,
    CommandDeduper,
    command_is_expired,
    command_times,
    normalize_command,
)


class RoomCommandSubscriber:
    """Subscribe to raw ASR and canonical commands from ``reb_main`` only."""

    def __init__(
        self,
        url: str | None,
        target_type: str,
        source: str,
        command_queue: queue.Queue[dict[str, Any]],
        *,
        command_url: str | None = None,
        dedupe_window_ms: int = 30_000,
        allow_asr: bool = True,
        asr_activity_queue: queue.Queue[dict[str, Any]] | None = None,
        management_queue: queue.Queue[dict[str, Any]] | None = None,
        source_clock_offset_ms: int | None = None,
        on_command_result=None,
    ) -> None:
        configured_url = str(command_url or os.environ.get("ROOM_COMMAND_URL") or "").strip()
        self.url = configured_url or str(url or "").strip()
        self.target_type = str(target_type or "").strip().lower()
        self.source = str(source or self.target_type or "unknown").strip()
        self.command_queue = command_queue
        self.management_queue = management_queue
        self.source_clock_offset_ms = source_clock_offset_ms
        self.on_command_result = on_command_result
        self.allow_asr = bool(allow_asr)
        self.asr_activity_queue = asr_activity_queue
        self._deduper = CommandDeduper(dedupe_window_ms)
        self._activity_deduper = CommandDeduper(dedupe_window_ms)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_local_issued_at_ms = 0
        self.connected = False
        self._loop = None
        self._websocket = None

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.target_type)

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._thread_main,
            name=f"{self.source}-room-command-subscriber",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._loop is not None and self._loop.is_running() and self._websocket is not None:
            websocket = self._websocket
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(lambda: asyncio.create_task(websocket.close()))
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[ROOM_CMD] subscriber stopped source={self.source}: {exc}", flush=True)

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        try:
            from websockets.legacy.client import connect
        except ImportError:
            print("[ROOM_CMD] disabled: install websockets>=12,<16", flush=True)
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
                    max_queue=32,
                    max_size=2 * 1024 * 1024,
                ) as websocket:
                    self.connected, self._websocket = True, websocket
                    retry_delay = 1.0
                    print(
                        f"[ROOM_CMD] connected source={self.source} "
                        f"type={self.target_type} url={self.url}",
                        flush=True,
                    )
                    async for message in websocket:
                        if self._stop.is_set():
                            break
                        command = self._parse_command(message)
                        if command is not None:
                            self._enqueue(command)
            except Exception as exc:
                self.connected, self._websocket = False, None
                if self._stop.is_set():
                    break
                print(
                    f"[ROOM_CMD] disconnected source={self.source}: {exc}; "
                    f"retry={retry_delay:.1f}s",
                    flush=True,
                )
                await self._sleep_or_stop(retry_delay)
                retry_delay = min(10.0, retry_delay * 1.8)
            finally:
                self.connected, self._websocket = False, None

    async def _sleep_or_stop(self, seconds: float) -> None:
        deadline = asyncio.get_running_loop().time() + max(0.0, seconds)
        while not self._stop.is_set():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.2, remaining))

    def _report(self, command: dict, state: str, reason: str) -> None:
        if self.on_command_result is not None:
            self.on_command_result(command, state, reason)

    def _enqueue(self, command: dict[str, Any]) -> bool:
        management = self.management_queue is not None and is_management(command)
        pending = self.management_queue if management else self.command_queue
        result = admit(pending, command, management_only=management)
        for old in result.evicted:
            self._deduper.forget(old)
            self._report(old, "cancelled", "superseded_before_start")
        if not result.accepted:
            self._deduper.forget(command)
            self._report(command, "rejected", "queue_full")
            return False
        self._report(command, "queued", "accepted_to_queue")
        return True

    def _target_matches(self, command: dict[str, Any]) -> bool:
        target = str(command.get("target") or "").strip().lower()
        wanted = self.target_type
        action = str(command.get("action") or "").strip().lower()
        # Attention is global even though inference is modular.  Every visual
        # runtime must observe every tracking/clear command so all local
        # priority gates advance together before a module decides whether it
        # needs to run work for that target category.
        if action == "clear_tracking":
            if target in {"", "visual", "all"}:
                return wanted in {"face", "object", "gesture", "visual", "all", "*"}
            # Unified subscribes as ``visual`` and performs the final internal
            # routing. Standalone modules only receive a category-specific
            # clear when that category matches.
            return wanted in {target, "visual", "all", "*"}
        if action in {
            "track_face",
            "track_object",
            "track_gesture",
            "track_visual",
        }:
            return wanted in {"face", "object", "gesture", "visual", "all", "*"}
        if wanted in {"*", "all", "visual"}:
            return True
        if target in {wanted, "visual", "all"}:
            return True
        return False

    def _parse_command(self, message: Any) -> dict[str, Any] | None:
        """Parse one JSON room message into a canonical command."""

        if not isinstance(message, str):
            if isinstance(message, bytes):
                try:
                    message = message.decode("utf-8")
                except UnicodeDecodeError:
                    return None
            else:
                return None
        text = message.strip()
        if not text.startswith("{"):
            return None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        raw_type = str(payload.get("type") or "").strip().lower()
        if raw_type == "asr" and not self.allow_asr:
            return None
        if raw_type not in {"asr", COMMAND_MESSAGE_TYPE}:
            return None
        received = int(time.time() * 1000)
        local_clock = not any(payload.get(key) is not None for key in ("issued_at_ms", "timestamp_ms", "timestamp"))
        local_issued = None
        if local_clock:
            local_issued = max(received, self._last_local_issued_at_ms + 1)
            self._last_local_issued_at_ms = local_issued
        clock = command_times(payload, received_at_ms=received,
                              source_clock_offset_ms=self.source_clock_offset_ms,
                              local_issued_at_ms=local_issued)
        command = normalize_command(payload, default_source="brain", received_at_ms=received,
                                    source_clock_offset_ms=self.source_clock_offset_ms,
                                    local_issued_at_ms=local_issued)
        if command_is_expired(clock, at_ms=received) or clock["issued_at_ms"] > received + 5000:
            self._report(command or payload, "rejected", "command_expired" if clock["expires_at_ms"] <= received else "source_clock_ahead")
            return None
        if raw_type == "asr" and self.asr_activity_queue is not None:
            request_id = payload.get("request_id") or payload.get("command_id") or hashlib.sha1(
                json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            activity = {"type": "asr.activity", "text": str(payload.get("text") or "").strip(),
                        "timestamp_ms": clock["issued_at_ms"], "received_at_ms": received,
                        **{key: payload[key] for key in ("speaker_entity_id", "speaker_face_track_id", "speaker_person_track_id") if key in payload}}
            if activity["text"] and self._activity_deduper.accept({"request_id": request_id, **clock}, at_ms=received):
                try:
                    self.asr_activity_queue.put_nowait(activity)
                except queue.Full:
                    try:
                        self.asr_activity_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.asr_activity_queue.put_nowait(activity)
                    except queue.Full:
                        pass

        if command is None or not self._target_matches(command):
            return None
        if command_is_expired(command):
            self._report(command, "rejected", "command_expired")
            print(
                f"[ROOM_CMD] expired source={self.source} "
                f"request_id={command.get('request_id')}",
                flush=True,
            )
            return None
        if int(command.get("issued_at_ms") or 0) - int(time.time() * 1000) > 5000:
            self._report(command, "rejected", "source_clock_ahead")
            return None
        if not self._deduper.accept(command):
            return None
        return command
