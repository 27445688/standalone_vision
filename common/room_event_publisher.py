from __future__ import annotations

import asyncio
import copy
import json
import os
import queue
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .durable_outbox import (
    DEFAULT_RELIABLE_RETENTION_MS,
    DurableOutbox,
)
from .vision_protocol import (
    EXECUTION_MESSAGE_TYPE,
    PERCEPTION_MESSAGE_TYPE,
    PROTOCOL_VERSION,
)


DEFAULT_GESTURE_RELIABLE_TTL_MS = 1_000


@dataclass(frozen=True)
class _CoordinateUpdate:
    payload: dict[str, Any]
    expires_at_ms: int | None


@dataclass(frozen=True)
class _GestureUpdate:
    payload: dict[str, Any]
    expires_at_ms: int | None
    generation: int


class RoomEventPublisher:
    """WebSocket room publisher for robot-main result messages."""

    def __init__(
        self,
        url: str | None,
        output_type: str,
        source: str,
        *,
        reliable_spool_path: str | Path | None = None,
        reliable_retention_ms: int | None = None,
        gesture_reliable_ttl_ms: int = DEFAULT_GESTURE_RELIABLE_TTL_MS,
        queue_size: int = 1,
        exact_payloads: bool = False,
        output_protocol_version: int = 1,
        camera_id: str | None = None,
    ) -> None:
        self.url = str(url or "").strip()
        self.output_type = str(output_type or source or "vision").strip()
        self.source = str(source or self.output_type or "unknown").strip()
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self._reliable_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        self._coordinate_lock = threading.Lock()
        self._coordinates: dict[str, _CoordinateUpdate] = {}
        self._coordinate_expiry: dict[str, int] = {}
        self._coordinate_sent: dict[str, dict] = {}
        self._coordinate_latency_ms: dict[str, float | None] = {
            "face": None,
            "object": None,
        }
        self._gesture_lock = threading.Lock()
        self._gesture_latest: _GestureUpdate | None = None
        self._gesture_pending = False
        self._gesture_generation = 0
        self._gesture_evidence: Any = None
        self._gesture_phases: dict[str, int] = {}
        self._gesture_channel_used = bool(exact_payloads)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._websocket: Any = None
        self.connected = False
        self.last_sent_at_ms = 0
        self._publisher_session_id = uuid.uuid4().hex
        self._wire_sequence = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        retention_value = reliable_retention_ms
        if retention_value is None:
            try:
                retention_value = int(
                    os.environ.get(
                        "VISION_RELIABLE_RETENTION_MS",
                        str(DEFAULT_RELIABLE_RETENTION_MS),
                    )
                )
            except (TypeError, ValueError):
                retention_value = DEFAULT_RELIABLE_RETENTION_MS
        self.reliable_retention_ms = max(1, int(retention_value))
        self.gesture_reliable_ttl_ms = max(100, int(gesture_reliable_ttl_ms))
        self.exact_payloads = bool(exact_payloads)
        self.output_protocol_version = int(output_protocol_version)
        self.camera_id = camera_id
        self.reliable_spool_path = (
            Path(reliable_spool_path) if reliable_spool_path is not None else None
        )
        self._reliable_outbox = (
            DurableOutbox(
                self.reliable_spool_path,
                retention_ms=self.reliable_retention_ms,
            )
            if self.reliable_spool_path is not None
            else None
        )

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    @property
    def pending_reliable_count(self) -> int:
        if self._reliable_outbox is not None:
            return self._reliable_outbox.count()
        return self._reliable_queue.qsize()

    @property
    def pending_count(self) -> int:
        with self._coordinate_lock:
            count = self._queue.qsize() + len(self._coordinates)
        with self._gesture_lock:
            return count + int(self._gesture_pending)

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._thread_main,
            name=f"{self.source}-room-publisher",
            daemon=True,
        )
        self._thread.start()

    def publish(self, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        if self.exact_payloads and payload.get("kind") == "gesture":
            self._publish_legacy_gesture(payload)
            return
        message = self._prepare_message(payload)
        try:
            self._queue.put_nowait(message)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(message)
            except queue.Full:
                pass

    def publish_reliable(self, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        if self.exact_payloads and payload.get("kind") == "gesture":
            self._publish_legacy_gesture(payload)
            return
        message = self._prepare_message(payload)
        self._apply_reliable_expiry(message)
        outbox_id: int | None = None
        if self._reliable_outbox is not None:
            outbox_id = self._reliable_outbox.enqueue(message)
            if outbox_id is None:
                return
            # This is an in-process queue correlation key only.  The SQLite
            # payload and the room message never expose it.
            message["_outbox_id"] = outbox_id
        try:
            self._reliable_queue.put_nowait(message)
        except queue.Full:
            # A durable publisher may drop this in-memory wake-up without
            # losing the SQLite row.  Non-durable callers retain the previous
            # bounded newest-message behavior.
            try:
                self._reliable_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._reliable_queue.put_nowait(message)
            except queue.Full:
                pass

    def _publish_legacy_gesture(self, payload: dict[str, Any]) -> None:
        deadline = payload.get("expires_at_ms")
        if deadline is None:
            deadline = int(time.time() * 1000) + self.gesture_reliable_ttl_ms
        self.publish_gesture(payload, expires_at_ms=int(deadline))

    def publish_gesture(
        self,
        payload: dict[str, Any],
        *,
        expires_at_ms: int | None,
        evidence_id: Any = None,
        lifecycle_id: str | None = None,
        phase_seq: int | None = None,
    ) -> bool:
        """Replace the current gesture state; retry it until sent or superseded.

        Live state has an observation deadline. A stop survives disconnects
        in this process, but is superseded by a newer lifecycle. These short
        lived states deliberately do not replay from SQLite after restart;
        the robot must also enforce its own receive watchdog.
        """
        gesture = payload.get("gesture")
        if payload.get("kind") != "gesture" or not isinstance(gesture, dict):
            raise ValueError("gesture updates require a gesture payload")
        state = str(gesture.get("state") or "idle").lower()
        live = state in {"start", "active"}
        if live and (expires_at_ms is None or isinstance(expires_at_ms, bool)):
            raise ValueError("live gestures require an observation deadline")
        if not self.enabled:
            return False
        with self._gesture_lock:
            previous = self._gesture_evidence
            if evidence_id is not None and previous is not None:
                if evidence_id == previous and live:
                    return False
                # Receiver frame ids are monotonic. Source ids can instead
                # be (session_id, frame_id), and reset only in a new session.
                if isinstance(evidence_id, int) and isinstance(previous, int):
                    if evidence_id < previous:
                        return False
                elif (isinstance(evidence_id, tuple) and isinstance(previous, tuple)
                      and len(evidence_id) == len(previous) == 2
                      and evidence_id[0] == previous[0]
                      and int(evidence_id[1]) < int(previous[1])):
                    return False
            if lifecycle_id is not None and phase_seq is not None:
                phase = int(phase_seq)
                if phase < self._gesture_phases.get(str(lifecycle_id), -1):
                    return False
                self._gesture_phases[str(lifecycle_id)] = phase
                while len(self._gesture_phases) > 128:
                    self._gesture_phases.pop(next(iter(self._gesture_phases)))
            if evidence_id is not None:
                self._gesture_evidence = evidence_id
            self._gesture_channel_used = True
            self._gesture_generation += 1
            self._gesture_latest = _GestureUpdate(
                copy.deepcopy(payload), int(expires_at_ms) if live else None,
                self._gesture_generation,
            )
            self._gesture_pending = True
            return True

    def _peek_gesture(self, at_ms: int) -> _GestureUpdate | None:
        with self._gesture_lock:
            update = self._gesture_latest
            if (update is not None and update.expires_at_ms is not None
                    and at_ms >= update.expires_at_ms):
                payload = copy.deepcopy(update.payload)
                payload["gesture"]["state"] = "stop"
                payload["gesture"]["active_finger_length_ratio"] = 0.0
                # Optional v2 metadata must allow a fresh revocation to pass
                # a consumer's expiry gate, while retaining the evidence id.
                if "expires_at_ms" in payload:
                    payload["expires_at_ms"] = at_ms + self.gesture_reliable_ttl_ms
                if "timestamp_ms" in payload:
                    payload["timestamp_ms"] = at_ms
                self._gesture_generation += 1
                update = _GestureUpdate(payload, None, self._gesture_generation)
                self._gesture_latest = update
                self._gesture_pending = True
            return update if self._gesture_pending else None

    def _ack_gesture(self, update: _GestureUpdate) -> None:
        with self._gesture_lock:
            if self._gesture_latest is update:
                self._gesture_pending = False

    def _obsolete_gesture_message(self, message: dict[str, Any]) -> bool:
        # Older Unified versions wrote compact edges into this same spool.
        # Mixing their replay with the current state slot could resurrect an
        # already stopped gesture. Management rows keep their existing ACKs.
        return self._gesture_channel_used and message.get("kind") == "gesture"

    def publish_coordinates(
        self, payload: dict[str, Any], *, expires_at_ms: int | None,
        latency_started_monotonic: float | None = None,
    ) -> None:
        """Keep only the newest compact Face/Object update, with a local TTL.

        Deadlines stay outside the wire payload. Empty tracks revoke the last
        target and remain pending until sent or superseded by a newer update.
        """
        kind = payload.get("kind")
        if kind not in {"face", "object"} or not isinstance(payload.get("tracks"), list):
            raise ValueError("coordinate updates require compact face/object tracks")
        deadline = None
        if payload["tracks"]:
            if expires_at_ms is None or isinstance(expires_at_ms, bool):
                raise ValueError("live coordinates require an observation deadline")
            deadline = int(expires_at_ms)
        if not self.enabled:
            return
        message = copy.deepcopy(payload)
        # These fields are transport-local and are removed before JSON
        # serialization. They let the sender measure a frame-specific result
        # through the actual websocket.send completion boundary.
        if latency_started_monotonic is not None:
            message["_latency_kind"] = kind
            message["_latency_started_monotonic"] = float(latency_started_monotonic)
        update = _CoordinateUpdate(message, deadline)
        with self._coordinate_lock:
            self._coordinates[kind] = update

    @property
    def coordinate_latency_ms(self) -> dict[str, float | None]:
        """Most recent successful Face/Object coordinate send durations."""

        with self._coordinate_lock:
            return dict(self._coordinate_latency_ms)

    def _peek_coordinates(
        self, at_ms: int,
    ) -> tuple[str, _CoordinateUpdate, dict[str, Any]] | None:
        with self._coordinate_lock:
            # Revoke a delivered target even if the input stream stops and no
            # new inference result ever arrives. Keep the revoke across retries.
            for kind, deadline in self._coordinate_expiry.items():
                if at_ms >= deadline and kind not in self._coordinates:
                    self._coordinates[kind] = _CoordinateUpdate(
                        self._coordinate_revoke(kind, self._coordinate_sent.get(kind, {}), at_ms), None,
                    )
            for kind, update in self._coordinates.items():
                payload = update.payload
                if update.expires_at_ms is not None and at_ms >= update.expires_at_ms:
                    payload = self._coordinate_revoke(kind, payload, at_ms)
                return kind, update, payload
        return None

    @staticmethod
    def _coordinate_revoke(kind: str, original: dict, at_ms: int) -> dict:
        if original.get("protocol_version") == 2:
            revoked = {
                **original,
                "tracks": [],
                "timestamp_ms": at_ms,
                "expires_at_ms": None,
            }
            revoked.pop("_latency_kind", None)
            revoked.pop("_latency_started_monotonic", None)
            return revoked
        return {"type": PERCEPTION_MESSAGE_TYPE, "kind": kind, "tracks": []}

    def _ack_coordinates(
        self, kind: str, update: _CoordinateUpdate, sent: dict[str, Any],
    ) -> None:
        with self._coordinate_lock:
            # A producer may have replaced this slot while send was awaiting IO.
            pending = self._coordinates.pop(kind, None)
            if pending is not None and pending is not update:
                # Rotate a refreshed slot behind the other kind. A fast Face
                # producer must not starve Object while the socket is slow.
                self._coordinates[kind] = pending
            if sent.get("tracks") and update.expires_at_ms is not None:
                self._coordinate_expiry[kind] = update.expires_at_ms
                self._coordinate_sent[kind] = sent
            else:
                self._coordinate_expiry.pop(kind, None)
                self._coordinate_sent.pop(kind, None)

    def publish_perception(
        self,
        payload: dict[str, Any],
        *,
        reliable: bool = False,
    ) -> None:
        """Publish a canonical rich perception event to ``reb_visualdata``."""

        event = dict(payload)
        event["type"] = PERCEPTION_MESSAGE_TYPE
        event["message_type"] = PERCEPTION_MESSAGE_TYPE
        event["protocol_version"] = PROTOCOL_VERSION
        if reliable:
            self.publish_reliable(event)
        else:
            self.publish(event)

    def publish_execution(self, payload: dict[str, Any]) -> None:
        """Publish the single compact cloud decision selected by Attention."""

        event = dict(payload)
        event["type"] = EXECUTION_MESSAGE_TYPE
        event["message_type"] = EXECUTION_MESSAGE_TYPE
        event["protocol_version"] = PROTOCOL_VERSION
        # Decision messages expire quickly.  Keeping only the newest avoids
        # replaying stale visual targets after a WebSocket reconnect.
        self.publish(event)

    def _prepare_message(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.exact_payloads:
            return dict(payload)
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        message = dict(payload)
        message["type"] = str(message.get("type") or self.output_type)
        message.setdefault("message_type", message["type"])
        message.setdefault("protocol_version", PROTOCOL_VERSION)
        # Preserve a semantic source supplied by an attention/vision caller;
        # the transport owner remains available as ``publisher_source``.
        message.setdefault("source", self.source)
        message["publisher_source"] = self.source
        message["sequence"] = sequence
        message.setdefault("timestamp_ms", int(time.time() * 1000))
        return message

    def _wire_payload(self, message: dict[str, Any]) -> dict[str, Any]:
        payload = dict(message)
        payload.pop("_outbox_id", None)
        payload.pop("_latency_kind", None)
        payload.pop("_latency_started_monotonic", None)
        if self.exact_payloads:
            # Reliable gesture expiry remains transport-internal. The room
            # receives exactly the compact application payload supplied by
            # Unified Runtime.
            payload.pop("ttl_ms", None)
            payload.pop("expires_at_ms", None)
            payload.pop("timestamp_ms", None)
        return payload

    def _apply_reliable_expiry(self, message: dict[str, Any]) -> None:
        """Give gesture phases a hard replay deadline.

        Management/runtime status events deliberately have no protocol TTL;
        their disk retention is controlled by ``reliable_retention_ms``.
        """

        kind = str(message.get("kind") or "").strip().lower()
        gesture = message.get("gesture")
        gesture_payload = gesture if isinstance(gesture, dict) else {}
        phase = str(
            gesture_payload.get("state") or message.get("state") or ""
        ).strip().lower()
        if kind != "gesture" or phase not in {"start", "active", "stop"}:
            return
        try:
            timestamp_ms = int(message.get("timestamp_ms"))
        except (TypeError, ValueError, OverflowError):
            timestamp_ms = int(time.time() * 1000)
            message["timestamp_ms"] = timestamp_ms
        try:
            expires_at_ms = int(message.get("expires_at_ms"))
        except (TypeError, ValueError, OverflowError):
            try:
                ttl_ms = max(100, int(message.get("ttl_ms")))
            except (TypeError, ValueError, OverflowError):
                ttl_ms = self.gesture_reliable_ttl_ms
            expires_at_ms = timestamp_ms + ttl_ms
        else:
            ttl_ms = max(0, expires_at_ms - timestamp_ms)
        message["ttl_ms"] = ttl_ms
        message["expires_at_ms"] = expires_at_ms

    @staticmethod
    def _message_is_expired(message: dict[str, Any], at_ms: int) -> bool:
        value = message.get("expires_at_ms")
        if value is None or isinstance(value, bool):
            return False
        try:
            return int(value) <= int(at_ms)
        except (TypeError, ValueError, OverflowError):
            return False

    def _discard_memory_outbox_id(self, outbox_id: int) -> None:
        retained: list[dict[str, Any]] = []
        while True:
            try:
                message = self._reliable_queue.get_nowait()
            except queue.Empty:
                break
            if message.get("_outbox_id") != outbox_id:
                retained.append(message)
        for message in retained:
            try:
                self._reliable_queue.put_nowait(message)
            except queue.Full:
                break

    def close(self) -> None:
        self._stop.set()
        loop, websocket = self._loop, self._websocket
        if loop is not None and loop.is_running() and websocket is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda: asyncio.create_task(websocket.close()))
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._reliable_outbox is not None and not (
            self._thread and self._thread.is_alive()
        ):
            self._reliable_outbox.close()

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[ROOM_WS] publisher stopped source={self.source}: {exc}", flush=True)

    async def _run(self) -> None:
        try:
            from websockets.legacy.client import connect
        except ImportError:
            print("[ROOM_WS] disabled: install websockets>=12,<16", flush=True)
            return

        self._loop = asyncio.get_running_loop()
        retry_delay = 1.0
        while not self._stop.is_set():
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
                    print(
                        f"[ROOM_WS] connected source={self.source} url={self.url}",
                        flush=True,
                    )
                    drain_task = asyncio.create_task(self._drain_incoming(websocket))
                    try:
                        await self._send_pending(websocket)
                    finally:
                        self.connected = False
                        self._websocket = None
                        drain_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await drain_task
            except Exception as exc:
                self.connected = False
                self._websocket = None
                if self._stop.is_set():
                    break
                print(
                    f"[ROOM_WS] disconnected source={self.source}: {exc}; "
                    f"retry={retry_delay:.1f}s",
                    flush=True,
                )
                deadline = asyncio.get_running_loop().time() + retry_delay
                while not self._stop.is_set() and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(min(0.2, max(0.0, deadline - asyncio.get_running_loop().time())))
                retry_delay = min(10.0, retry_delay * 1.8)

    async def _drain_incoming(self, websocket: Any) -> None:
        """Consume room control traffic so the bounded receive queue can drain."""
        async for _message in websocket:
            if self._stop.is_set():
                break

    async def _send(self, websocket: Any, payload: dict[str, Any]) -> None:
        latency_kind = payload.get("_latency_kind")
        latency_started = payload.get("_latency_started_monotonic")
        payload = self._wire_payload(payload)
        if self.output_protocol_version == 2 and payload.get("type") == PERCEPTION_MESSAGE_TYPE:
            # This boundary also covers command/timeout clears with no frame.
            # Null observation fields mean control-only, never a fresh sample.
            payload = {"protocol_version": 2, "camera_id": self.camera_id,
                       "frame_id": None, "frame_size": None, "captured_at_ms": None,
                       "received_at_ms": None, "expires_at_ms": None,
                       "source_session_id": None, "source_frame_id": None,
                       "source_captured_at_ms": None, "clock_synchronized": False,
                       **payload, "protocol_version": 2}
            payload.setdefault("timestamp_ms", int(time.time() * 1000))
        if payload.get("protocol_version") == 2:
            self._wire_sequence += 1
            payload = {**payload, "sequence": self._wire_sequence,
                       "publisher_session_id": self._publisher_session_id}
        await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        if latency_kind in {"face", "object"} and latency_started is not None:
            try:
                elapsed_ms = max(
                    0.0,
                    (time.perf_counter() - float(latency_started)) * 1000.0,
                )
            except (TypeError, ValueError, OverflowError):
                elapsed_ms = None
            if elapsed_ms is not None:
                with self._coordinate_lock:
                    self._coordinate_latency_ms[str(latency_kind)] = elapsed_ms
        self.last_sent_at_ms = int(time.time() * 1000)

    async def _send_pending(self, websocket: Any) -> None:
        last_realtime_kind: str | None = None
        while not self._stop.is_set():
            if getattr(websocket, "closed", False):
                raise ConnectionError("room connection closed")
            if self._reliable_outbox is not None:
                purged = self._reliable_outbox.purge()
                if purged:
                    print(
                        f"[ROOM_WS] reliable_expired "
                        f"source={self.source} count={purged}",
                        flush=True,
                    )
                record = self._reliable_outbox.peek()
                if record is not None:
                    if not self._obsolete_gesture_message(record.payload):
                        await self._send(websocket, self._wire_payload(record.payload))
                    # The room has no application ACK contract.
                    # Successful websocket.send is the strongest
                    # available transport acknowledgement.
                    self._reliable_outbox.ack(record.row_id)
                    self._discard_memory_outbox_id(record.row_id)
                    continue
            try:
                message = self._reliable_queue.get_nowait()
            except queue.Empty:
                coordinate = self._peek_coordinates(int(time.time() * 1000))
                gesture = self._peek_gesture(int(time.time() * 1000))
                if gesture is not None and (coordinate is None or last_realtime_kind != "gesture"):
                    await self._send(websocket, gesture.payload)
                    self._ack_gesture(gesture)
                    last_realtime_kind = "gesture"
                    continue
                if coordinate is not None:
                    kind, update, payload = coordinate
                    await self._send(websocket, payload)
                    self._ack_coordinates(kind, update, payload)
                    last_realtime_kind = kind
                    continue
                try:
                    message = self._queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.02)
                    continue
            # Durable rows are the source of truth.  If a row was
            # purged for retention/expiry (or already acked), its
            # in-memory wake-up must never bypass that decision.
            if (
                self._reliable_outbox is not None
                and message.get("_outbox_id") is not None
            ):
                continue
            if self._message_is_expired(
                message, int(time.time() * 1000)
            ) or self._obsolete_gesture_message(message):
                continue
            await self._send(websocket, self._wire_payload(message))
