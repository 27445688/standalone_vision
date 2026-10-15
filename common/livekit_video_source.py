"""LiveKit video-track adapter with the OpenCV-style source contract."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import datetime
import os
import socket
import threading
import time
from typing import Any

import numpy as np


class LiveKitVideoSource:
    """Subscribe to video from one LiveKit participant identity."""

    def __init__(
        self,
        cv2_module: Any,
        url: str,
        room: str,
        source_identity: str,
        *,
        track_name: str = "native-source",
        receiver_identity: str = "",
        api_key: str = "devkey",
        api_secret: str = "secret",
        fps: int = 30,
        read_timeout_s: float = 1.0,
    ) -> None:
        self.cv2 = cv2_module
        self.url = str(url or "").strip()
        self.room_name = str(room or "").strip()
        self.source_identity = str(source_identity or "").strip()
        self.track_name = str(track_name or "").strip()
        self.receiver_identity = str(receiver_identity or "").strip() or (
            f"vision-{socket.gethostname()}-{os.getpid()}"
        )
        self.api_key = str(api_key or "").strip()
        self.api_secret = str(api_secret or "").strip()
        self.fps = max(1, int(fps))
        self.read_timeout_s = max(0.01, float(read_timeout_s))
        if not self.url.lower().startswith(("ws://", "wss://")):
            raise ValueError(f"LiveKit URL must start with ws:// or wss://: {self.url!r}")
        if not self.room_name:
            raise ValueError("LiveKit room must not be empty")
        if not self.source_identity:
            raise ValueError("LiveKit source identity must not be empty")
        if not self.api_key or not self.api_secret:
            raise ValueError("LiveKit API key and secret must not be empty")

        self.decoder_name = "livekit_webrtc_rgb24"
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._room: Any = None
        self._track_task: asyncio.Task | None = None
        self._active_track_sid = ""
        self._latest_frame: Any = None
        self._latest_sequence = 0
        self._delivered_sequence = 0
        self._latest_received_at = 0.0
        self._latest_received_at_epoch_ms = 0
        self._delivered_received_at_epoch_ms = 0
        self._latest_metadata: dict[str, Any] = {}
        self._delivered_metadata: dict[str, Any] = {}
        self._source_frames = 0
        self._consumer_dropped_frames = 0
        self._last_read_wait_ms = 0.0
        self._conversion_total_ms = 0.0
        self._converted_frames = 0
        self._last_conversion_ms = 0.0
        self._rolling_source_fps = 0.0
        self._fps_window_started = 0.0
        self._fps_window_frames = 0
        self._last_metrics_log_at = 0.0
        self._thread = threading.Thread(
            target=self._thread_main,
            name="livekit-video-frame",
            daemon=True,
        )
        self._thread.start()

    @property
    def label(self) -> str:
        return f"{self.url}/{self.room_name}/{self.source_identity}"

    def read(self):
        wait_started = time.monotonic()
        with self._condition:
            self._condition.wait_for(
                lambda: self._latest_sequence > self._delivered_sequence or self._stop.is_set(),
                timeout=self.read_timeout_s,
            )
            self._last_read_wait_ms = (time.monotonic() - wait_started) * 1000.0
            if self._latest_sequence <= self._delivered_sequence:
                return False, None
            gap = self._latest_sequence - self._delivered_sequence
            if self._delivered_sequence > 0 and gap > 1:
                self._consumer_dropped_frames += gap - 1
            self._delivered_sequence = self._latest_sequence
            frame = self._latest_frame
            self._delivered_received_at_epoch_ms = self._latest_received_at_epoch_ms
            self._delivered_metadata = dict(self._latest_metadata)
        if frame is None:
            return False, None
        self._log_metrics_if_due()
        return True, frame.copy()

    def peek_latest_frame(self) -> tuple[int, Any] | None:
        with self._condition:
            sequence = self._latest_sequence
            frame = self._latest_frame
        if sequence <= 0 or frame is None:
            return None
        return sequence, frame.copy()

    @property
    def last_frame_received_at_ms(self) -> int:
        with self._condition:
            return int(self._delivered_received_at_epoch_ms)

    @property
    def last_frame_observed_at_ms(self) -> int:
        with self._condition:
            return int(
                self._delivered_metadata.get(
                    "observed_at_ms", self._delivered_received_at_epoch_ms
                )
            )

    @property
    def last_frame_metadata(self) -> dict[str, Any]:
        with self._condition:
            return {
                key: value
                for key, value in self._delivered_metadata.items()
                if key != "observed_at_ms"
            }

    @property
    def last_frame_sequence(self) -> int:
        with self._condition:
            return int(self._delivered_sequence)

    def release(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._loop is not None and self._loop.is_running():
            wake = self._wake_event
            if wake is not None:
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(wake.set)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)

    def metrics_snapshot(self) -> dict[str, float | int]:
        now = time.monotonic()
        with self._condition:
            latest_age_ms = (
                max(0.0, (now - self._latest_received_at) * 1000.0)
                if self._latest_received_at > 0
                else -1.0
            )
            return {
                "source_frames": self._source_frames,
                "source_fps": self._rolling_source_fps,
                "consumer_dropped_frames": self._consumer_dropped_frames,
                "latest_frame_age_ms": latest_age_ms,
                "read_wait_ms": self._last_read_wait_ms,
                "decode_ms": self._last_conversion_ms,
                "average_decode_ms": self._conversion_total_ms
                / max(1, self._converted_frames),
            }

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[LIVEKIT_VIDEO] reader stopped source={self.label}: {exc}", flush=True)

    async def _run(self) -> None:
        try:
            from livekit import api, rtc
        except ImportError:
            print(
                "[LIVEKIT_VIDEO] disabled: install livekit==1.1.19 and livekit-api==1.2.1",
                flush=True,
            )
            return

        self._loop = asyncio.get_running_loop()
        retry_delay = 1.0
        while not self._stop.is_set():
            room = rtc.Room()
            wake = asyncio.Event()
            self._room = room
            self._wake_event = wake

            def start_track(track: Any, publication: Any, participant: Any) -> None:
                if not self._accept_track(track, publication, participant, rtc):
                    return
                sid = str(getattr(publication, "sid", "") or "")
                if (
                    sid
                    and sid == self._active_track_sid
                    and self._track_task is not None
                    and not self._track_task.done()
                ):
                    return
                previous = self._track_task
                if previous is not None and not previous.done():
                    previous.cancel()
                self._active_track_sid = sid
                task = asyncio.create_task(
                    self._consume_track(track, publication, participant, rtc)
                )
                self._track_task = task
                task.add_done_callback(self._track_finished)

            @room.on("track_subscribed")
            def on_track_subscribed(track: Any, publication: Any, participant: Any) -> None:
                start_track(track, publication, participant)

            @room.on("track_unsubscribed")
            def on_track_unsubscribed(track: Any, publication: Any, _participant: Any) -> None:
                sid = str(getattr(publication, "sid", "") or "")
                if sid and sid == self._active_track_sid:
                    task = self._track_task
                    if task is not None and not task.done():
                        task.cancel()
                    self._active_track_sid = ""

            @room.on("disconnected")
            def on_disconnected(_reason: Any) -> None:
                wake.set()

            try:
                token = (
                    api.AccessToken(self.api_key, self.api_secret)
                    .with_identity(self.receiver_identity)
                    .with_ttl(datetime.timedelta(hours=24))
                    .with_grants(
                        api.VideoGrants(
                            room_join=True,
                            room=self.room_name,
                            can_publish=False,
                            can_subscribe=True,
                        )
                    )
                    .to_jwt()
                )
                await room.connect(self.url, token)
                retry_delay = 1.0
                print(
                    f"[LIVEKIT_VIDEO] connected source={self.label} "
                    f"receiver={self.receiver_identity}",
                    flush=True,
                )
                # Auto-subscribe normally emits track_subscribed. Reconcile
                # already-present publications as a defensive SDK-version path.
                for participant in room.remote_participants.values():
                    for publication in participant.track_publications.values():
                        track = getattr(publication, "track", None)
                        if track is not None:
                            start_track(track, publication, participant)
                await wake.wait()
                if not self._stop.is_set():
                    raise RuntimeError("LiveKit room disconnected")
            except Exception as exc:
                if not self._stop.is_set():
                    print(
                        f"[LIVEKIT_VIDEO] disconnected source={self.label}: {exc}; "
                        f"retry={retry_delay:.1f}s",
                        flush=True,
                    )
            finally:
                task = self._track_task
                self._track_task = None
                self._active_track_sid = ""
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await task
                with suppress(Exception):
                    await room.disconnect()
                self._room = None
                self._wake_event = None
            if not self._stop.is_set():
                try:
                    await asyncio.wait_for(self._wait_for_stop(), timeout=retry_delay)
                except asyncio.TimeoutError:
                    pass
                retry_delay = min(10.0, retry_delay * 1.8)

    async def _wait_for_stop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(0.1)

    def _accept_track(self, track: Any, publication: Any, participant: Any, rtc: Any) -> bool:
        if str(getattr(participant, "identity", "") or "") != self.source_identity:
            return False
        # Track names are publisher-defined and can legitimately differ
        # (for example native-source vs anni-face). Identity owns the camera;
        # only the media kind is additionally checked.
        return getattr(track, "kind", None) == rtc.TrackKind.KIND_VIDEO

    async def _consume_track(
        self, track: Any, publication: Any, participant: Any, rtc: Any
    ) -> None:
        stream = rtc.VideoStream(
            track,
            capacity=1,
            format=rtc.VideoBufferType.RGB24,
        )
        print(
            f"[LIVEKIT_VIDEO] subscribed participant={participant.identity} "
            f"track={getattr(publication, 'name', '') or getattr(track, 'name', '')} "
            f"sid={getattr(publication, 'sid', '')} filter=participant_identity",
            flush=True,
        )
        try:
            async for event in stream:
                if self._stop.is_set():
                    break
                started = time.perf_counter()
                bgr = self._frame_to_bgr(event.frame)
                conversion_ms = (time.perf_counter() - started) * 1000.0
                self._store_frame(bgr, conversion_ms)
        finally:
            with suppress(asyncio.CancelledError, Exception):
                await stream.aclose()

    def _track_finished(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = None
        with suppress(Exception):
            error = task.exception()
        if error is not None and not self._stop.is_set():
            print(f"[LIVEKIT_VIDEO] track reader stopped: {error}", flush=True)
        wake = self._wake_event
        if wake is not None and not self._stop.is_set():
            wake.set()

    def _frame_to_bgr(self, frame: Any):
        width, height = int(frame.width), int(frame.height)
        data = np.frombuffer(frame.data, dtype=np.uint8)
        expected = width * height * 3
        if data.size != expected:
            raise ValueError(
                f"unexpected RGB24 buffer size: expected {expected}, received {data.size}"
            )
        rgb = data.reshape((height, width, 3))
        return self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)

    def _store_frame(self, frame: Any, conversion_ms: float) -> None:
        now = time.monotonic()
        received_at_ms = int(time.time() * 1000)
        with self._condition:
            self._latest_frame = frame
            self._latest_sequence += 1
            self._source_frames += 1
            self._latest_received_at = now
            self._latest_received_at_epoch_ms = received_at_ms
            self._latest_metadata = {
                "received_at_ms": received_at_ms,
                "observed_at_ms": received_at_ms,
                "clock_synchronized": False,
            }
            self._last_conversion_ms = float(conversion_ms)
            self._conversion_total_ms += float(conversion_ms)
            self._converted_frames += 1
            if self._fps_window_started <= 0:
                self._fps_window_started = now
                self._fps_window_frames = 0
            self._fps_window_frames += 1
            elapsed = now - self._fps_window_started
            if elapsed >= 1.0:
                self._rolling_source_fps = self._fps_window_frames / elapsed
                self._fps_window_started = now
                self._fps_window_frames = 0
            self._condition.notify_all()

    def _log_metrics_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_metrics_log_at < 5.0:
            return
        self._last_metrics_log_at = now
        metrics = self.metrics_snapshot()
        print(
            f"[VIDEO_METRICS] source={self.label} decoder={self.decoder_name} "
            f"source_fps={metrics['source_fps']:.1f} "
            f"read_wait_ms={metrics['read_wait_ms']:.1f} "
            f"latest_age_ms={metrics['latest_frame_age_ms']:.1f} "
            f"dropped_stale={metrics['consumer_dropped_frames']}",
            flush=True,
        )
