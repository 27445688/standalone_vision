"""Frame sources.  Each keeps only the newest frame; ``read`` returns a frame newer
than the last one returned, or ``None`` on timeout.

* ``LiveKitFrameSource`` subscribes to one participant's video.  Colour
  conversion happens in ``read`` so frames that are never read cost nothing.
* ``OpenCVFrameSource`` reads a local camera index or a video file, for
  same-machine deployment and offline replay.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import socket
import threading
import time
from contextlib import suppress
from typing import Any, Protocol

import numpy as np

from vision_service.types import Frame

logger = logging.getLogger(__name__)


class FrameSource(Protocol):
    def read(self, timeout_s: float) -> Frame | None: ...
    def peek(self) -> Frame | None: ...
    def metrics(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class _LatestSlot:
    """Thread-safe newest-item slot with a monotonically increasing sequence."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.item: Any = None
        self.sequence = 0
        self.received_at_ms = 0
        self.delivered = 0
        self.skipped = 0
        self.closed = False
        self._fps_started = time.monotonic()
        self._fps_frames = 0
        self.fps = 0.0

    def put(self, item: Any) -> None:
        with self.condition:
            self.item = item
            self.sequence += 1
            self.received_at_ms = int(time.time() * 1000)
            self._fps_frames += 1
            elapsed = time.monotonic() - self._fps_started
            if elapsed >= 1.0:
                self.fps = self._fps_frames / elapsed
                self._fps_started, self._fps_frames = time.monotonic(), 0
            self.condition.notify_all()

    def take(self, timeout_s: float) -> tuple[Any, int, int] | None:
        with self.condition:
            self.condition.wait_for(lambda: self.sequence > self.delivered or self.closed, timeout=timeout_s)
            if self.sequence <= self.delivered or self.item is None:
                return None
            if self.delivered:
                self.skipped += self.sequence - self.delivered - 1
            self.delivered = self.sequence
            return self.item, self.sequence, self.received_at_ms

    def peek(self) -> tuple[Any, int, int] | None:
        with self.condition:
            return None if self.item is None else (self.item, self.sequence, self.received_at_ms)

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def metrics(self) -> dict[str, Any]:
        with self.condition:
            age = int(time.time() * 1000) - self.received_at_ms if self.received_at_ms else None
            return {"source_fps": round(self.fps, 2), "frames": self.sequence, "skipped": self.skipped,
                    "latest_age_ms": age}


def rgb24_to_bgr(width: int, height: int, data: Any, cv2_module: Any) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    if array.size != width * height * 3:
        raise ValueError(f"unexpected RGB24 buffer: {array.size} bytes for {width}x{height}")
    return cv2_module.cvtColor(array.reshape((height, width, 3)), cv2_module.COLOR_RGB2BGR)


class LiveKitFrameSource:
    def __init__(self, cv2_module: Any, *, url: str, room: str, source_identity: str,
                 api_key: str, api_secret: str, receiver_identity: str = "") -> None:
        if not url.lower().startswith(("ws://", "wss://")):
            raise ValueError(f"LiveKit URL must start with ws:// or wss://: {url!r}")
        if not room or not source_identity:
            raise ValueError("LiveKit room and source identity are required")
        if not api_key or not api_secret:
            raise ValueError("LiveKit API key and secret are required")
        self.cv2 = cv2_module
        self.url, self.room_name, self.source_identity = url, room, source_identity
        self.api_key, self.api_secret = api_key, api_secret
        self.receiver_identity = receiver_identity or f"vision-{socket.gethostname()}-{os.getpid()}"
        self._slot = _LatestSlot()
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self.connected = False
        self._thread = threading.Thread(target=self._thread_main, name="livekit-frames", daemon=True)
        self._thread.start()

    # ----------------------------------------------------------- consumer
    def _to_frame(self, taken: tuple[Any, int, int] | None) -> Frame | None:
        if taken is None:
            return None
        (width, height, video_frame), sequence, received_at_ms = taken
        return Frame(sequence, received_at_ms, rgb24_to_bgr(width, height, video_frame.data, self.cv2))

    def read(self, timeout_s: float) -> Frame | None:
        return self._to_frame(self._slot.take(timeout_s))

    def peek(self) -> Frame | None:
        return self._to_frame(self._slot.peek())

    def metrics(self) -> dict[str, Any]:
        return {**self._slot.metrics(), "connected": self.connected, "kind": "livekit",
                "detail": f"{self.room_name}/{self.source_identity}"}

    def close(self) -> None:
        self._stop.set()
        self._slot.close()
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    # ----------------------------------------------------------- receiver
    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            logger.error("LiveKit reader stopped: %s", exc)

    def _token(self, api: Any) -> str:
        return (api.AccessToken(self.api_key, self.api_secret)
                .with_identity(self.receiver_identity)
                .with_ttl(datetime.timedelta(hours=24))
                .with_grants(api.VideoGrants(room_join=True, room=self.room_name,
                                             can_publish=False, can_subscribe=True))
                .to_jwt())

    async def _run(self) -> None:
        from livekit import api, rtc

        self._loop = asyncio.get_running_loop()
        backoff = 1.0
        while not self._stop.is_set():
            room = rtc.Room()
            wake = asyncio.Event()
            self._wake = wake
            reader: dict[str, Any] = {"task": None, "sid": ""}

            def start_track(track: Any, publication: Any, participant: Any) -> None:
                if (str(getattr(participant, "identity", "")) != self.source_identity
                        or getattr(track, "kind", None) != rtc.TrackKind.KIND_VIDEO):
                    return
                sid = str(getattr(publication, "sid", "") or "")
                task = reader["task"]
                if task is not None and not task.done():
                    if sid and sid == reader["sid"]:
                        return
                    task.cancel()
                reader["sid"] = sid
                reader["task"] = asyncio.create_task(self._consume(track, rtc))
                reader["task"].add_done_callback(lambda _task: wake.set())

            room.on("track_subscribed", start_track)
            room.on("disconnected", lambda *_args: wake.set())
            try:
                await room.connect(self.url, self._token(api))
                self.connected, backoff = True, 1.0
                logger.info("LiveKit connected %s/%s source=%s", self.url, self.room_name, self.source_identity)
                for participant in room.remote_participants.values():
                    for publication in participant.track_publications.values():
                        if getattr(publication, "track", None) is not None:
                            start_track(publication.track, publication, participant)
                await wake.wait()
            except Exception as exc:
                logger.warning("LiveKit disconnected: %s; retry in %.1fs", exc, backoff)
            finally:
                self.connected = False
                task = reader["task"]
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await task
                with suppress(Exception):
                    await room.disconnect()
            if self._stop.is_set():
                break
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wait_stop(), timeout=backoff)
            backoff = min(10.0, backoff * 1.8)

    async def _wait_stop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(0.1)

    async def _consume(self, track: Any, rtc: Any) -> None:
        stream = rtc.VideoStream(track, capacity=1, format=rtc.VideoBufferType.RGB24)
        try:
            async for event in stream:
                if self._stop.is_set():
                    break
                frame = event.frame
                # Keep the SDK frame (it owns the buffer); convert only when read.
                self._slot.put((int(frame.width), int(frame.height), frame))
        finally:
            with suppress(Exception):
                await stream.aclose()


class OpenCVFrameSource:
    """Local camera index or video file (looping), read on a background thread."""

    def __init__(self, cv2_module: Any, source: int | str, *, width: int = 0, height: int = 0,
                 fps: int = 0, loop_file: bool = True, directshow: bool = os.name == "nt") -> None:
        self.cv2 = cv2_module
        self.source = source
        self.loop_file = loop_file
        self.capture = self._open(source, directshow)
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        if isinstance(source, int):
            self._configure(width, height, fps, directshow)
            if directshow and self._fourcc() != "MJPG":
                # Some drivers answer the size/fps request with raw YUY2 (about 10 fps at 720p over
                # USB 2.0) and only switch to MJPEG when the format is set last.  MJPEG then runs at
                # the camera's own rate for that size (often 60); setting the fps again afterwards
                # would flip it back to YUY2, so the extra frames are simply dropped by the reader.
                self.capture.set(cv2_module.CAP_PROP_FOURCC, cv2_module.VideoWriter_fourcc(*"MJPG"))
            logger.info("camera %s opened: %.0fx%.0f@%.0f format=%s (source_fps in the perf log is what "
                        "the camera really delivers; ~10 at 720p usually means raw YUY2 over USB 2.0 or "
                        "long auto-exposure in dim light)", source,
                        self.capture.get(cv2_module.CAP_PROP_FRAME_WIDTH),
                        self.capture.get(cv2_module.CAP_PROP_FRAME_HEIGHT),
                        self.capture.get(cv2_module.CAP_PROP_FPS), self._fourcc() or "unknown")
        reported = float(self.capture.get(cv2_module.CAP_PROP_FPS) or 0)
        self._file_period = 1.0 / reported if not isinstance(source, int) and reported > 0 else 0.0
        self._slot = _LatestSlot()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="opencv-frames", daemon=True)
        self._thread.start()

    def _configure(self, width: int, height: int, fps: int, directshow: bool) -> None:
        cv2 = self.cv2
        if directshow:  # USB cameras give 720p/1080p at full rate only as MJPEG; DirectShow defaults to raw YUY2
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width and height:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.capture.set(cv2.CAP_PROP_FPS, fps)

    def _fourcc(self) -> str:
        code = int(self.capture.get(self.cv2.CAP_PROP_FOURCC) or 0)
        return "".join(chr((code >> 8 * shift) & 0xFF) for shift in range(4)).strip("\x00 ") if code > 0 else ""

    def _open(self, source: int | str, directshow: bool) -> Any:
        if isinstance(source, int) and directshow:
            capture = self.cv2.VideoCapture(source, self.cv2.CAP_DSHOW)
            if capture.isOpened():
                return capture
            capture.release()
        return self.cv2.VideoCapture(source)

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            ok, image = self.capture.read()
            if not ok or image is None:
                if self.loop_file and not isinstance(self.source, int):
                    self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue
            self._slot.put(image)
            if self._file_period:
                time.sleep(max(0.0, self._file_period - (time.monotonic() - started)))

    def read(self, timeout_s: float) -> Frame | None:
        taken = self._slot.take(timeout_s)
        return None if taken is None else Frame(taken[1], taken[2], taken[0])

    def peek(self) -> Frame | None:
        taken = self._slot.peek()
        return None if taken is None else Frame(taken[1], taken[2], taken[0])

    def metrics(self) -> dict[str, Any]:
        return {**self._slot.metrics(), "connected": True,
                "kind": "camera" if isinstance(self.source, int) else "file", "detail": str(self.source)}

    def close(self) -> None:
        self._stop.set()
        self._slot.close()
        self._thread.join(timeout=3)
        self.capture.release()
