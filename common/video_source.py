from __future__ import annotations

import asyncio
import threading
import time
from contextlib import suppress
from typing import Any

import numpy as np

from .room_binary_protocol import unpack_video_frame


class WebSocketImageSource:
    """Decode room ``VIDEO_FRAME`` typed-binary messages into image frames."""

    def __init__(
        self,
        cv2_module: Any,
        url: str,
        width: int,
        height: int,
        fps: int,
        *,
        source_clock_offset_ms: int | None = None,
        max_frame_age_ms: int = 500,
        # Allow normal network jitter without reporting a missing frame to the
        # consumer.  The unified runtime can still override this per config.
        read_timeout_s: float = 1.0,
    ) -> None:
        self.cv2 = cv2_module
        self.url = str(url or "").strip()
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.source_clock_offset_ms = source_clock_offset_ms
        self.max_frame_age_ms = max(0, int(max_frame_age_ms))
        self.read_timeout_s = max(.01, float(read_timeout_s))
        self._incoming_metadata = None
        self._latest_metadata: dict = {}
        self._delivered_metadata: dict = {}
        self._source_sequences: dict[str, int] = {}
        self._loop = None
        self._websocket = None
        self.decoder_name = "websocket_typed_jpeg"
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest_image_bytes: bytes | None = None
        self._latest_sequence = 0
        self._delivered_sequence = 0
        self._decoded_cache_sequence = 0
        self._decoded_cache_frame = None
        self._source_frames = 0
        self._consumer_dropped_frames = 0
        self._latest_received_at = 0.0
        self._latest_received_at_epoch_ms = 0
        self._delivered_received_at_epoch_ms = 0
        self._first_frame_at = 0.0
        self._last_read_wait_ms = 0.0
        self._last_metrics_log_at = 0.0
        self._metrics_frame_count = 0
        self._metrics_last_frame_count = 0
        self._metrics_last_sample_at = 0.0
        self._warmup_until = 0.0
        self._rolling_source_fps = 0.0
        self._received_messages = 0
        self._decode_failures = 0
        self._decode_total_ms = 0.0
        self._decoded_frames = 0
        self._last_decode_ms = 0.0
        self._last_decode_error: str | None = None
        self._last_decode_failure_log_at = 0.0
        self._thread = threading.Thread(
            target=self._thread_main,
            name="websocket-image-frame",
            daemon=True,
        )
        self._thread.start()

    @property
    def label(self) -> str:
        return self.url

    def read(self):
        wait_started = time.monotonic()
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._latest_sequence > self._delivered_sequence
                    or self._stop.is_set()
                ),
                timeout=getattr(self, "read_timeout_s", 1.0),
            )
            self._last_read_wait_ms = (time.monotonic() - wait_started) * 1000.0
            if self._latest_sequence <= self._delivered_sequence:
                return False, None
            sequence_gap = self._latest_sequence - self._delivered_sequence
            if (
                self._delivered_sequence > 0
                and time.monotonic() >= self._warmup_until
                and sequence_gap > 1
            ):
                self._consumer_dropped_frames += sequence_gap - 1
            self._delivered_sequence = self._latest_sequence
            image_bytes = self._latest_image_bytes
            self._delivered_received_at_epoch_ms = (
                self._latest_received_at_epoch_ms
            )
            self._delivered_metadata = dict(getattr(self, "_latest_metadata", {}))
        if not image_bytes:
            return False, None
        frame = self._decode_sequence(self._delivered_sequence, image_bytes)
        if frame is None:
            self._log_decode_failure(image_bytes)
            return False, None
        self._log_metrics_if_due()
        return True, frame

    def peek_latest_frame(self) -> tuple[int, Any] | None:
        """Decode the newest received frame without advancing inference input."""

        with self._condition:
            sequence = int(self._latest_sequence)
            image_bytes = self._latest_image_bytes
        if sequence <= 0 or not image_bytes:
            return None
        frame = self._decode_sequence(sequence, image_bytes)
        if frame is None:
            self._log_decode_failure(image_bytes)
            return None
        return sequence, frame

    def _decode_sequence(self, sequence: int, image_bytes: bytes):
        with self._condition:
            if (
                getattr(self, "_decoded_cache_sequence", 0) == int(sequence)
                and getattr(self, "_decoded_cache_frame", None) is not None
            ):
                return self._decoded_cache_frame.copy()
        frame = self._decode_payload(image_bytes)
        if frame is None:
            return None
        with self._condition:
            if int(sequence) >= getattr(self, "_decoded_cache_sequence", 0):
                self._decoded_cache_sequence = int(sequence)
                self._decoded_cache_frame = frame
        return frame.copy()

    @property
    def last_frame_received_at_ms(self) -> int:
        """Epoch time when the frame returned by the latest read arrived."""

        with self._condition:
            return int(self._delivered_received_at_epoch_ms)

    @property
    def last_frame_metadata(self) -> dict:
        with self._condition:
            return {key: value for key, value in self._delivered_metadata.items() if key != "observed_at_ms"}

    @property
    def last_frame_observed_at_ms(self) -> int:
        with self._condition:
            return self._delivered_metadata.get("observed_at_ms", self._delivered_received_at_epoch_ms)

    @property
    def last_frame_sequence(self) -> int:
        """Receiver-owned id of the frame returned by the latest ``read``."""

        with self._condition:
            return int(self._delivered_sequence)

    def release(self) -> None:
        self._stop.set()
        if self._loop is not None and self._loop.is_running() and self._websocket is not None:
            websocket = self._websocket
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(lambda: asyncio.create_task(websocket.close()))
        with self._condition:
            self._condition.notify_all()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def metrics_snapshot(self) -> dict[str, float | int]:
        now = time.monotonic()
        sample_elapsed = now - self._metrics_last_sample_at
        if self._metrics_last_sample_at > 0 and sample_elapsed >= 1.0:
            sample_frames = (
                self._metrics_frame_count - self._metrics_last_frame_count
            )
            self._rolling_source_fps = sample_frames / sample_elapsed
            self._metrics_last_frame_count = self._metrics_frame_count
            self._metrics_last_sample_at = now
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
            "decode_ms": self._last_decode_ms,
            "average_decode_ms": self._decode_total_ms / max(1, self._decoded_frames),
        }

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            print(f"[WS_VIDEO] reader stopped source={self.label}: {exc}", flush=True)

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        try:
            from websockets.legacy.client import connect
        except ImportError:
            print("[WS_VIDEO] disabled: install websockets>=12,<16", flush=True)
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
                    max_queue=1,
                    max_size=8 * 1024 * 1024,
                ) as websocket:
                    self._websocket = websocket
                    retry_delay = 1.0
                    print(f"[WS_VIDEO] connected source={self.label}", flush=True)
                    async for message in websocket:
                        if self._stop.is_set():
                            break
                        self._received_messages += 1
                        self._last_decode_error = None
                        try:
                            image_bytes = self._extract_image_bytes(message)
                        except (TypeError, ValueError) as exc:
                            self._last_decode_error = str(exc)
                            image_bytes = None
                        if not image_bytes:
                            self._log_decode_failure(message)
                            continue
                        received_at_ms = int(time.time() * 1000)
                        try:
                            metadata = self._frame_metadata(self._incoming_metadata, received_at_ms)
                        except ValueError as exc:
                            self._last_decode_error = str(exc)
                            self._log_decode_failure(message)
                            continue
                        with self._condition:
                            # Keep only compressed bytes. Decoding happens for
                            # the frame actually consumed, so a 2K/30 source
                            # does not waste CPU decoding frames later dropped.
                            self._latest_image_bytes = image_bytes
                            self._latest_metadata = metadata
                            self._latest_sequence += 1
                            self._source_frames += 1
                            self._latest_received_at = time.monotonic()
                            self._latest_received_at_epoch_ms = received_at_ms
                            if self._first_frame_at <= 0:
                                self._first_frame_at = self._latest_received_at
                                self._warmup_until = self._latest_received_at + 1.0
                                self._metrics_last_sample_at = self._warmup_until
                                self._last_metrics_log_at = self._warmup_until
                            elif self._latest_received_at >= self._warmup_until:
                                self._metrics_frame_count += 1
                            self._condition.notify_all()
            except Exception as exc:
                if self._stop.is_set():
                    break
                print(
                    f"[WS_VIDEO] disconnected source={self.label}: {exc}; "
                    f"retry={retry_delay:.1f}s",
                    flush=True,
                )
                deadline = asyncio.get_running_loop().time() + retry_delay
                while not self._stop.is_set() and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(min(.2, max(0, deadline - asyncio.get_running_loop().time())))
                retry_delay = min(10.0, retry_delay * 1.8)
            finally:
                self._websocket = None

    def _decode_message(self, message: Any):
        self._last_decode_error = None
        try:
            image_bytes = self._extract_image_bytes(message)
        except (TypeError, ValueError) as exc:
            self._last_decode_error = str(exc)
            return None
        if not image_bytes:
            if isinstance(message, bytes):
                self._last_decode_error = "VIDEO_FRAME payload is empty"
            return None
        return self._decode_payload(image_bytes)

    def _decode_payload(self, image_bytes: bytes):
        started = time.perf_counter()
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = self.cv2.imdecode(array, self.cv2.IMREAD_COLOR)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._last_decode_ms = elapsed_ms
        if frame is None:
            self._last_decode_error = "VIDEO_FRAME payload is not a decodable image"
            return None
        if self.width > 0 and self.height > 0:
            frame_h, frame_w = frame.shape[:2]
            if frame_w != self.width or frame_h != self.height:
                frame = self.cv2.resize(frame, (self.width, self.height))
        self._decode_total_ms = getattr(self, "_decode_total_ms", 0.0) + elapsed_ms
        self._decoded_frames = getattr(self, "_decoded_frames", 0) + 1
        return frame

    def _extract_image_bytes(self, message: Any) -> bytes | None:
        if isinstance(message, bytes):
            image_bytes, self._incoming_metadata = unpack_video_frame(message)
            return image_bytes
        return None

    def _frame_metadata(self, metadata: dict | None, received_at_ms: int) -> dict:
        result = {"received_at_ms": received_at_ms, "observed_at_ms": received_at_ms,
                  "clock_synchronized": False}
        if metadata is None:
            return result
        session, sequence = metadata["session_id"], metadata["frame_id"]
        source_sequences = getattr(self, "_source_sequences", {})
        if sequence <= source_sequences.get(session, -1):
            raise ValueError("duplicate or out-of-order source frame")
        offset = getattr(self, "source_clock_offset_ms", None)
        if offset is not None:
            observed = metadata["captured_at_ms"] + int(offset)
            age = received_at_ms - observed
            if age < -100:
                raise ValueError("source frame is in the future; verify clock offset")
            if getattr(self, "max_frame_age_ms", 500) > 0 and age > self.max_frame_age_ms:
                raise ValueError("source frame expired before reception")
            result.update(observed_at_ms=min(received_at_ms, observed), clock_synchronized=True)
        result.update(source_captured_at_ms=metadata["captured_at_ms"],
                      source_session_id=session, source_frame_id=sequence)
        source_sequences[session] = sequence
        if len(source_sequences) > 64:
            source_sequences.pop(next(iter(source_sequences)))
        self._source_sequences = source_sequences
        return result

    def _log_decode_failure(self, message: Any) -> None:
        # WELCOME/PRESENCE/ACK are expected room-control messages, not frames.
        if isinstance(message, str):
            return
        self._decode_failures += 1
        now = time.monotonic()
        if now - self._last_decode_failure_log_at < 5.0:
            return
        self._last_decode_failure_log_at = now
        if isinstance(message, bytes):
            detail = f"bytes length={len(message)}"
        elif isinstance(message, str):
            preview = message[:80].replace("\r", " ").replace("\n", " ")
            detail = f"text length={len(message)} preview={preview!r}"
        else:
            detail = type(message).__name__
        if self._last_decode_error:
            detail = f"{detail} reason={self._last_decode_error!r}"
        print(
            f"[WS_VIDEO] received but not decoded source={self.label} "
            f"messages={self._received_messages} failures={self._decode_failures} "
            f"detail={detail}",
            flush=True,
        )

    def _log_metrics_if_due(self) -> None:
        now = time.monotonic()
        if self._first_frame_at <= 0 or now - self._first_frame_at < 1.0:
            return
        if now - self._last_metrics_log_at < 5.0:
            return
        self._last_metrics_log_at = now
        metrics = self.metrics_snapshot()
        print(
            f"[VIDEO_METRICS] source={self.label} "
            f"decoder={self.decoder_name} "
            f"source_fps={metrics['source_fps']:.1f} "
            f"read_wait_ms={metrics['read_wait_ms']:.1f} "
            f"latest_age_ms={metrics['latest_frame_age_ms']:.1f} "
            f"dropped_stale={metrics['consumer_dropped_frames']}",
            flush=True,
        )
