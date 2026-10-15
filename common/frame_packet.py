"""One decoded source frame shared by every unified vision engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Immutable identity and capture time for one decoded video frame."""

    camera_id: str
    frame_id: int
    captured_at_ms: int
    frame: Any
    received_at_ms: int | None = None
    source_captured_at_ms: int | None = None
    source_session_id: str | None = None
    source_frame_id: int | None = None
    clock_synchronized: bool = False

    @property
    def width(self) -> int:
        return int(self.frame.shape[1])

    @property
    def height(self) -> int:
        return int(self.frame.shape[0])


class SharedFrameCache:
    """One source frame with lazily-created, shared inference views."""

    def __init__(self, source: FramePacket, cv2_module: Any) -> None:
        self.source = source
        self.cv2 = cv2_module
        self._packets: dict[tuple[int, int], FramePacket] = {}
        self.resize_ms = 0.0
        self.cache_hits = 0

    def fit(self, max_width: int, max_height: int) -> FramePacket:
        """Fit without padding or distortion; normalized coordinates persist."""

        width, height = self.source.width, self.source.height
        limit_width, limit_height = max(1, int(max_width)), max(1, int(max_height))
        scale = min(1.0, limit_width / width, limit_height / height)
        target = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        if target == (width, height):
            return self.source
        cached = self._packets.get(target)
        if cached is not None:
            self.cache_hits += 1
            return cached
        started = time.perf_counter()
        frame = self.cv2.resize(
            self.source.frame,
            target,
            interpolation=getattr(self.cv2, "INTER_AREA", 3),
        )
        self.resize_ms += (time.perf_counter() - started) * 1000.0
        packet = replace(self.source, frame=frame)
        self._packets[target] = packet
        return packet
