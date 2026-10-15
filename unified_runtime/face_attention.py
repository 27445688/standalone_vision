"""Select the largest current face box for the compact room output.

InteractionContext controls whether faces may be published. This selector
ranks only live pixel boxes; identity, commands, dialogue, motion and elapsed
attention time never change their order.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(slots=True)
class FaceAttentionDecision:
    track: dict[str, Any] | None
    selected_by: str | None
    reason: str


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class FaceAttentionSelector:
    """Largest integer source bbox wins, retaining current only on exact ties."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, rng: Any = None) -> None:
        values = dict(config or {})
        self.enabled = bool(values.get("enabled", True))
        # Used only when an observation has a capture time but no explicit TTL.
        age = _finite_number(values.get("coordinate_max_age_ms"))
        self.coordinate_max_age_ms = max(100, int(age)) if age is not None else 350
        self._paused = False
        self._current_key: str | None = None
        self._current_track_id: Any = None
        self.last_decision = FaceAttentionDecision(None, None, "initializing")

    @property
    def current_track_id(self) -> Any:
        return self._current_track_id

    def prepare_command(self, command: Mapping[str, Any]) -> dict[str, Any]:
        # The engine still validates command names/IDs. They are not gaze ranks.
        return dict(command)

    def apply_command(self, command: Mapping[str, Any], *, accepted: bool = True,
                      at_ms: int | None = None) -> None:
        if not accepted:
            return
        action = str(command.get("action") or "").strip().lower()
        target = str(command.get("target") or "").strip().lower()
        if action == "clear_tracking" and target in {"", "face", "visual", "all"}:
            self._paused = True
            self._none("face_attention_paused")
        elif action in {"track_face", "track_visual"} and target in {"", "face", "visual", "all"}:
            self._paused = False

    def note_asr(self, payload: Mapping[str, Any], *, at_ms: int | None = None) -> None:
        # ASR may update the interaction owner, but cannot select a smaller face.
        pass

    def finish_task(self) -> None:
        self._paused = False

    def _none(self, reason: str) -> FaceAttentionDecision:
        self._current_key = None
        self._current_track_id = None
        self.last_decision = FaceAttentionDecision(None, None, reason)
        return self.last_decision

    def _is_fresh(self, observation: Mapping[str, Any], now: int) -> bool:
        captured = _finite_number(observation.get("captured_at_ms"))
        if captured is not None and now < captured:
            return False
        expiry = _finite_number(observation.get("expires_at_ms"))
        if observation.get("expires_at_ms") is not None:
            return expiry is not None and now < expiry
        if captured is not None:
            ttl = _finite_number(observation.get("ttl_ms"))
            return now < captured + (ttl if ttl is not None else self.coordinate_max_age_ms)
        # Legacy in-memory callers without clock metadata still supply fresh/state.
        return True

    @staticmethod
    def _pixel_box(track: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
        if not track.get("fresh", True) or str(track.get("state") or "tracked").lower() != "tracked":
            return None
        box = track.get("bbox")
        if not isinstance(box, Mapping):
            return None
        coordinates = [_finite_number(box.get(key)) for key in ("x1", "y1", "x2", "y2")]
        if any(value is None for value in coordinates):
            return None
        # Match output_projection's int(round(float(coordinate))) exactly.
        x1, y1, x2, y2 = (int(round(value)) for value in coordinates)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _track_key(track: Mapping[str, Any], box: tuple[int, int, int, int]) -> str:
        track_id = track.get("track_id")
        return f"track:{track_id}" if track_id is not None else f"bbox:{box}"

    @staticmethod
    def _source_dimensions(perception: Mapping[str, Any]) -> tuple[int, int] | None:
        dimensions = (
            (perception.get("frame_width"), perception.get("frame_height"))
            if "frame_width" in perception or "frame_height" in perception
            else perception.get("frame_size")
        )
        if not isinstance(dimensions, (list, tuple)) or len(dimensions) != 2:
            return None
        if any(isinstance(value, bool) for value in dimensions):
            return None
        numbers = [_finite_number(value) for value in dimensions]
        if any(value is None or value <= 0 or not value.is_integer() for value in numbers):
            return None
        return int(numbers[0]), int(numbers[1])

    def select(self, perception: Mapping[str, Any], *, camera_motion: Any = None,
               at_ms: int | None = None) -> FaceAttentionDecision:
        now = int(time.time() * 1000) if at_ms is None else int(at_ms)
        if not self.enabled:
            return self._none("face_attention_disabled")
        if self._paused:
            return self._none("face_attention_paused")
        if not self._is_fresh(perception, now):
            return self._none("face_observation_expired")
        source_size = self._source_dimensions(perception)
        if source_size is None and any(key in perception for key in ("frame_width", "frame_height", "frame_size")):
            return self._none("invalid_source_dimensions")
        tracks = perception.get("tracks")
        candidates = []
        for track in tracks if isinstance(tracks, list) else []:
            if not isinstance(track, Mapping) or not self._is_fresh(track, now):
                continue
            box = self._pixel_box(track)
            if box is not None:
                if source_size is not None and (box[2] > source_size[0] or box[3] > source_size[1]):
                    continue
                area = (box[2] - box[0]) * (box[3] - box[1])
                candidates.append((area, self._track_key(track, box), box, track))
        if not candidates:
            return self._none("no_live_face")
        largest_area = max(item[0] for item in candidates)
        largest = [item for item in candidates if item[0] == largest_area]
        current = next((item for item in largest if item[1] == self._current_key), None)
        chosen = current or min(largest, key=lambda item: (item[1], item[2]))
        track = dict(chosen[3])
        self._current_key = chosen[1]
        self._current_track_id = track.get("track_id")
        reason = "equal_area_current" if current is not None and len(largest) > 1 else "largest_bbox"
        self.last_decision = FaceAttentionDecision(track, "largest_face", reason)
        return self.last_decision
