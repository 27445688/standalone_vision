"""Pure attention policies used by the room-facing gaze arbiter.

This module deliberately has no room, model, OpenCV, or actuator dependency so
target selection and loss lifecycle can be tested with deterministic inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


def _config_bool(values: Mapping[str, Any], key: str, default: bool) -> bool:
    value = values.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"attention.{key} must be JSON true or false")
    return value


def _config_int(values: Mapping[str, Any], key: str, default: int, minimum: int) -> int:
    value = values.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"attention.{key} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"attention.{key} must be an integer") from exc
    if parsed < minimum:
        raise ValueError(f"attention.{key} must be >= {minimum}")
    return parsed


def _config_float(
    values: Mapping[str, Any],
    key: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = values.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"attention.{key} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"attention.{key} must be a number") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(
            f"attention.{key} must be between {minimum} and {maximum}"
        )
    return parsed


@dataclass(frozen=True)
class AttentionPolicyConfig:
    """Behavior knobs with legacy-safe direct-construction defaults.

    ``AttentionGazeArbiter()`` uses these defaults, which preserve the old
    command-only behavior.  The executable entrypoint calls
    :meth:`from_product_config`, whose defaults enable ambient face attention.
    """

    ambient_face_enabled: bool = False
    ambient_face_stable_ms: int = 0
    ambient_face_stable_frames: int = 1
    ambient_face_target_hold_ms: int = 0
    ambient_face_switch_margin: float = 0.0
    ambient_face_switch_confirm_frames: int = 1
    ambient_face_memory_ms: int = 2_500
    lost_hold_ms: int = 0
    target_reacquire_memory_ms: int = 0
    execution_coordinate_max_age_ms: int = 0

    @classmethod
    def from_product_config(
        cls,
        values: Mapping[str, Any] | None,
    ) -> "AttentionPolicyConfig":
        payload = values or {}
        if not isinstance(payload, Mapping):
            raise ValueError("attention must be a JSON object")
        return cls(
            ambient_face_enabled=_config_bool(
                payload, "ambient_face_enabled", True
            ),
            ambient_face_stable_ms=_config_int(
                payload, "ambient_face_stable_ms", 500, 0
            ),
            ambient_face_stable_frames=_config_int(
                payload, "ambient_face_stable_frames", 3, 1
            ),
            ambient_face_target_hold_ms=_config_int(
                payload, "ambient_face_target_hold_ms", 1_200, 0
            ),
            ambient_face_switch_margin=_config_float(
                payload, "ambient_face_switch_margin", 0.15, 0.0, 1.0
            ),
            ambient_face_switch_confirm_frames=_config_int(
                payload, "ambient_face_switch_confirm_frames", 5, 1
            ),
            ambient_face_memory_ms=_config_int(
                payload, "ambient_face_memory_ms", 2_500, 100
            ),
            lost_hold_ms=_config_int(payload, "lost_hold_ms", 600, 0),
            target_reacquire_memory_ms=_config_int(
                payload, "target_reacquire_memory_ms", 2_500, 0
            ),
            execution_coordinate_max_age_ms=_config_int(
                payload, "execution_coordinate_max_age_ms", 350, 0
            ),
        )


@dataclass(frozen=True)
class AttentionCandidate:
    key: str
    score: float
    observation_token: str | int | None = None


@dataclass(frozen=True)
class AttentionDecision:
    key: str | None
    selected_by: str | None
    reason: str


class AmbientFacePolicy:
    """Choose a stable face without allowing small score changes to steal it."""

    def __init__(self, config: AttentionPolicyConfig) -> None:
        self.enabled = bool(config.ambient_face_enabled)
        self.stable_ms = max(0, int(config.ambient_face_stable_ms))
        self.stable_frames = max(1, int(config.ambient_face_stable_frames))
        self.target_hold_ms = max(0, int(config.ambient_face_target_hold_ms))
        self.switch_margin = max(0.0, float(config.ambient_face_switch_margin))
        self.switch_confirm_frames = max(
            1, int(config.ambient_face_switch_confirm_frames)
        )
        self.memory_ms = max(100, int(config.ambient_face_memory_ms))
        self._paused = False
        self._first_seen_ms: dict[str, int] = {}
        self._last_seen_ms: dict[str, int] = {}
        self._last_observation_token: dict[str, str | int | tuple[str, int]] = {}
        self._stable_observation_frames: dict[str, int] = {}
        self._challenger_key: str | None = None
        self._challenger_frames = 0
        self._challenger_last_token: str | int | tuple[str, int] | None = None

    @property
    def active(self) -> bool:
        return self.enabled and not self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def _reset_challenger(self) -> None:
        self._challenger_key = None
        self._challenger_frames = 0
        self._challenger_last_token = None

    def choose(
        self,
        candidates: Sequence[AttentionCandidate],
        *,
        current_key: str | None,
        current_since_ms: int,
        at_ms: int,
    ) -> AttentionDecision:
        now = int(at_ms)
        present_keys = {candidate.key for candidate in candidates}
        for key in list(self._first_seen_ms):
            if key not in present_keys:
                # Initial eligibility requires consecutive visible
                # observations.  Long-term identity memory is retained in
                # ``_last_seen_ms`` and in the arbiter's reacquisition state.
                self._first_seen_ms.pop(key, None)
                self._last_observation_token.pop(key, None)
                self._stable_observation_frames.pop(key, None)
        for candidate in candidates:
            previous_seen = self._last_seen_ms.get(candidate.key)
            if previous_seen is None or now - previous_seen > self.memory_ms:
                self._first_seen_ms[candidate.key] = now
                self._last_observation_token.pop(candidate.key, None)
                self._stable_observation_frames[candidate.key] = 0
            else:
                self._first_seen_ms.setdefault(candidate.key, now)
            self._last_seen_ms[candidate.key] = now
            observation_token: str | int | tuple[str, int] = (
                candidate.observation_token
                if candidate.observation_token is not None
                else ("policy_tick", now)
            )
            if self._last_observation_token.get(candidate.key) != observation_token:
                self._last_observation_token[candidate.key] = observation_token
                self._stable_observation_frames[candidate.key] = (
                    self._stable_observation_frames.get(candidate.key, 0) + 1
                )
        stale = [
            key
            for key, last_seen in self._last_seen_ms.items()
            if now - last_seen > self.memory_ms
        ]
        for key in stale:
            self._last_seen_ms.pop(key, None)
            self._first_seen_ms.pop(key, None)
            self._last_observation_token.pop(key, None)
            self._stable_observation_frames.pop(key, None)

        if not self.active:
            self._reset_challenger()
            return AttentionDecision(None, None, "ambient_face_paused")

        by_key = {candidate.key: candidate for candidate in candidates}
        eligible = [
            candidate
            for candidate in candidates
            if (
                now - self._first_seen_ms.get(candidate.key, now) >= self.stable_ms
                and self._stable_observation_frames.get(candidate.key, 0)
                >= self.stable_frames
            )
            or candidate.key == current_key
        ]
        if not eligible:
            self._reset_challenger()
            reason = "ambient_face_acquiring" if candidates else "no_face_visible"
            return AttentionDecision(None, None, reason)

        eligible.sort(key=lambda item: item.score, reverse=True)
        best = eligible[0]
        current = by_key.get(current_key or "")
        if current is None or current not in eligible:
            self._reset_challenger()
            reason = (
                "single_stable_face"
                if len(eligible) == 1
                else "best_stable_face"
            )
            return AttentionDecision(best.key, "ambient_face", reason)
        if best.key == current.key:
            self._reset_challenger()
            return AttentionDecision(
                current.key,
                "ambient_face",
                "ambient_face_continuity",
            )

        held_for = now - int(current_since_ms)
        if held_for < self.target_hold_ms:
            self._reset_challenger()
            return AttentionDecision(
                current.key,
                "ambient_face",
                "ambient_face_minimum_hold",
            )
        if best.score < current.score + self.switch_margin:
            self._reset_challenger()
            return AttentionDecision(
                current.key,
                "ambient_face",
                "ambient_face_switch_margin",
            )
        challenger_token: str | int | tuple[str, int] = (
            best.observation_token
            if best.observation_token is not None
            else ("policy_tick", now)
        )
        if self._challenger_key != best.key:
            self._challenger_key = best.key
            self._challenger_frames = 0
            self._challenger_last_token = None
        if self._challenger_last_token != challenger_token:
            self._challenger_frames += 1
            self._challenger_last_token = challenger_token
        if self._challenger_frames < self.switch_confirm_frames:
            return AttentionDecision(
                current.key,
                "ambient_face",
                "ambient_face_switch_confirming",
            )
        self._reset_challenger()
        return AttentionDecision(best.key, "ambient_face", "stronger_stable_face")


class LossHoldPolicy:
    """Represent a short target-loss hold without retaining any coordinate."""

    def __init__(self, hold_ms: int) -> None:
        self.hold_ms = max(0, int(hold_ms))
        self.target_key: str | None = None
        self.lost_at_ms: int | None = None

    def mark_lost(self, target_key: str, at_ms: int) -> None:
        if self.target_key != target_key or self.lost_at_ms is None:
            self.target_key = target_key
            self.lost_at_ms = int(at_ms)

    def clear(self) -> None:
        self.target_key = None
        self.lost_at_ms = None

    def status(self, at_ms: int) -> str | None:
        if self.target_key is None or self.lost_at_ms is None:
            return None
        if int(at_ms) - self.lost_at_ms < self.hold_ms:
            return "hold"
        return "expired"

    def remaining_ms(self, at_ms: int) -> int:
        if self.lost_at_ms is None:
            return 0
        return max(0, self.hold_ms - (int(at_ms) - self.lost_at_ms))

    def age_ms(self, at_ms: int) -> int:
        if self.lost_at_ms is None:
            return 0
        return max(0, int(at_ms) - self.lost_at_ms)
