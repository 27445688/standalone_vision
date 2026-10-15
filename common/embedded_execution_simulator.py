"""Reference consumer for the embedded ``vision.execution`` contract.

The simulator deliberately performs no servo mapping.  It validates the
state/coordinate boundary the embedded controller must enforce and drops
expired messages before exposing an actionable decision.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:  # pragma: no cover - direct Windows script mode
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from common.room_message_subscriber import RoomMessageSubscriber
    from common.vision_protocol import EXECUTION_MESSAGE_TYPE, is_execution_message, now_ms
else:
    from .room_message_subscriber import RoomMessageSubscriber
    from .vision_protocol import EXECUTION_MESSAGE_TYPE, is_execution_message, now_ms


_LIFECYCLE_STATES = frozenset({"tracking", "hold", "lost", "idle"})
_GESTURE_PHASES = frozenset({"start", "active", "stop"})


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _text(value: Any) -> str:
    return str(value or "").strip()


def _center(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        x = float(value.get("x"))
        y = float(value.get("y"))
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return (x, y)


def _unit_ratio(value: Any) -> float | None:
    try:
        ratio = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        return None
    return ratio


def _ray(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    origin = _center(value.get("origin"))
    direction = value.get("direction")
    if origin is None or not isinstance(direction, Mapping):
        return None
    try:
        direction_x = float(direction.get("x"))
        direction_y = float(direction.get("y"))
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(direction_x) and math.isfinite(direction_y)):
        return None
    if math.hypot(direction_x, direction_y) <= 1e-8:
        return None
    result = dict(value)
    result["origin"] = {"x": origin[0], "y": origin[1]}
    result["direction"] = {"x": direction_x, "y": direction_y}
    return result


@dataclass(frozen=True)
class ExecutionDecision:
    """One validated controller-facing decision."""

    accepted: bool
    state: str
    reason: str
    received_at_ms: int
    expires_at_ms: int | None
    request_id: str | None = None
    camera_id: str | None = None
    attention_epoch: int | None = None
    target_kind: str | None = None
    target_id: str | int | None = None
    track_id: str | int | None = None
    observation_frame_id: str | int | None = None
    center_norm: tuple[float, float] | None = None
    command: str | None = None
    phase: str | None = None
    finger: str | None = None
    tip_norm: tuple[float, float] | None = None
    hand_area_ratio: float | None = None
    hand_width_ratio: float | None = None
    hand_height_ratio: float | None = None
    active_finger_length_ratio: float | None = None
    ray: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmbeddedExecutionConsumer:
    """Validate and retain only a currently usable execution decision."""

    def __init__(self) -> None:
        self._active: ExecutionDecision | None = None
        self.accepted_messages = 0
        self.rejected_messages = 0
        self.expired_messages = 0

    def _reject(
        self,
        state: str,
        reason: str,
        received_at_ms: int,
        expires_at_ms: int | None = None,
    ) -> ExecutionDecision:
        self.rejected_messages += 1
        return ExecutionDecision(
            accepted=False,
            state=state,
            reason=reason,
            received_at_ms=received_at_ms,
            expires_at_ms=expires_at_ms,
        )

    def consume(
        self,
        payload: Mapping[str, Any],
        *,
        at_ms: int | None = None,
    ) -> ExecutionDecision:
        """Validate one room message and expose it only while unexpired."""

        received_at = now_ms() if at_ms is None else int(at_ms)
        state = _text(payload.get("state")).lower()
        if not is_execution_message(payload):
            return self._reject(state, "not_vision_execution", received_at)

        # A vision.execution message is authoritative by arrival order.  Once
        # the newest cloud visual decision is observed, an older decision must
        # not remain usable if the new message is malformed, unsupported, or
        # stale. Servo mapping is intentionally outside this simulator.
        self._active = None

        timestamp = _strict_int(payload.get("timestamp_ms"))
        expires_at = _strict_int(payload.get("expires_at_ms"))
        ttl_ms = _strict_int(payload.get("ttl_ms"))
        if timestamp is None or expires_at is None or ttl_ms is None:
            return self._reject(state, "missing_expiry_contract", received_at, expires_at)
        if ttl_ms < 0 or timestamp + ttl_ms != expires_at:
            return self._reject(state, "invalid_expiry_contract", received_at, expires_at)
        if received_at >= expires_at:
            self.expired_messages += 1
            return self._reject(state, "expired", received_at, expires_at)

        target_kind = _text(payload.get("target_kind")) or None
        target_id = payload.get("target_id")
        track_id = payload.get("track_id")
        if track_id is None:
            # Backward compatibility for current producers, which expose the
            # runtime track identifier through target_id.
            track_id = target_id
        request_id = _text(payload.get("request_id")) or None
        camera_id = _text(payload.get("camera_id")) or None
        attention_epoch = _strict_int(payload.get("attention_epoch"))
        observation_frame_id = payload.get("observation_frame_id")
        center = _center(payload.get("center_norm"))
        has_any_coordinate = any(
            payload.get(key) is not None
            for key in ("bbox_norm", "center_norm", "observed_center_norm")
        )

        if state == "tracking":
            if target_kind is None or target_id is None:
                return self._reject(state, "tracking_target_missing", received_at, expires_at)
            if center is None:
                return self._reject(state, "tracking_coordinate_missing", received_at, expires_at)
            decision = ExecutionDecision(
                accepted=True,
                state=state,
                reason="tracking_coordinate",
                received_at_ms=received_at,
                expires_at_ms=expires_at,
                request_id=request_id,
                camera_id=camera_id,
                attention_epoch=attention_epoch,
                target_kind=target_kind,
                target_id=target_id,
                track_id=track_id,
                observation_frame_id=observation_frame_id,
                center_norm=center,
            )
        elif state in _LIFECYCLE_STATES:
            if has_any_coordinate:
                return self._reject(state, "lifecycle_coordinate_forbidden", received_at, expires_at)
            decision = ExecutionDecision(
                accepted=True,
                state=state,
                reason=f"{state}_lifecycle",
                received_at_ms=received_at,
                expires_at_ms=expires_at,
                request_id=request_id,
                camera_id=camera_id,
                attention_epoch=attention_epoch,
                target_kind=target_kind,
                target_id=target_id,
                track_id=track_id,
                observation_frame_id=observation_frame_id,
            )
        elif state == "command":
            mode = _text(payload.get("execution_mode")).lower()
            command = _text(payload.get("command"))
            phase = _text(payload.get("phase")).lower()
            if mode != "gesture_command" or not command or phase not in _GESTURE_PHASES:
                return self._reject(state, "invalid_gesture_command", received_at, expires_at)
            gesture_active = phase in {"start", "active"}
            ray = _ray(payload.get("ray")) if gesture_active else None
            tip_norm = _center(payload.get("tip_norm")) if gesture_active else None
            if tip_norm is None and ray is not None:
                origin = ray["origin"]
                tip_norm = (float(origin["x"]), float(origin["y"]))
            decision = ExecutionDecision(
                accepted=True,
                state=state,
                reason="gesture_command",
                received_at_ms=received_at,
                expires_at_ms=expires_at,
                request_id=request_id,
                camera_id=camera_id,
                attention_epoch=attention_epoch,
                target_kind=target_kind,
                target_id=target_id,
                track_id=track_id,
                observation_frame_id=observation_frame_id,
                command=command,
                phase=phase,
                finger=_text(payload.get("finger")) or None if gesture_active else None,
                tip_norm=tip_norm,
                hand_area_ratio=(
                    _unit_ratio(payload.get("hand_area_ratio"))
                    if gesture_active
                    else None
                ),
                hand_width_ratio=(
                    _unit_ratio(payload.get("hand_width_ratio"))
                    if gesture_active
                    else None
                ),
                hand_height_ratio=(
                    _unit_ratio(payload.get("hand_height_ratio"))
                    if gesture_active
                    else None
                ),
                active_finger_length_ratio=(
                    _unit_ratio(payload.get("active_finger_length_ratio"))
                    if gesture_active
                    else None
                ),
                ray=ray,
            )
        else:
            return self._reject(state, "unsupported_state", received_at, expires_at)

        self._active = decision
        self.accepted_messages += 1
        return decision

    def current(self, *, at_ms: int | None = None) -> ExecutionDecision | None:
        """Return the active decision, clearing it at its expiry boundary."""

        decision = self._active
        if decision is None:
            return None
        current_ms = now_ms() if at_ms is None else int(at_ms)
        if decision.expires_at_ms is None or current_ms >= decision.expires_at_ms:
            self._active = None
            self.expired_messages += 1
            return None
        return decision


def take_latest_execution(
    first: Mapping[str, Any],
    pending: queue.Queue[dict[str, Any]],
) -> dict[str, Any] | None:
    """Coalesce one available room batch to its newest execution message."""

    latest = dict(first) if is_execution_message(first) else None
    while True:
        try:
            candidate = pending.get_nowait()
        except queue.Empty:
            return latest
        if is_execution_message(candidate):
            latest = candidate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate vision.execution exactly as an embedded consumer should"
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("ROOM_OUTPUT_URL")
        or "ws://192.168.1.19:8090/robot/room/reb_visualdata",
        help="reb_visualdata WebSocket URL",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    messages: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    subscriber = RoomMessageSubscriber(
        args.url,
        messages,
        source="embedded-execution-simulator",
        latest_only=True,
        message_filter=is_execution_message,
        max_size=2 * 1024 * 1024,
    )
    consumer = EmbeddedExecutionConsumer()
    subscriber.start()
    print(f"[EMBEDDED_SIM] listening type={EXECUTION_MESSAGE_TYPE} url={args.url}", flush=True)
    try:
        while True:
            try:
                payload = messages.get(timeout=0.2)
            except queue.Empty:
                consumer.current()
                continue
            payload = take_latest_execution(payload, messages)
            if payload is None:
                continue
            decision = consumer.consume(payload)
            print(
                "[EMBEDDED_SIM] "
                + json.dumps(decision.to_dict(), ensure_ascii=False, separators=(",", ":")),
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        subscriber.close()


if __name__ == "__main__":
    main()
