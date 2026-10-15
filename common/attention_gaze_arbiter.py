"""Single-owner cloud visual-decision service.

Face, object, and gesture runtimes may publish perception independently.  This
process chooses at most one current target and emits a compact
``vision.execution`` decision for the embedded controller.  That protocol
name does not make this process a servo/PWM controller; the embedded side owns
physical actuation.  The arbiter is model-agnostic and can be started or tested
without either runtime process.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # pragma: no cover - direct Windows script mode
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from common.room_event_publisher import RoomEventPublisher
    from common.room_message_subscriber import RoomMessageSubscriber
    from common.attention_policy import (
        AmbientFacePolicy,
        AttentionCandidate,
        AttentionPolicyConfig,
        LossHoldPolicy,
    )
    from common.shared_config import (
        SharedConfigError,
        load_shared_config,
        read_path,
    )
    from gesture_runtime.action_fuser import MultiCameraGestureFuser
    from common.vision_protocol import (
        EXECUTION_MESSAGE_TYPE,
        PERCEPTION_MESSAGE_TYPE,
        CommandDeduper,
        SOURCE_PRIORITIES,
        TrackingPriorityGate,
        command_is_expired,
        make_execution_target,
        normalize_command,
        now_ms,
    )
else:
    from .room_event_publisher import RoomEventPublisher
    from .room_message_subscriber import RoomMessageSubscriber
    from .attention_policy import (
        AmbientFacePolicy,
        AttentionCandidate,
        AttentionPolicyConfig,
        LossHoldPolicy,
    )
    from .shared_config import (
        SharedConfigError,
        load_shared_config,
        read_path,
    )
    from gesture_runtime.action_fuser import MultiCameraGestureFuser
    from .vision_protocol import (
        EXECUTION_MESSAGE_TYPE,
        PERCEPTION_MESSAGE_TYPE,
        CommandDeduper,
        SOURCE_PRIORITIES,
        TrackingPriorityGate,
        command_is_expired,
        make_execution_target,
        normalize_command,
        now_ms,
    )


DEFAULT_ATTENTION_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "attention_runtime" / "config.json"
)


def load_attention_runtime_config(
    path: Path,
) -> tuple[bool, AttentionPolicyConfig]:
    payload = load_shared_config(path)
    enabled = read_path(payload, "enabled")
    if type(enabled) is not bool:
        raise SharedConfigError(
            "attention config value enabled must be JSON true or false"
        )
    policy = read_path(payload, "policy")
    if not isinstance(policy, dict):
        raise SharedConfigError("attention config value policy must be a JSON object")
    return enabled, AttentionPolicyConfig.from_product_config(policy)


def _default_url(path: str) -> str:
    host = os.environ.get("ROOM_SERVER_HOST", "192.168.1.19")
    port = os.environ.get("ROOM_SERVER_WS_PORT", "8090")
    return f"ws://{host}:{port}/robot/room/{path}"


def _number(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _text(value: Any) -> str:
    return str(value or "").strip()


def _as_norm(value: Any, *, width: float | None = None, height: float | None = None) -> float | None:
    number = _number(value)
    if number is None:
        return None
    if number > 1.0:
        denominator = width if width and width > 0 else height
        if denominator and denominator > 0:
            number /= denominator
    return max(0.0, min(1.0, number))


def _bbox_norm(candidate: dict[str, Any], frame_width: float | None, frame_height: float | None) -> list[float] | None:
    raw = candidate.get("bbox_norm")
    if raw is None:
        raw = candidate.get("bbox")
    if isinstance(raw, dict):
        if all(raw.get(key) is not None for key in ("x1", "y1", "x2", "y2")):
            values = [raw.get("x1"), raw.get("y1"), raw.get("x2"), raw.get("y2")]
        elif all(raw.get(key) is not None for key in ("x", "y", "width", "height")):
            x = _number(raw.get("x"))
            y = _number(raw.get("y"))
            width = _number(raw.get("width"))
            height = _number(raw.get("height"))
            values = [x, y, (x or 0.0) + (width or 0.0), (y or 0.0) + (height or 0.0)]
        else:
            values = []
    elif isinstance(raw, (list, tuple)) and len(raw) >= 4:
        values = list(raw[:4])
    else:
        values = []
    if len(values) != 4:
        center = candidate.get("center_norm") or candidate.get("center")
        if isinstance(center, dict):
            cx = _as_norm(center.get("x"), width=frame_width, height=frame_height)
            cy = _as_norm(center.get("y"), width=frame_height, height=frame_width)
            if cx is not None and cy is not None:
                return [cx, cy, cx, cy]
        return None
    result: list[float] = []
    for index, value in enumerate(values):
        denominator = frame_width if index % 2 == 0 else frame_height
        number = _number(value)
        if number is None:
            return None
        if number > 1.0 and denominator and denominator > 0:
            number /= denominator
        result.append(max(0.0, min(1.0, number)))
    return result


def _candidate_center(candidate: dict[str, Any], bbox: list[float] | None) -> tuple[float, float] | None:
    center = candidate.get("center_norm") or candidate.get("center")
    if isinstance(center, dict):
        cx = _number(center.get("x"))
        cy = _number(center.get("y"))
        if cx is not None and cy is not None:
            # A caller that supplied pixel centers should also provide a
            # normalized bbox; use that when available.
            if (cx > 1.0 or cy > 1.0) and bbox is not None:
                return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            return (max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)))
    if bbox is not None:
        return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
    return None


@dataclass
class TrackSnapshot:
    key: str
    kind: str
    track_id: str | int | None
    camera_id: str | None
    label: str
    name: str
    confidence: float
    bbox_norm: list[float] | None
    center_norm: tuple[float, float] | None
    state: str
    timestamp_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


class AttentionGazeArbiter:
    """Own the one visual target exposed as the cloud decision result."""

    def __init__(
        self,
        command_url: str | None = None,
        perception_url: str | None = None,
        output_url: str | None = None,
        *,
        loop_hz: float = 20.0,
        track_ttl_ms: int = 900,
        target_hold_ms: int = 350,
        switch_margin: float = 0.08,
        output_heartbeat_ms: int = 120,
        idle_output_heartbeat_ms: int | None = None,
        lost_output_heartbeat_ms: int | None = None,
        default_frame_width: int = 640,
        default_frame_height: int = 480,
        policy_config: AttentionPolicyConfig | None = None,
    ) -> None:
        self.command_url = str(
            command_url or os.environ.get("ROOM_COMMAND_URL") or _default_url("reb_main")
        ).strip()
        self.perception_url = str(
            perception_url
            or os.environ.get("ROOM_OUTPUT_URL")
            or _default_url("reb_visualdata")
        ).strip()
        self.output_url = str(
            output_url
            or os.environ.get("ROOM_OUTPUT_URL")
            or self.perception_url
        ).strip()
        self.loop_hz = max(1.0, float(loop_hz))
        self.track_ttl_ms = max(100, int(track_ttl_ms))
        self.target_hold_ms = max(0, int(target_hold_ms))
        self.switch_margin = max(0.0, float(switch_margin))
        self.output_heartbeat_ms = max(50, int(output_heartbeat_ms))
        self.idle_output_heartbeat_ms = max(
            50,
            int(
                idle_output_heartbeat_ms
                if idle_output_heartbeat_ms is not None
                else self.output_heartbeat_ms
            ),
        )
        self.lost_output_heartbeat_ms = max(
            50,
            int(
                lost_output_heartbeat_ms
                if lost_output_heartbeat_ms is not None
                else self.output_heartbeat_ms
            ),
        )
        self.default_frame_width = max(1, int(default_frame_width))
        self.default_frame_height = max(1, int(default_frame_height))
        self.policy_config = policy_config or AttentionPolicyConfig()

        self.command_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        # Face/Object/Person/Gesture share reb_visualdata. A latest-only slot
        # could erase one kind with another, so retain a bounded multiplexed
        # stream and drain every tick.
        self.perception_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=512)
        self._command_subscriber = RoomMessageSubscriber(
            self.command_url,
            self.command_queue,
            source="attention-command",
            latest_only=False,
            protect_control_messages=True,
            max_size=2 * 1024 * 1024,
        )
        self._perception_subscriber = RoomMessageSubscriber(
            self.perception_url,
            self.perception_queue,
            source="attention-perception",
            latest_only=False,
            max_size=8 * 1024 * 1024,
        )
        self.publisher = RoomEventPublisher(
            self.output_url,
            EXECUTION_MESSAGE_TYPE,
            "attention",
        )
        self._deduper = CommandDeduper()
        self._tracking_gate = TrackingPriorityGate()
        self._stop = threading.Event()
        self._tracks: dict[str, TrackSnapshot] = {}
        self._active_command: dict[str, Any] | None = None
        self._active_target: TrackSnapshot | None = None
        self._active_since_ms = 0
        self._held_target: TrackSnapshot | None = None
        self._held_selected_by: str | None = None
        self._selected_by: str | None = None
        self._decision_reason = "attention_disabled"
        # Direct construction keeps the historical command-only default.
        # The executable entrypoint loads the product ambient-face policy from
        # attention_runtime/config.json.
        self._attention_enabled = False
        self._attention_epoch = 0
        self._last_output: dict[str, Any] | None = None
        self._last_output_at_ms = 0
        self._last_state = "idle"
        self._ambient_face_policy = AmbientFacePolicy(self.policy_config)
        self._loss_hold_policy = LossHoldPolicy(self.policy_config.lost_hold_ms)
        # Discrete gesture actions temporarily override coordinate gaze, but
        # they still leave this process as the sole vision.execution owner.
        self._gesture_stop_hold_ms = max(300, self.output_heartbeat_ms * 2)
        self._gesture_priority = int(SOURCE_PRIORITIES["gesture"])
        self._gesture_fuser = MultiCameraGestureFuser(
            self.track_ttl_ms,
            self._gesture_stop_hold_ms,
        )

    @property
    def active_command(self) -> dict[str, Any] | None:
        return dict(self._active_command) if self._active_command else None

    @property
    def active_target(self) -> TrackSnapshot | None:
        return self._active_target

    def start(self) -> None:
        self.publisher.start()
        self._command_subscriber.start()
        self._perception_subscriber.start()
        print(
            f"[ATTENTION] command={self.command_url or '-'} "
            f"perception={self.perception_url or '-'} output={self.output_url or '-'} "
            f"ambient_face={self.policy_config.ambient_face_enabled} "
            f"lost_hold_ms={self.policy_config.lost_hold_ms}",
            flush=True,
        )

    def close(self) -> None:
        self._stop.set()
        self._command_subscriber.close()
        self._perception_subscriber.close()
        self.publisher.close()

    def run_forever(self) -> None:
        self.start()
        interval = 1.0 / self.loop_hz
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                self.process_once()
                remaining = interval - (time.monotonic() - started)
                if remaining > 0:
                    self._stop.wait(remaining)
        finally:
            self.close()

    def process_once(self, at_ms: int | None = None) -> dict[str, Any]:
        """Drain available messages and return the target emitted this tick."""

        current_ms = now_ms() if at_ms is None else int(at_ms)
        self._drain_commands(current_ms)
        self._drain_perception(current_ms)
        self._prune_tracks(current_ms)
        selected = self._select_target(current_ms)
        return self._emit(selected, current_ms)

    def _clear_lost_target(self) -> None:
        self._held_target = None
        self._held_selected_by = None
        self._loss_hold_policy.clear()

    def _mark_active_target_lost(self, current_ms: int) -> None:
        """Remember target identity during a short hold, never its coordinate."""

        if self._active_target is None:
            return
        active = self._active_target
        self._held_target = TrackSnapshot(
            key=active.key,
            kind=active.kind,
            track_id=active.track_id,
            camera_id=active.camera_id,
            label=active.label,
            name=active.name,
            confidence=active.confidence,
            bbox_norm=None,
            center_norm=None,
            state="hold",
            timestamp_ms=active.timestamp_ms,
            raw={},
        )
        self._held_selected_by = self._selected_by
        self._loss_hold_policy.mark_lost(active.key, current_ms)
        self._active_target = None
        self._active_since_ms = 0
        self._decision_reason = "target_temporarily_lost"

    def _drain_commands(self, current_ms: int) -> None:
        while True:
            try:
                payload = self.command_queue.get_nowait()
            except queue.Empty:
                return
            command = normalize_command(
                payload,
                default_source="brain",
                received_at_ms=current_ms,
            )
            if command is None or command_is_expired(command, current_ms):
                continue
            if not self._deduper.accept(command, current_ms):
                continue
            action = _text(command.get("action") or command.get("type")).lower()
            target = _text(command.get("target")).lower()
            if action == "clear_tracking":
                if target in {"visual", "all", "object", "face", "gesture"}:
                    # Commands are drained before already-queued perception.
                    # Use receipt/processing time as the watermark so an old
                    # gesture frame queued behind clear cannot resurrect it.
                    self._block_gesture_action(current_ms)
                    self._active_command = None
                    self._active_target = None
                    self._active_since_ms = 0
                    self._clear_lost_target()
                    self._ambient_face_policy.pause()
                    self._attention_enabled = False
                    self._tracking_gate.clear(command)
                    self._attention_epoch += 1
                    self._selected_by = None
                    self._decision_reason = "clear_tracking"
                continue
            if action in {"track_face", "track_object", "track_gesture", "track_visual"}:
                accepted, _priority_fields = self._tracking_gate.try_acquire(command)
                if not accepted:
                    continue
                self._active_command = command
                self._active_target = None
                self._active_since_ms = 0
                self._clear_lost_target()
                self._ambient_face_policy.resume()
                self._attention_enabled = True
                self._attention_epoch += 1
                self._selected_by = "command"
                self._decision_reason = "command_target_pending"
                if not self._gesture_is_allowed():
                    self._block_gesture_action(current_ms)
                print(
                    f"[ATTENTION] command request_id={command.get('request_id')} "
                    f"target={command.get('target')} query={command.get('query', '')!r}",
                    flush=True,
                )

    def _drain_perception(self, current_ms: int) -> None:
        while True:
            try:
                payload = self.perception_queue.get_nowait()
            except queue.Empty:
                return
            self._ingest_perception(payload, current_ms)

    def _ingest_perception(self, payload: dict[str, Any], current_ms: int) -> None:
        message_type = _text(payload.get("type") or payload.get("message_type")).lower()
        if message_type == EXECUTION_MESSAGE_TYPE:
            # Output and input intentionally share reb_visualdata; ignore our
            # own cloud-decision protocol messages so the arbiter cannot
            # self-trigger.
            return
        if message_type != PERCEPTION_MESSAGE_TYPE:
            return
        if _text(payload.get("event_kind")).lower() not in {
            "tracks",
            "observation",
        }:
            return
        kind = _text(payload.get("kind")).lower()
        if kind not in {"face", "object", "gesture"}:
            return
        event_state = _text(payload.get("state")).lower()
        tracks_value = payload.get("tracks")
        target_value = payload.get("target")
        if kind == "gesture":
            self._ingest_gesture_action(payload, current_ms)
        if (
            kind == "gesture"
            and event_state in {"idle", "stop", "stopped", "no_hand"}
            and not tracks_value
            and not isinstance(target_value, dict)
        ):
            camera_id = _text(payload.get("camera_id")) or "-"
            prefix = f"gesture:{camera_id}:"
            for key in [item for item in self._tracks if item.startswith(prefix)]:
                self._tracks.pop(key, None)
            if self._active_target and self._active_target.key.startswith(prefix):
                self._active_target = None
                self._active_since_ms = 0
            return
        frame_size = payload.get("frame_size")
        frame_width = _number(payload.get("frame_width"))
        frame_height = _number(payload.get("frame_height"))
        if isinstance(frame_size, (list, tuple)) and len(frame_size) >= 2:
            frame_width = frame_width if frame_width is not None else _number(frame_size[0])
            frame_height = frame_height if frame_height is not None else _number(frame_size[1])
        frame_width = frame_width or float(self.default_frame_width)
        frame_height = frame_height or float(self.default_frame_height)
        producer_timestamp = _number(payload.get("timestamp_ms"), None)
        producer_captured_at = _number(
            payload.get("captured_at_ms") or payload.get("received_at_ms"),
            None,
        )
        # Freshness is evaluated on this Attention host, so producer clock
        # offset cannot make an old frame arrive from the future. When the
        # producer supplies both publish and capture times, their difference
        # is a same-clock processing duration and is safe to project onto the
        # local ingest time.
        processing_age_ms = 0
        if producer_timestamp is not None and producer_captured_at is not None:
            processing_age_ms = int(
                min(
                    5 * 60 * 1000,
                    max(0.0, producer_timestamp - producer_captured_at),
                )
            )
        timestamp = current_ms - processing_age_ms
        candidates: list[tuple[dict[str, Any], bool]] = []
        tracks = tracks_value
        if isinstance(tracks, list):
            candidates.extend((item, False) for item in tracks if isinstance(item, dict))
        target = target_value
        if isinstance(target, dict):
            # Always ingest the explicit runtime target last.  It may compare
            # equal to an item in tracks, but it carries stronger query
            # evidence and must overwrite the ordinary snapshot for that key.
            candidates.append((target, True))

        seen_keys: set[str] = set()
        for candidate, is_runtime_target in candidates:
            snapshot = self._make_snapshot(
                kind,
                candidate,
                payload,
                frame_width,
                frame_height,
                timestamp,
                is_runtime_target=is_runtime_target,
            )
            if snapshot is not None:
                self._tracks[snapshot.key] = snapshot
                seen_keys.add(snapshot.key)

        # A tracks frame is an authoritative snapshot for one runtime/camera.
        # Explicit disappearance must revoke the old coordinate immediately;
        # TTL is only the fallback when an entire stream stops publishing.
        if isinstance(tracks_value, list):
            camera_id = _text(payload.get("camera_id")) or "-"
            prefix = f"{kind}:{camera_id}:"
            removed = [
                key
                for key in self._tracks
                if key.startswith(prefix) and key not in seen_keys
            ]
            for key in removed:
                self._tracks.pop(key, None)
            if self._active_target and self._active_target.key in removed:
                self._mark_active_target_lost(current_ms)

    def _gesture_is_allowed(self) -> bool:
        command = self._active_command
        if command is None:
            return True
        intent = _text(command.get("intent")).lower()
        reference = _text(command.get("reference")).lower()
        # CROSS_EYES is independent unless ASR currently owns the hand as a
        # visual reference. Identification questions may use a simultaneous
        # index pose to resolve "he/this", while ordinary tracking commands do
        # not suppress the gesture.
        return not bool(
            command.get("gesture_required")
            or intent in {"point_to_face", "point_to_object", "point_to_visual"}
            or intent in {"identify_face", "identify_object"}
            or reference == "pointing"
        )

    def _block_gesture_action(self, at_ms: int) -> None:
        """Stop a current gesture and ignore held-hand active heartbeats."""

        self._set_gesture_action(self._gesture_fuser.block_until_fresh_start(at_ms))

    def _ingest_gesture_action(self, payload: dict[str, Any], current_ms: int) -> None:
        """Capture a validated discrete gesture without bypassing arbitration."""

        gesture = payload.get("gesture") if isinstance(payload.get("gesture"), dict) else {}
        target = payload.get("target") if isinstance(payload.get("target"), dict) else {}
        phase = _text(gesture.get("state") or payload.get("state")).lower()
        command = _text(gesture.get("command") or target.get("command") or target.get("label"))
        actionable = gesture.get("actionable") is True
        timestamp = int(_number(payload.get("timestamp_ms"), current_ms) or current_ms)
        if abs(timestamp - current_ms) > 5 * 60 * 1000:
            timestamp = current_ms
        if phase in {"start", "active"} and not self._gesture_is_allowed():
            self._block_gesture_action(timestamp)
            return

        if phase not in {"stop", "stopped", "idle", "no_hand"} and not (
            phase in {"start", "active"} and actionable and command
        ):
            return
        action = {
            "command": command,
            "phase": phase,
            "camera_id": _text(payload.get("camera_id")) or None,
            "target_id": target.get("track_id") or target.get("target_id"),
            "track_id": target.get("track_id") or target.get("target_id"),
            "confidence": _number(target.get("confidence") or gesture.get("score"), 0.0) or 0.0,
            "bbox_norm": target.get("bbox_norm"),
            "request_id": target.get("request_id") or payload.get("request_id"),
            "priority": self._gesture_priority,
            "timestamp_ms": timestamp,
            "observation_frame_id": payload.get("frame_id"),
            "gesture_instance_id": target.get("gesture_instance_id")
            or gesture.get("gesture_instance_id"),
            "phase_seq": target.get("phase_seq") or gesture.get("phase_seq"),
        }
        if phase in {"start", "active"}:
            action.update(
                {
                    "finger": target.get("finger") or gesture.get("finger"),
                    "tip_norm": target.get("tip_norm") or gesture.get("tip_norm"),
                    "ray": target.get("ray") or gesture.get("ray"),
                    "hand_area_ratio": target.get("hand_area_ratio")
                    if target.get("hand_area_ratio") is not None
                    else gesture.get("hand_area_ratio"),
                    "hand_width_ratio": target.get("hand_width_ratio")
                    if target.get("hand_width_ratio") is not None
                    else gesture.get("hand_width_ratio"),
                    "hand_height_ratio": target.get("hand_height_ratio")
                    if target.get("hand_height_ratio") is not None
                    else gesture.get("hand_height_ratio"),
                    "active_finger_length_ratio": target.get(
                        "active_finger_length_ratio"
                    )
                    if target.get("active_finger_length_ratio") is not None
                    else gesture.get("active_finger_length_ratio"),
                }
            )
        self._set_gesture_action(self._gesture_fuser.ingest(action, current_ms))

    def _set_gesture_action(self, action: dict[str, Any] | None) -> None:
        previous = getattr(self, "_gesture_action_signature", ())
        signature = (
            (action or {}).get("command"),
            (action or {}).get("phase"),
            (action or {}).get("camera_id"),
            (action or {}).get("target_id"),
            (action or {}).get("gesture_instance_id"),
        )
        self._gesture_action_signature = signature
        if signature != previous:
            self._attention_epoch += 1

    def _live_gesture_action(self, current_ms: int) -> dict[str, Any] | None:
        action = self._gesture_fuser.current(current_ms)
        self._set_gesture_action(action)
        return action

    def _make_snapshot(
        self,
        kind: str,
        candidate: dict[str, Any],
        envelope: dict[str, Any],
        frame_width: float | None,
        frame_height: float | None,
        timestamp_ms: int,
        *,
        is_runtime_target: bool = False,
    ) -> TrackSnapshot | None:
        # Candidate evidence must remain candidate-scoped.  In particular,
        # the envelope's open-vocabulary query cannot be copied onto every
        # resident YOLO26 box, otherwise any box could impersonate the query.
        merged = dict(candidate)
        merged.setdefault("camera_id", envelope.get("camera_id"))
        merged.setdefault("state", envelope.get("state"))
        merged["_frame_id"] = envelope.get("frame_id")
        merged["_producer_timestamp_ms"] = envelope.get("timestamp_ms")
        merged["_captured_at_ms"] = (
            envelope.get("captured_at_ms") or envelope.get("received_at_ms")
        )
        merged["_runtime_target"] = bool(is_runtime_target)
        merged["_candidate_query"] = _text(candidate.get("query"))
        bbox = _bbox_norm(merged, frame_width, frame_height)
        center = _candidate_center(merged, bbox)
        track_id = next(
            (merged.get(key) for key in ("track_id", "id", "target_id") if merged.get(key) is not None),
            None,
        )
        camera_id = _text(merged.get("camera_id") or envelope.get("camera_id")) or None
        label = _text(
            merged.get("label")
            or merged.get("class")
            or merged.get("raw_class")
            or merged.get("requested_class")
            or merged.get("command")
        )
        identity = merged.get("identity") if isinstance(merged.get("identity"), dict) else {}
        # Only an identity confirmed by the active Face backend may satisfy a named query.
        # ``identity.candidate`` is diagnostic and can fluctuate frame to
        # frame, so allowing it here can make the gaze jump to a false match.
        name = _text(
            merged.get("name")
            or merged.get("person_name")
            or identity.get("name")
            or (label if kind != "face" else "")
        )
        confidence_value = next(
            (
                merged.get(key)
                for key in ("confidence", "detection_confidence", "score", "stable_confidence")
                if merged.get(key) is not None
            ),
            0.0,
        )
        confidence = _number(confidence_value, 0.0) or 0.0
        state = _text(merged.get("state") or envelope.get("state") or "tracking").lower()
        if state in {
            "hold",
            "held",
            "stop",
            "stopped",
            "none",
            "no_hand",
            "lost",
            "searching",
            "idle",
            "locating",
            "waiting_for_point",
            "error",
            "offline",
        } or merged.get("detected") is False or merged.get("fresh") is False:
            return None
        if center is None:
            return None
        identity_key = _text(name if kind == "face" else label)
        key_id = _text(track_id) or identity_key or "center"
        key = f"{kind}:{camera_id or '-'}:{key_id}"
        return TrackSnapshot(
            key=key,
            kind=kind,
            track_id=track_id,
            camera_id=camera_id,
            label=label,
            name=name,
            confidence=max(0.0, min(1.0, float(confidence))),
            bbox_norm=bbox,
            center_norm=center,
            state=state,
            timestamp_ms=timestamp_ms,
            raw=merged,
        )

    def _prune_tracks(self, current_ms: int) -> None:
        stale = [
            key
            for key, track in self._tracks.items()
            if current_ms - track.timestamp_ms > self.track_ttl_ms
        ]
        for key in stale:
            self._tracks.pop(key, None)
        if self._active_target and self._active_target.key in stale:
            self._mark_active_target_lost(current_ms)

    @staticmethod
    def _query_matches(command: dict[str, Any], track: TrackSnapshot) -> bool:
        query = _text(command.get("query"))
        command_request = _text(command.get("request_id"))
        candidate_request = _text(track.raw.get("request_id"))
        if track.kind == "object":
            # ObjectCommandState/TargetSelector owns both named and automatic
            # object acquisition. Ordinary detector tracks remain observable,
            # but only the explicit runtime target for this request may become
            # the cloud visual decision in Attention.
            return bool(
                track.raw.get("_runtime_target") is True
                and command_request
                and candidate_request == command_request
            )
        if not query or query in {"auto", "object", "face", "gesture"}:
            return True
        query_lower = query.lower()
        if track.kind == "face":
            return bool(track.name and track.name.lower() == query_lower)

        # Exact detector evidence is allowed; substring/token matching is not.
        # A complex query such as "red cup" must wait for the runtime-selected
        # YOLOE target instead of accepting an ordinary COCO "cup" box.
        evidence = {
            _text(value).lower()
            for value in (
                track.label,
                track.name,
                track.raw.get("raw_class"),
                track.raw.get("requested_query"),
                track.raw.get("requested_class"),
                track.raw.get("_candidate_query"),
            )
            if _text(value)
        }
        return query_lower in evidence

    def _matches(self, command: dict[str, Any] | None, track: TrackSnapshot) -> bool:
        # Hand tracks are perception evidence, not gaze coordinates.  A
        # validated gesture reaches embedded control only through the explicit
        # gesture_command state machine above.
        if track.kind == "gesture":
            return False
        if command is None:
            return True
        intent = _text(command.get("intent")).lower()
        reference = _text(command.get("reference")).lower()
        target = _text(command.get("target")).lower()
        if target not in {"visual", "all", track.kind}:
            return False
        requested_track_id = command.get("track_id")
        if requested_track_id is None:
            requested_track_id = command.get("target_id")
        if (
            requested_track_id is not None
            and _text(track.track_id) != _text(requested_track_id)
        ):
            return False
        if intent == "identify_object":
            identification = (
                track.raw.get("identification")
                if isinstance(track.raw.get("identification"), dict)
                else {}
            )
            identification_state = _text(
                identification.get("state")
                or track.raw.get("identification_state")
            ).lower()
            if identification_state != "identified":
                return False
            if reference == "held_by_hand" and not bool(
                track.raw.get("held_reference_confirmed")
            ):
                return False
            if reference == "current" and requested_track_id is None and not bool(
                track.raw.get("identification_reference_confirmed")
            ):
                return False
        elif intent == "identify_face":
            if not track.name or track.name.lower() in {"unknown", "-"}:
                return False
            if reference == "current" and requested_track_id is None and not bool(
                track.raw.get("identification_reference_confirmed")
            ):
                return False
        if command.get("gesture_required"):
            target = _text(command.get("target")).lower()
            if track.kind not in {"face", "object"} or (
                target in {"face", "object"} and track.kind != target
            ):
                return False
            # A pointing request must not be satisfied by an ordinary face or
            # object box. The owning runtime sets this only after same-camera,
            # same-frame ray association passes multi-frame confirmation.
            if track.raw.get("pointing_confirmed") is not True:
                return False
            if _text(track.raw.get("request_id")) != _text(command.get("request_id")):
                return False
        return self._query_matches(command, track)

    def _track_score(
        self,
        track: TrackSnapshot,
        *,
        include_continuity: bool = True,
    ) -> float:
        kind_bias = {"face": 0.04, "object": 0.02, "gesture": 0.0}.get(track.kind, 0.0)
        continuity = (
            0.12
            if include_continuity
            and self._active_target
            and track.key == self._active_target.key
            else 0.0
        )
        area = 0.0
        if track.bbox_norm:
            area = max(0.0, (track.bbox_norm[2] - track.bbox_norm[0]) * (track.bbox_norm[3] - track.bbox_norm[1]))
        return track.confidence * 0.78 + min(0.12, area) + kind_bias + continuity

    def _activate_target(
        self,
        target: TrackSnapshot,
        current_ms: int,
        *,
        selected_by: str,
        reason: str,
    ) -> TrackSnapshot:
        previous_key = self._active_target.key if self._active_target else None
        recovered = self._held_target is not None and self._held_target.key == target.key
        if previous_key != target.key:
            self._active_since_ms = current_ms
            self._attention_epoch += 1
        self._active_target = target
        self._selected_by = selected_by
        self._decision_reason = "target_reacquired" if recovered else reason
        if recovered:
            self._clear_lost_target()
        return target

    def _select_target(self, current_ms: int) -> TrackSnapshot | None:
        ambient_mode = (
            self._active_command is None and self._ambient_face_policy.active
        )
        command_action = _text(
            (self._active_command or {}).get("action")
            or (self._active_command or {}).get("type")
        ).lower()
        command_target = _text(
            (self._active_command or {}).get("target")
        ).lower()
        command_query = _text(
            (self._active_command or {}).get("query")
        ).lower()
        generic_face_command = bool(
            self._active_command
            and self._ambient_face_policy.active
            and command_action in {"track_face", "track_visual"}
            and command_target in {"face", "visual", "all"}
            and command_query in {"", "auto", "face"}
            and not self._active_command.get("gesture_required")
        )
        face_continuity_mode = ambient_mode or generic_face_command
        if not self._attention_enabled and not ambient_mode:
            self._selected_by = None
            if self._decision_reason != "clear_tracking":
                self._decision_reason = "attention_disabled"
            return None
        coordinate_max_age_ms = int(
            self.policy_config.execution_coordinate_max_age_ms
        )
        if (
            self._active_target is not None
            and coordinate_max_age_ms > 0
            and current_ms - self._active_target.timestamp_ms
            > coordinate_max_age_ms
        ):
            self._mark_active_target_lost(
                self._active_target.timestamp_ms + coordinate_max_age_ms
            )
        candidates = [
            track
            for track in self._tracks.values()
            if track.timestamp_ms <= current_ms
            and (
                coordinate_max_age_ms <= 0
                or current_ms - track.timestamp_ms <= coordinate_max_age_ms
            )
            and self._matches(None if ambient_mode else self._active_command, track)
            and (not face_continuity_mode or track.kind == "face")
        ]
        query = _text((self._active_command or {}).get("query")).lower()
        if not ambient_mode and query:
            # ``track_visual`` deliberately reaches both runtimes because the
            # shared router cannot know the face library.  Once a confirmed
            # A confirmed Face identity exactly matches the query and is authoritative;
            # do not let a coincidental high-confidence YOLOE result with the
            # same prompt steal the gaze target.
            named_faces = [
                track
                for track in candidates
                if track.kind == "face" and track.name.lower() == query
            ]
            if named_faces:
                candidates = named_faces

        if self._held_target is not None:
            loss_status = self._loss_hold_policy.status(current_ms)
            reacquire_memory_ms = int(
                self.policy_config.target_reacquire_memory_ms
            )
            recovery_window_open = bool(
                loss_status == "hold"
                or (
                    loss_status == "expired"
                    and reacquire_memory_ms
                    > int(self.policy_config.lost_hold_ms)
                    and self._loss_hold_policy.age_ms(current_ms)
                    <= reacquire_memory_ms
                )
            )
            if not recovery_window_open:
                self._held_target = None
                self._held_selected_by = None
                self._loss_hold_policy.clear()
                self._selected_by = "ambient_face" if ambient_mode else "command"
                self._decision_reason = "target_lost_timeout"
                return None
            recovered = next(
                (track for track in candidates if track.key == self._held_target.key),
                None,
            )
            if recovered is not None:
                return self._activate_target(
                    recovered,
                    current_ms,
                    selected_by=self._held_selected_by
                    or ("ambient_face" if ambient_mode else "command"),
                    reason="target_reacquired",
                )
            if self._held_target.kind == "face" and self._held_target.name:
                identity_matches = [
                    track
                    for track in candidates
                    if track.kind == "face"
                    and track.name == self._held_target.name
                ]
                if len(identity_matches) == 1:
                    recovered = identity_matches[0]
                    selected_by = self._held_selected_by or (
                        "ambient_face" if ambient_mode else "command"
                    )
                    self._clear_lost_target()
                    return self._activate_target(
                        recovered,
                        current_ms,
                        selected_by=selected_by,
                        reason="target_reidentified",
                    )
            if loss_status == "hold":
                self._selected_by = self._held_selected_by
                self._decision_reason = "target_temporarily_lost"
                return None
            # Hold has ended, so the embedded side receives idle/lost and no
            # coordinate. Keep only target identity until the re-acquisition
            # memory expires.
            self._selected_by = self._held_selected_by or (
                "ambient_face" if ambient_mode else "command"
            )
            self._decision_reason = "target_reacquiring"
            return None

        if face_continuity_mode:
            decision = self._ambient_face_policy.choose(
                [
                    AttentionCandidate(
                        track.key,
                        self._track_score(track, include_continuity=False),
                        observation_token=(
                            str(track.raw.get("_frame_id"))
                            if track.raw.get("_frame_id") is not None
                            else track.timestamp_ms
                        ),
                    )
                    for track in candidates
                ],
                current_key=self._active_target.key if self._active_target else None,
                current_since_ms=self._active_since_ms,
                at_ms=current_ms,
            )
            policy_selected_by = "ambient_face" if ambient_mode else "command"
            self._selected_by = (
                policy_selected_by if generic_face_command else decision.selected_by
            )
            self._decision_reason = decision.reason
            if decision.key is None:
                return None
            selected = next(track for track in candidates if track.key == decision.key)
            return self._activate_target(
                selected,
                current_ms,
                selected_by=policy_selected_by,
                reason=decision.reason,
            )

        if not candidates:
            self._selected_by = "command"
            self._decision_reason = "command_target_not_found"
            return None
        candidates.sort(key=self._track_score, reverse=True)
        best = candidates[0]
        previous = self._active_target
        if previous is None:
            return self._activate_target(
                best,
                current_ms,
                selected_by="command",
                reason="command_target_match",
            )
        if previous.key == best.key:
            return self._activate_target(
                best,
                current_ms,
                selected_by="command",
                reason="command_target_continuity",
            )
        # Hysteresis is only legal inside the current eligible set.  Once an
        # exact, confirmed Face name makes object candidates ineligible, an
        # older object target must not survive merely because it is fresh.
        eligible = {track.key: track for track in candidates}
        live_previous = eligible.get(previous.key)
        previous_fresh = live_previous is not None and current_ms - live_previous.timestamp_ms <= self.track_ttl_ms
        if previous_fresh:
            assert live_previous is not None
            previous_score = self._track_score(live_previous)
            best_score = self._track_score(best)
            held_for = current_ms - self._active_since_ms
            if held_for < self.target_hold_ms or best_score < previous_score + self.switch_margin:
                return self._activate_target(
                    live_previous,
                    current_ms,
                    selected_by="command",
                    reason=(
                        "command_target_minimum_hold"
                        if held_for < self.target_hold_ms
                        else "command_target_switch_margin"
                    ),
                )
        return self._activate_target(
            best,
            current_ms,
            selected_by="command",
            reason="stronger_command_target",
        )

    def _emit(self, target: TrackSnapshot | None, current_ms: int) -> dict[str, Any]:
        gesture_action = self._live_gesture_action(current_ms)
        if gesture_action is not None:
            gesture_track_id = gesture_action.get("track_id") or gesture_action.get(
                "target_id"
            )
            observation_frame_id = gesture_action.get("observation_frame_id")
            payload = make_execution_target(
                state="command",
                target_kind="gesture",
                target_id=gesture_action.get("target_id"),
                camera_id=gesture_action.get("camera_id"),
                bbox_norm=gesture_action.get("bbox_norm"),
                confidence=gesture_action.get("confidence"),
                request_id=gesture_action.get("request_id"),
                attention_epoch=self._attention_epoch,
                source="attention",
                ttl_ms=250,
                timestamp_ms=current_ms,
                execution_mode="gesture_command",
                command=gesture_action.get("command"),
                phase=gesture_action.get("phase"),
                priority=gesture_action.get("priority", self._gesture_priority),
                track_id=gesture_track_id,
                frame_id=observation_frame_id,
                observation_frame_id=observation_frame_id,
                gesture_instance_id=gesture_action.get("gesture_instance_id"),
                phase_seq=gesture_action.get("phase_seq"),
                finger=gesture_action.get("finger"),
                tip_norm=gesture_action.get("tip_norm"),
                ray=gesture_action.get("ray"),
                hand_area_ratio=gesture_action.get("hand_area_ratio"),
                hand_width_ratio=gesture_action.get("hand_width_ratio"),
                hand_height_ratio=gesture_action.get("hand_height_ratio"),
                active_finger_length_ratio=gesture_action.get(
                    "active_finger_length_ratio"
                ),
                selected_by="gesture_fusion",
                decision_reason="validated_gesture_command",
            )
        elif (
            self._held_target is not None
            and self._loss_hold_policy.status(current_ms) == "hold"
        ):
            # Hold communicates lifecycle only. No previous bbox/center is
            # repeated because downstream consumers must treat coordinates as
            # fresh visual observations before creating their own actuation.
            payload = make_execution_target(
                state="hold",
                target_kind=self._held_target.kind,
                target_id=(
                    self._held_target.track_id
                    if self._held_target.track_id is not None
                    else self._held_target.key
                ),
                camera_id=self._held_target.camera_id,
                request_id=(self._active_command or {}).get("request_id")
                if self._active_command
                else None,
                attention_epoch=self._attention_epoch,
                source="attention",
                ttl_ms=250,
                timestamp_ms=current_ms,
                selected_by=self._held_selected_by,
                decision_reason="target_temporarily_lost",
                entity_id=self._held_target.key,
                hold_remaining_ms=self._loss_hold_policy.remaining_ms(current_ms),
                observed_center_norm=None,
                observation_timestamp_ms=self._held_target.timestamp_ms,
                track_id=self._held_target.track_id,
                frame_id=self._held_target.raw.get("_frame_id"),
                observation_frame_id=self._held_target.raw.get("_frame_id"),
                observation_age_ms=max(
                    0, current_ms - self._held_target.timestamp_ms
                ),
            )
        elif target is None:
            state = "idle" if self._active_command is None else "lost"
            payload = make_execution_target(
                state=state,
                request_id=(self._active_command or {}).get("request_id") if self._active_command else None,
                attention_epoch=self._attention_epoch,
                source="attention",
                ttl_ms=250,
                timestamp_ms=current_ms,
                selected_by=self._selected_by,
                decision_reason=self._decision_reason,
                entity_id=None,
                observed_center_norm=None,
                track_id=None,
                frame_id=None,
                observation_frame_id=None,
                observation_timestamp_ms=None,
                observation_age_ms=None,
            )
            self._active_target = None
            self._active_since_ms = 0
        else:
            target_state = (
                "hold" if target.state in {"hold", "held"} else "tracking"
            )
            payload = make_execution_target(
                state=target_state,
                target_kind=target.kind,
                target_id=target.track_id if target.track_id is not None else target.key,
                camera_id=target.camera_id,
                bbox_norm=target.bbox_norm if target_state == "tracking" else None,
                confidence=target.confidence,
                request_id=(self._active_command or {}).get("request_id") if self._active_command else None,
                attention_epoch=self._attention_epoch,
                source="attention",
                ttl_ms=250,
                timestamp_ms=current_ms,
                label=target.label,
                name=target.name,
                selected_by=self._selected_by,
                decision_reason=self._decision_reason,
                entity_id=target.key,
                observed_center_norm=None,
                track_id=target.track_id,
                frame_id=target.raw.get("_frame_id"),
                observation_frame_id=target.raw.get("_frame_id"),
                observation_timestamp_ms=target.timestamp_ms,
                observation_age_ms=max(0, current_ms - target.timestamp_ms),
            )
            if target_state == "tracking" and target.center_norm is not None:
                coordinate_max_age_ms = int(
                    self.policy_config.execution_coordinate_max_age_ms
                )
                if coordinate_max_age_ms > 0:
                    # A heartbeat must not renew an old visual observation.
                    # Keep expiry anchored to the frame that produced this
                    # coordinate, not to the current publication tick.
                    coordinate_expires_at_ms = (
                        target.timestamp_ms + coordinate_max_age_ms
                    )
                    payload["ttl_ms"] = max(
                        0, coordinate_expires_at_ms - current_ms
                    )
                    payload["expires_at_ms"] = coordinate_expires_at_ms
                observed_center = {
                    "x": round(float(target.center_norm[0]), 6),
                    "y": round(float(target.center_norm[1]), 6),
                }
                # Runtime trackers already smooth their bboxes.  Attention
                # forwards that real visual center without a second EMA or a
                # control-layer deadzone.
                payload["center_norm"] = dict(observed_center)
                payload["observed_center_norm"] = dict(observed_center)
                payload["error_x_norm"] = round(observed_center["x"] - 0.5, 6)
                payload["error_y_norm"] = round(observed_center["y"] - 0.5, 6)

        state_changed = payload.get("state") != self._last_state
        output_state = str(payload.get("state") or "idle")
        heartbeat_interval_ms = self.output_heartbeat_ms
        if output_state == "idle":
            heartbeat_interval_ms = self.idle_output_heartbeat_ms
        elif output_state in {"lost", "hold"}:
            heartbeat_interval_ms = self.lost_output_heartbeat_ms
        heartbeat_due = current_ms - self._last_output_at_ms >= heartbeat_interval_ms
        target_changed = (
            self._last_output is None
            or payload.get("target_id") != self._last_output.get("target_id")
            or payload.get("attention_epoch") != self._last_output.get("attention_epoch")
            or payload.get("command") != self._last_output.get("command")
            or payload.get("phase") != self._last_output.get("phase")
            or payload.get("observation_timestamp_ms")
            != self._last_output.get("observation_timestamp_ms")
            or payload.get("center_norm") != self._last_output.get("center_norm")
        )
        if state_changed or heartbeat_due or target_changed:
            self.publisher.publish_execution(payload)
            self._last_output = payload
            self._last_output_at_ms = current_ms
            self._last_state = str(payload.get("state"))
        return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone attention/gaze arbiter")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ATTENTION_CONFIG_PATH,
        help="Attention runtime JSON configuration",
    )
    parser.add_argument("--command-url", default=None, help="reb_main WebSocket URL")
    parser.add_argument("--perception-url", default=None, help="reb_visualdata input URL")
    parser.add_argument("--output-url", default=None, help="cloud decision output URL")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="strictly validate the Attention runtime config and exit",
    )
    parser.add_argument("--loop-hz", type=float, default=20.0)
    parser.add_argument("--track-ttl-ms", type=int, default=900)
    parser.add_argument("--target-hold-ms", type=int, default=350)
    parser.add_argument("--switch-margin", type=float, default=0.08)
    parser.add_argument("--frame-width", type=int, default=640)
    parser.add_argument("--frame-height", type=int, default=480)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        enabled, policy_config = load_attention_runtime_config(args.config)
    except (SharedConfigError, ValueError) as exc:
        raise SystemExit(f"[ATTENTION] {exc}") from exc
    if args.check_config:
        print(
            "[ATTENTION] config valid "
            f"cloud_decision_enabled={str(enabled).lower()}",
            flush=True,
        )
        return
    if not enabled:
        print(
            "[ATTENTION] cloud visual decision is disabled in "
            "attention_runtime/config.json; "
            "no vision.execution will be published.",
            flush=True,
        )
        return
    runtime_payload = load_shared_config(args.config)
    output_config = (
        dict(runtime_payload.get("output", {}))
        if isinstance(runtime_payload, dict)
        else {}
    )
    arbiter = AttentionGazeArbiter(
        command_url=args.command_url,
        perception_url=args.perception_url,
        output_url=args.output_url,
        loop_hz=args.loop_hz,
        track_ttl_ms=args.track_ttl_ms,
        target_hold_ms=args.target_hold_ms,
        switch_margin=args.switch_margin,
        output_heartbeat_ms=int(output_config.get("active_heartbeat_ms", 500)),
        idle_output_heartbeat_ms=int(output_config.get("idle_heartbeat_ms", 2000)),
        lost_output_heartbeat_ms=int(output_config.get("lost_heartbeat_ms", 1000)),
        default_frame_width=args.frame_width,
        default_frame_height=args.frame_height,
        policy_config=policy_config,
    )

    def stop_handler(*_args: Any) -> None:
        arbiter._stop.set()

    for signal_name in ("SIGINT", "SIGTERM"):
        signal_value = getattr(signal, signal_name, None)
        if signal_value is not None:
            try:
                signal.signal(signal_value, stop_handler)
            except (ValueError, OSError):
                pass
    arbiter.run_forever()


if __name__ == "__main__":
    main()
