"""Single MediaPipe execution shared by Face and Object engines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.frame_packet import FramePacket
from gesture_runtime.fusion import (
    GestureCommandLifecycle,
    GestureCommandStep,
    GestureEngine,
    SingleFingerCommandDetector,
    compute_pointing_ray,
    empty_gesture,
    is_confirmed_index_pointing,
    should_run_gesture_inference,
    should_suppress_gesture_command,
)
from object_runtime.perception_builder import build_gesture_event, build_gesture_perception


@dataclass(slots=True)
class GestureHandFrame:
    hand_track_id: int
    raw: dict[str, Any]
    event: dict[str, Any]
    lifecycle: GestureCommandStep
    pointing_ray: dict[str, Any] | None
    pointing_pose_valid: bool
    detected: bool
    updated: bool
    observed_frame_id: int | None = None
    captured_at_ms: int | None = None
    max_age_ms: int = 350

    def is_fresh(self, at_ms: int) -> bool:
        if self.captured_at_ms is None:
            return bool(self.updated)
        return 0 <= int(at_ms) - self.captured_at_ms <= self.max_age_ms

    @property
    def evidence_token(self) -> tuple[Any, ...] | None:
        if self.observed_frame_id is None or self.captured_at_ms is None:
            return None
        return self.hand_track_id, self.observed_frame_id, self.captured_at_ms


@dataclass(slots=True)
class GestureFrame:
    raw: dict[str, Any]
    event: dict[str, Any]
    lifecycle: GestureCommandStep
    pointing_ray: dict[str, Any] | None
    pointing_pose_valid: bool
    updated: bool
    hands: list[GestureHandFrame] = field(default_factory=list)
    observed_frame_id: int | None = None
    captured_at_ms: int | None = None
    max_age_ms: int = 350

    def is_fresh(self, at_ms: int) -> bool:
        if self.captured_at_ms is None:
            return bool(self.updated)
        return 0 <= int(at_ms) - self.captured_at_ms <= self.max_age_ms

    @property
    def evidence_token(self) -> tuple[Any, ...] | None:
        if self.observed_frame_id is None or self.captured_at_ms is None:
            return None
        return self.raw.get("hand_track_id", "primary"), self.observed_frame_id, self.captured_at_ms


@dataclass(slots=True)
class _HandPipelineState:
    detector: SingleFingerCommandDetector
    lifecycle: GestureCommandLifecycle
    raw: dict[str, Any]
    last_seen_at: float
    missed_inferences: int = 0
    observed_frame_id: int | None = None
    captured_at_ms: int | None = None


class SharedGesturePipeline:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        model_root: Path,
        disabled: bool = False,
    ) -> None:
        self.config = config
        self.single_config = dict(config.get("single_finger_command", {}))
        self.hand_states: dict[int, _HandPipelineState] = {}
        self.primary_hand_track_id: int | None = None
        self.hand_state_max_missed = max(
            3, int(config.get("hand_state_max_missed_inferences", 8))
        )
        self.engine: GestureEngine | None = None
        self.current = empty_gesture()
        self.request_id: Any = None
        self.target_fps = max(0.1, float(config.get("_unified_target_fps", 15.0)))
        self.last_inference_at = 0.0
        self.last_observation_token: tuple[Any, ...] | None = None
        self.evidence_max_age_ms = max(0, int(config.get("evidence_max_age_ms", 350)))
        if bool(config.get("enabled", True)) and not disabled:
            model_path = Path(str(config.get("model") or "model/gesture_recognizer.task"))
            if not model_path.is_absolute():
                model_path = model_root / model_path
            self.engine = GestureEngine(
                model_path,
                int(config.get("smoothing_window", 5)),
                float(config.get("min_hand_detection_confidence", 0.5)),
                float(config.get("min_hand_presence_confidence", 0.5)),
                float(config.get("min_tracking_confidence", 0.5)),
                int(config.get("num_hands", 2)),
            )

    @property
    def enabled(self) -> bool:
        return self.engine is not None

    def apply_command(self, command: dict[str, Any]) -> None:
        action = str(command.get("action") or "").strip().lower()
        request_id = command.get("request_id") or command.get("command_id")
        if action == "clear_tracking":
            self.request_id = None
            for state in self.hand_states.values():
                state.lifecycle.block_if_held(
                    state.detector.held_pose,
                    bool(state.detector.last_result.get("valid")),
                )
                state.detector.reset_confirmation()
        elif action == "track_gesture":
            self.request_id = request_id

    def _new_hand_state(
        self,
        raw: dict[str, Any],
        now: float,
    ) -> _HandPipelineState:
        return _HandPipelineState(
            detector=SingleFingerCommandDetector(self.single_config),
            lifecycle=GestureCommandLifecycle(
                float(self.single_config.get("heartbeat_interval_s", 0.5)),
                float(self.single_config.get("neutral_rearm_s", 0.25)),
            ),
            raw=dict(raw),
            last_seen_at=now,
        )

    def process(
        self,
        packet: FramePacket,
        *,
        pointing_required: bool,
        run_inference: bool | None = None,
    ) -> GestureFrame:
        now = time.monotonic()
        updated = False
        time_due = (
            self.last_inference_at <= 0.0
            or now - self.last_inference_at >= 1.0 / self.target_fps
        )
        legacy_due = should_run_gesture_inference(
            packet.frame_id,
            int(self.config.get("interval", 2)),
            pointing_required,
        )
        unified_cadence = "_unified_target_fps" in self.config
        inference_due = (
            pointing_required or (time_due and (unified_cadence or legacy_due))
            if run_inference is None
            else bool(run_inference)
        )
        observation_token = (packet.camera_id, packet.frame_id, packet.captured_at_ms)
        if self.engine is not None and inference_due and observation_token != self.last_observation_token:
            try:
                self.current = self.engine.infer(packet.frame)
            except Exception as exc:
                print(f"[UNIFIED_GESTURE] inference_error={exc}", flush=True)
                self.current = empty_gesture()
            self.last_inference_at = now
            self.last_observation_token = observation_token
            updated = True

        observed: dict[int, dict[str, Any]] = {}
        current_hands = self.current.get("hands")
        if isinstance(current_hands, list):
            for raw_hand in current_hands:
                if not isinstance(raw_hand, dict) or raw_hand.get("hand_track_id") is None:
                    continue
                observed[int(raw_hand["hand_track_id"])] = dict(raw_hand)
        elif self.current.get("landmarks"):
            legacy_id = int(self.current.get("hand_track_id") or 1)
            legacy = dict(self.current)
            legacy["hand_track_id"] = legacy_id
            observed[legacy_id] = legacy

        if updated:
            for hand_track_id, raw_hand in observed.items():
                state = self.hand_states.get(hand_track_id)
                if state is None:
                    state = self._new_hand_state(raw_hand, now)
                    self.hand_states[hand_track_id] = state
                state.raw = dict(raw_hand)
                state.last_seen_at = now
                state.missed_inferences = 0
                state.observed_frame_id = packet.frame_id
                state.captured_at_ms = packet.captured_at_ms
                state.detector.update(
                    raw_hand,
                    now=now,
                    frame_size=(packet.width, packet.height),
                )
            for hand_track_id, state in self.hand_states.items():
                if hand_track_id in observed:
                    continue
                state.missed_inferences += 1
                state.detector.update(
                    empty_gesture(),
                    now=now,
                    frame_size=(packet.width, packet.height),
                )

        hand_frames: list[GestureHandFrame] = []
        for hand_track_id, state in list(self.hand_states.items()):
            fresh = bool(
                state.captured_at_ms is not None
                and 0 <= packet.captured_at_ms - state.captured_at_ms <= self.evidence_max_age_ms
            )
            detected = fresh and state.missed_inferences == 0
            if not fresh:
                state.detector.reset_confirmation()
            raw_hand = dict(observed.get(hand_track_id) or state.raw)
            raw_hand["hand_track_id"] = hand_track_id
            raw_hand["observed_frame_id"] = state.observed_frame_id
            raw_hand["captured_at_ms"] = state.captured_at_ms
            pointing_pose_valid = bool(
                detected
                and is_confirmed_index_pointing(
                    state.detector.active,
                    state.detector.active_finger,
                )
            )
            pointing_ray = (
                compute_pointing_ray(raw_hand, (packet.width, packet.height))
                if pointing_pose_valid
                else None
            )
            suppressed = should_suppress_gesture_command(
                pointing_required,
                state.detector.active,
            )
            step = state.lifecycle.step(
                now=now,
                gesture_updated=updated or not fresh,
                detector_active=state.detector.command_active,
                detector_valid=state.detector.held_pose,
                active_finger=state.detector.active_finger,
                suppressed_by_pointing=suppressed,
                held_pose=state.detector.held_pose,
                neutral_detected=not state.detector.held_pose,
            )
            event = build_gesture_event(
                raw_hand,
                gesture_name=str(raw_hand.get("name") or "no_hand"),
                gesture_score=float(raw_hand.get("score") or 0.0),
                command=state.detector.command,
                detector_active=state.detector.command_active,
                detector_finger=state.detector.active_finger,
                lifecycle_step=step,
                suppressed_by_pointing=bool(suppressed),
                pointing_pose_valid=pointing_pose_valid,
                pointing_ray=pointing_ray,
                frame_size=(packet.width, packet.height),
            )
            event["hand_track_id"] = hand_track_id
            event["detected"] = detected
            event["observed_frame_id"] = state.observed_frame_id
            event["captured_at_ms"] = state.captured_at_ms
            hand_frames.append(
                GestureHandFrame(
                    hand_track_id=hand_track_id,
                    raw=raw_hand,
                    event=event,
                    lifecycle=step,
                    pointing_ray=pointing_ray,
                    pointing_pose_valid=pointing_pose_valid,
                    detected=detected,
                    updated=updated,
                    observed_frame_id=state.observed_frame_id,
                    captured_at_ms=state.captured_at_ms,
                    max_age_ms=self.evidence_max_age_ms,
                )
            )
            if (
                updated
                and not detected
                and state.missed_inferences > self.hand_state_max_missed
                and not state.detector.held_pose
                and not state.lifecycle.output_active
                and not step.due
            ):
                self.hand_states.pop(hand_track_id, None)

        available_ids = {hand.hand_track_id for hand in hand_frames}
        detected_ids = {
            hand.hand_track_id for hand in hand_frames if hand.detected
        }
        engine_primary = self.current.get("primary_hand_track_id")
        try:
            engine_primary_id = int(engine_primary) if engine_primary is not None else None
        except (TypeError, ValueError):
            engine_primary_id = None
        due_phase_hands = [hand for hand in hand_frames if hand.lifecycle.due]
        if due_phase_hands:
            due_ids = {hand.hand_track_id for hand in due_phase_hands}
            if self.primary_hand_track_id not in due_ids:
                preferred_due = max(
                    due_phase_hands,
                    key=lambda hand: (
                        bool(hand.lifecycle.actionable),
                        hand.lifecycle.state == "start",
                        float(hand.event.get("score") or 0.0),
                        -hand.hand_track_id,
                    ),
                )
                self.primary_hand_track_id = preferred_due.hand_track_id
        elif (
            self.primary_hand_track_id not in available_ids
            or (
                detected_ids
                and self.primary_hand_track_id not in detected_ids
            )
        ):
            self.primary_hand_track_id = (
                engine_primary_id
                if engine_primary_id in detected_ids
                else None
            )
        if self.primary_hand_track_id is None and hand_frames:
            preferred = max(
                hand_frames,
                key=lambda hand: (
                    bool(hand.lifecycle.actionable),
                    bool(hand.detected),
                    float(hand.event.get("score") or 0.0),
                    -hand.hand_track_id,
                ),
            )
            self.primary_hand_track_id = preferred.hand_track_id
        primary = next(
            (
                hand
                for hand in hand_frames
                if hand.hand_track_id == self.primary_hand_track_id
            ),
            None,
        )
        if primary is None:
            neutral_step = GestureCommandStep(None, None, False, False, False)
            return GestureFrame(
                raw=empty_gesture(),
                event=build_gesture_event(
                    empty_gesture(),
                    gesture_name="no_hand",
                    gesture_score=0.0,
                    command=str(self.single_config.get("command", "CROSS_EYES")),
                    detector_active=False,
                    detector_finger=None,
                    lifecycle_step=neutral_step,
                    suppressed_by_pointing=False,
                    pointing_pose_valid=False,
                    pointing_ray=None,
                    frame_size=(packet.width, packet.height),
                ),
                lifecycle=neutral_step,
                pointing_ray=None,
                pointing_pose_valid=False,
                updated=updated,
                hands=[],
            )
        return GestureFrame(
            raw=primary.raw,
            event=primary.event,
            lifecycle=primary.lifecycle,
            pointing_ray=primary.pointing_ray,
            pointing_pose_valid=any(
                hand.pointing_pose_valid for hand in hand_frames
            ),
            updated=updated,
            hands=hand_frames,
            observed_frame_id=primary.observed_frame_id,
            captured_at_ms=primary.captured_at_ms,
            max_age_ms=self.evidence_max_age_ms,
        )

    def perception(
        self,
        packet: FramePacket,
        gesture: GestureFrame,
    ) -> dict[str, Any] | None:
        due_hands = [hand for hand in gesture.hands if hand.lifecycle.due]
        if not due_hands and not gesture.updated:
            return None
        primary_state = self.hand_states.get(
            next(
                (
                    hand.hand_track_id
                    for hand in gesture.hands
                    if hand.hand_track_id == self.primary_hand_track_id
                ),
                -1,
            )
        )
        payload = build_gesture_perception(
            packet.camera_id,
            packet.frame_id,
            gesture.raw,
            gesture.event,
            str(self.single_config.get("command", "CROSS_EYES")),
            primary_state.detector.active_score if primary_state is not None else 0.0,
            self.request_id,
            hands=[
                {
                    "hand_track_id": hand.hand_track_id,
                    "gesture": hand.raw,
                    "event": hand.event,
                    "active_score": self.hand_states[hand.hand_track_id].detector.active_score,
                }
                for hand in gesture.hands
                if hand.hand_track_id in self.hand_states
            ],
        )
        payload["captured_at_ms"] = gesture.captured_at_ms if gesture.captured_at_ms is not None else packet.captured_at_ms
        payload["observed_frame_id"] = gesture.observed_frame_id
        payload["gesture_command_due"] = bool(due_hands)
        return payload

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
