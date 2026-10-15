"""Single-object attention for the compact room projection.

ObjectEngine keeps the complete scene and owns command-specific localisation.
This module chooses the one live object that the robot is actually attending
to.  Explicit commands remain authoritative; fast relative motion may only
temporarily pre-empt the ambient anchor.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _integer(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _text(value: Any) -> str:
    return str(value or "").strip()


@dataclass(slots=True)
class ObjectAttentionDecision:
    track: dict[str, Any] | None
    selected_by: str | None
    reason: str
    publish: bool = False


@dataclass(slots=True)
class _ObjectMemory:
    first_seen_ms: int
    last_seen_ms: int
    stable_frames: int = 0
    last_frame_token: str | int | None = None
    center_norm: tuple[float, float] | None = None
    motion_sample_at_ms: int | None = None
    velocity_x_norm_s: float = 0.0
    velocity_y_norm_s: float = 0.0


@dataclass(slots=True)
class CameraMotionEstimate:
    """Camera-induced image motion in normalized image units per second."""

    valid: bool = False
    affine: Any = None
    frame_width: int = 1
    frame_height: int = 1
    elapsed_s: float = 1.0
    translation_x_norm_s: float = 0.0
    translation_y_norm_s: float = 0.0
    magnitude_norm_s: float = 0.0
    inlier_ratio: float = 0.0
    point_count: int = 0
    ego_motion_active: bool = False
    source: str = "unavailable"

    def velocity_at(
        self,
        center_norm: tuple[float, float] | None,
    ) -> tuple[float, float]:
        if not self.valid or center_norm is None:
            return 0.0, 0.0
        if self.affine is None:
            return self.translation_x_norm_s, self.translation_y_norm_s
        x = float(center_norm[0]) * max(1, self.frame_width)
        y = float(center_norm[1]) * max(1, self.frame_height)
        try:
            predicted_x = (
                float(self.affine[0, 0]) * x
                + float(self.affine[0, 1]) * y
                + float(self.affine[0, 2])
            )
            predicted_y = (
                float(self.affine[1, 0]) * x
                + float(self.affine[1, 1]) * y
                + float(self.affine[1, 2])
            )
        except (IndexError, TypeError, ValueError):
            return self.translation_x_norm_s, self.translation_y_norm_s
        elapsed = max(1e-6, self.elapsed_s)
        return (
            (predicted_x - x) / max(1, self.frame_width) / elapsed,
            (predicted_y - y) / max(1, self.frame_height) / elapsed,
        )

    @classmethod
    def translation(
        cls,
        velocity_x: float,
        velocity_y: float,
        *,
        ego_motion_active: bool = False,
        source: str = "track_consensus",
    ) -> "CameraMotionEstimate":
        return cls(
            valid=True,
            translation_x_norm_s=float(velocity_x),
            translation_y_norm_s=float(velocity_y),
            magnitude_norm_s=math.hypot(float(velocity_x), float(velocity_y)),
            ego_motion_active=bool(ego_motion_active),
            source=source,
        )


class GlobalMotionEstimator:
    """Estimate camera affine motion from background-only sparse flow."""

    def __init__(
        self,
        cv2_module: Any | None,
        *,
        max_width: int = 320,
        minimum_points: int = 12,
        max_gap_ms: int = 1_200,
        minimum_inlier_ratio: float = 0.55,
        ego_motion_enter_norm_s: float = 0.06,
        ego_motion_exit_norm_s: float = 0.025,
        ego_motion_settle_ms: int = 600,
        exclusion_padding_norm: float = 0.025,
    ) -> None:
        self.cv2 = cv2_module
        self.max_width = max(80, int(max_width))
        self.minimum_points = max(4, int(minimum_points))
        self.max_gap_ms = max(250, int(max_gap_ms))
        self.minimum_inlier_ratio = max(
            0.1, min(1.0, float(minimum_inlier_ratio))
        )
        self.ego_motion_enter_norm_s = max(
            0.0, float(ego_motion_enter_norm_s)
        )
        self.ego_motion_exit_norm_s = max(
            0.0,
            min(self.ego_motion_enter_norm_s, float(ego_motion_exit_norm_s)),
        )
        self.ego_motion_settle_ms = max(0, int(ego_motion_settle_ms))
        self.exclusion_padding_norm = max(
            0.0, min(0.2, float(exclusion_padding_norm))
        )
        self._previous_gray: Any = None
        self._previous_at_ms: int | None = None
        self._previous_exclusions: list[tuple[float, float, float, float]] = []
        self._ego_motion_active = False
        self._last_significant_motion_ms = 0

    def reset(self) -> None:
        self._previous_gray = None
        self._previous_at_ms = None
        self._previous_exclusions = []
        self._ego_motion_active = False
        self._last_significant_motion_ms = 0

    def _invalid(self, now: int, source: str) -> CameraMotionEstimate:
        if (
            self._ego_motion_active
            and now - self._last_significant_motion_ms
            >= self.ego_motion_settle_ms
        ):
            self._ego_motion_active = False
        return CameraMotionEstimate(
            ego_motion_active=self._ego_motion_active,
            source=source,
        )

    def update(
        self,
        frame: Any,
        now: int,
        *,
        exclude_boxes_norm: Sequence[Sequence[float]] | None = None,
    ) -> CameraMotionEstimate:
        if self.cv2 is None or frame is None or not hasattr(frame, "shape"):
            return self._invalid(now, "frame_unavailable")
        try:
            _height, width = frame.shape[:2]
            scale = min(1.0, self.max_width / max(1, width))
            if scale < 1.0:
                resized = self.cv2.resize(
                    frame,
                    (
                        max(1, int(round(width * scale))),
                        max(1, int(round(frame.shape[0] * scale))),
                    ),
                    interpolation=getattr(self.cv2, "INTER_AREA", 3),
                )
            else:
                resized = frame
            gray = self.cv2.cvtColor(resized, self.cv2.COLOR_BGR2GRAY)
        except Exception:
            self.reset()
            return self._invalid(now, "frame_conversion_failed")

        previous = self._previous_gray
        previous_at = self._previous_at_ms
        previous_exclusions = self._previous_exclusions
        self._previous_gray = gray
        self._previous_at_ms = now
        self._previous_exclusions = []
        for box in exclude_boxes_norm or []:
            if (
                not isinstance(box, Sequence)
                or isinstance(box, (str, bytes))
                or len(box) < 4
            ):
                continue
            try:
                x1, y1, x2, y2 = (
                    max(0.0, min(1.0, float(box[index])))
                    for index in range(4)
                )
            except (TypeError, ValueError):
                continue
            self._previous_exclusions.append(
                (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            )
        if previous is None or previous_at is None:
            return self._invalid(now, "warming_up")
        elapsed_ms = now - previous_at
        if elapsed_ms <= 0 or elapsed_ms > self.max_gap_ms:
            return self._invalid(now, "sample_gap")

        try:
            flow_height, flow_width = previous.shape[:2]
            mask = np.full((flow_height, flow_width), 255, dtype=np.uint8)
            padding = self.exclusion_padding_norm
            for x1, y1, x2, y2 in previous_exclusions:
                px1 = max(0, int(math.floor((x1 - padding) * flow_width)))
                py1 = max(0, int(math.floor((y1 - padding) * flow_height)))
                px2 = min(flow_width, int(math.ceil((x2 + padding) * flow_width)))
                py2 = min(flow_height, int(math.ceil((y2 + padding) * flow_height)))
                if px2 > px1 and py2 > py1:
                    mask[py1:py2, px1:px2] = 0
            points = self.cv2.goodFeaturesToTrack(
                previous,
                maxCorners=160,
                qualityLevel=0.01,
                minDistance=7,
                blockSize=7,
                mask=mask,
            )
            if points is None or len(points) < self.minimum_points:
                return self._invalid(now, "insufficient_background_points")
            current, status, _errors = self.cv2.calcOpticalFlowPyrLK(
                previous,
                gray,
                points,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if current is None or status is None:
                return self._invalid(now, "flow_failed")
            valid = status.reshape(-1).astype(bool)
            old_points = points.reshape(-1, 2)[valid]
            new_points = current.reshape(-1, 2)[valid]
            finite = (
                np.isfinite(old_points).all(axis=1)
                & np.isfinite(new_points).all(axis=1)
            )
            old_points = old_points[finite]
            new_points = new_points[finite]
            if len(old_points) < self.minimum_points:
                return self._invalid(now, "insufficient_valid_flow")
            affine, inlier_mask = self.cv2.estimateAffinePartial2D(
                old_points,
                new_points,
                method=self.cv2.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=2_000,
                confidence=0.99,
                refineIters=10,
            )
            if affine is None or inlier_mask is None:
                return self._invalid(now, "affine_failed")
            inlier_count = int(np.count_nonzero(inlier_mask))
            inlier_ratio = inlier_count / max(1, len(old_points))
            if (
                inlier_count < self.minimum_points
                or inlier_ratio < self.minimum_inlier_ratio
            ):
                return self._invalid(now, "affine_low_confidence")

            elapsed_s = elapsed_ms / 1_000.0
            sample_points = (
                (0.1, 0.1),
                (0.5, 0.1),
                (0.5, 0.5),
                (0.1, 0.9),
                (0.9, 0.9),
            )
            velocities: list[tuple[float, float]] = []
            for nx, ny in sample_points:
                x, y = nx * flow_width, ny * flow_height
                predicted_x = (
                    float(affine[0, 0]) * x
                    + float(affine[0, 1]) * y
                    + float(affine[0, 2])
                )
                predicted_y = (
                    float(affine[1, 0]) * x
                    + float(affine[1, 1]) * y
                    + float(affine[1, 2])
                )
                velocities.append(
                    (
                        (predicted_x - x) / flow_width / elapsed_s,
                        (predicted_y - y) / flow_height / elapsed_s,
                    )
                )
            magnitude = float(
                np.median(
                    np.asarray(
                        [math.hypot(vx, vy) for vx, vy in velocities],
                        dtype=np.float64,
                    )
                )
            )
            center_vx, center_vy = velocities[2]
            if magnitude >= self.ego_motion_exit_norm_s:
                self._last_significant_motion_ms = now
            if magnitude >= self.ego_motion_enter_norm_s:
                self._ego_motion_active = True
            elif (
                self._ego_motion_active
                and now - self._last_significant_motion_ms
                >= self.ego_motion_settle_ms
            ):
                self._ego_motion_active = False
            return CameraMotionEstimate(
                valid=True,
                affine=affine,
                frame_width=flow_width,
                frame_height=flow_height,
                elapsed_s=elapsed_s,
                translation_x_norm_s=center_vx,
                translation_y_norm_s=center_vy,
                magnitude_norm_s=magnitude,
                inlier_ratio=inlier_ratio,
                point_count=inlier_count,
                ego_motion_active=self._ego_motion_active,
                source="background_affine",
            )
        except Exception:
            return self._invalid(now, "flow_exception")


class ObjectAttentionSelector:
    """Select one live object for room output and preview highlighting."""

    RESUME_ACTIONS = {
        "resume_object_tracking",
        "resume_object_attention",
        "restore_object_tracking",
        "clear_object_tracking",
    }

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        cv2_module: Any | None = None,
    ) -> None:
        values = dict(config or {})
        self.enabled = bool(values.get("enabled", True))
        self.stable_ms = max(0, _integer(values.get("stable_ms"), 300))
        self.stable_frames = max(1, _integer(values.get("stable_frames"), 3))
        self.memory_ms = max(500, _integer(values.get("memory_ms"), 3_000))
        self.loss_grace_ms = max(0, _integer(values.get("loss_grace_ms"), 350))
        self.minimum_confidence = max(
            0.0, min(1.0, _number(values.get("minimum_confidence"), 0.30))
        )
        self.minimum_area_ratio = max(
            0.0, _number(values.get("minimum_area_ratio"), 0.002)
        )
        self.anchor_switch_margin = max(
            0.0, _number(values.get("anchor_switch_margin"), 0.15)
        )
        self.anchor_switch_confirm_ms = max(
            0, _integer(values.get("anchor_switch_confirm_ms"), 2_500)
        )
        self.anchor_minimum_hold_ms = max(
            0, _integer(values.get("anchor_minimum_hold_ms"), 2_000)
        )
        self.cross_source_dedupe_iou = max(
            0.0, min(1.0, _number(values.get("cross_source_dedupe_iou"), 0.65))
        )
        self.excluded_labels = {
            _text(label).lower()
            for label in values.get("ambient_excluded_labels", ["person", "hand"])
            if _text(label)
        }

        motion = dict(values.get("motion_attention", {}))
        self.motion_enabled = bool(motion.get("enabled", True))
        self.motion_speed_enter = max(
            0.01, _number(motion.get("speed_enter_norm_per_s"), 0.20)
        )
        self.motion_speed_exit = max(
            0.0,
            min(
                self.motion_speed_enter,
                _number(motion.get("speed_exit_norm_per_s"), 0.08),
            ),
        )
        self.motion_relative_enter = max(
            0.0, _number(motion.get("relative_speed_enter_norm_per_s"), 0.10)
        )
        self.motion_relative_exit = max(
            0.0,
            min(
                self.motion_relative_enter,
                _number(motion.get("relative_speed_exit_norm_per_s"), 0.04),
            ),
        )
        self.motion_confirm_ms = max(0, _integer(motion.get("confirm_ms"), 250))
        self.motion_release_ms = max(0, _integer(motion.get("release_ms"), 700))
        self.motion_minimum_focus_ms = max(
            0, _integer(motion.get("minimum_focus_ms"), 900)
        )
        self.motion_retrigger_cooldown_ms = max(
            0, _integer(motion.get("retrigger_cooldown_ms"), 1_200)
        )
        self.motion_switch_margin = max(
            0.0, _number(motion.get("switch_margin_norm_per_s"), 0.12)
        )
        self.motion_switch_ratio = max(
            1.0, _number(motion.get("switch_min_speed_ratio"), 1.5)
        )
        self.motion_switch_confirm_ms = max(
            0, _integer(motion.get("switch_confirm_ms"), 300)
        )
        self.motion_switch_confirm_frames = max(
            1, _integer(motion.get("switch_confirm_frames"), 3)
        )
        self.motion_switch_direction_cosine = max(
            -1.0,
            min(1.0, _number(motion.get("switch_min_direction_cosine"), 0.5)),
        )
        self.motion_smoothing_alpha = max(
            0.05, min(1.0, _number(motion.get("smoothing_alpha"), 0.55))
        )
        self.motion_max_sample_gap_ms = max(
            250, _integer(motion.get("max_sample_gap_ms"), 1_200)
        )
        self.motion_max_sample_speed = max(
            self.motion_speed_enter,
            _number(motion.get("max_sample_speed_norm_per_s"), 1.5),
        )
        self.motion_max_jump_norm = max(
            0.05, _number(motion.get("max_single_jump_norm"), 0.35)
        )
        self._global_motion = GlobalMotionEstimator(
            cv2_module,
            max_width=_integer(motion.get("flow_max_width"), 320),
            minimum_points=_integer(motion.get("flow_minimum_points"), 12),
            max_gap_ms=self.motion_max_sample_gap_ms,
            minimum_inlier_ratio=_number(
                motion.get("flow_minimum_inlier_ratio"), 0.55
            ),
            ego_motion_enter_norm_s=_number(
                motion.get("ego_motion_enter_norm_per_s"), 0.06
            ),
            ego_motion_exit_norm_s=_number(
                motion.get("ego_motion_exit_norm_per_s"), 0.025
            ),
            ego_motion_settle_ms=_integer(
                motion.get("ego_motion_settle_ms"), 600
            ),
            exclusion_padding_norm=_number(
                motion.get("flow_exclusion_padding_norm"), 0.025
            ),
        )
        self.last_camera_motion = CameraMotionEstimate()

        self._memory: dict[str, _ObjectMemory] = {}
        self._current_key: str | None = None
        self._current_track_id: Any = None
        self._anchor_key: str | None = None
        self._anchor_selected_at_ms = 0
        self._challenger_key: str | None = None
        self._challenger_since_ms = 0
        self._motion_candidate_key: str | None = None
        self._motion_candidate_since_ms = 0
        self._motion_focus_key: str | None = None
        self._motion_focus_started_ms = 0
        self._motion_quiet_since_ms = 0
        self._motion_switch_key: str | None = None
        self._motion_switch_since_ms = 0
        self._motion_switch_frames = 0
        self._motion_switch_vector: tuple[float, float] | None = None
        self._motion_cooldown_until: dict[str, int] = {}
        self._explicit = False
        self._paused = False
        self._was_publishing = False
        self._clear_due = False
        self.last_decision = ObjectAttentionDecision(None, None, "initializing")
        self.person_motion_enabled = bool(values.get("person_motion_enabled", False))
        self._person_motion = _PersonMotionSelector(values) if self.person_motion_enabled else None
        self._person_output_active = False

    @property
    def current_track_id(self) -> Any:
        return self._current_track_id

    @staticmethod
    def _track_key(track: Mapping[str, Any]) -> str:
        return f"track:{track.get('track_id')}"

    @staticmethod
    def _is_live(track: Mapping[str, Any]) -> bool:
        if track.get("track_id") is None or track.get("fresh") is False:
            return False
        if _text(track.get("state") or "tracking").lower() not in {
            "tracked",
            "tracking",
            "active",
        }:
            return False
        bbox = track.get("bbox")
        if not isinstance(bbox, Mapping):
            return False
        try:
            return float(bbox["x2"]) > float(bbox["x1"]) and float(bbox["y2"]) > float(bbox["y1"])
        except (KeyError, TypeError, ValueError):
            return False

    @staticmethod
    def _center_norm(track: Mapping[str, Any]) -> tuple[float, float] | None:
        center = track.get("center_norm")
        if isinstance(center, Mapping):
            try:
                return float(center["x"]), float(center["y"])
            except (KeyError, TypeError, ValueError):
                pass
        bbox = track.get("bbox_norm")
        if isinstance(bbox, Sequence) and not isinstance(bbox, (str, bytes)) and len(bbox) >= 4:
            try:
                x1, y1, x2, y2 = (float(bbox[index]) for index in range(4))
                return (x1 + x2) * 0.5, (y1 + y2) * 0.5
            except (TypeError, ValueError):
                return None
        return None

    def prepare_command(self, command: Mapping[str, Any]) -> dict[str, Any]:
        prepared = dict(command)
        intent = _text(prepared.get("intent")).lower()
        reference = _text(prepared.get("reference")).lower()
        if (
            intent == "identify_object"
            and reference == "current"
            and prepared.get("track_id") is None
            and self._current_track_id is not None
        ):
            prepared["track_id"] = self._current_track_id
            prepared["reference_resolved_by"] = "current_object_attention"
        return prepared

    def apply_command(
        self,
        command: Mapping[str, Any],
        *,
        accepted: bool = True,
    ) -> None:
        if not accepted:
            return
        action = _text(command.get("action")).lower()
        target = _text(command.get("target")).lower()
        if action == "clear_tracking":
            if target in {"object"}:
                self._resume_ambient()
            elif target in {"visual", "all", ""}:
                self._clear_due = self._clear_due or self._was_publishing
                self._paused = True
                self._explicit = False
                self._clear_focus()
                self._clear_person_motion()
            return
        if action in self.RESUME_ACTIONS and target in {"object", "visual", "all", ""}:
            self._resume_ambient()
            return
        if action in {"track_object", "track_visual"} and target in {"object", "visual", "all"}:
            query = _text(command.get("query"))
            intent = _text(command.get("intent")).lower()
            reference = _text(command.get("reference")).lower()
            self._paused = False
            self._clear_due = self._clear_due or self._was_publishing
            self._explicit = bool(
                query
                or command.get("gesture_required")
                or intent in {"identify_object", "point_to_object", "point_to_visual"}
                or reference in {"held_by_hand", "pointing", "current"}
            )
            self._clear_focus()
            self._clear_person_motion()
            return
        if action in {"track_face", "track_gesture"}:
            self._clear_due = self._clear_due or self._was_publishing
            self._explicit = False
            self._paused = False
            self._clear_focus()

    def _clear_person_motion(self) -> None:
        self._clear_due = self._clear_due or self._person_output_active
        self._person_output_active = False
        if self._person_motion is not None:
            self._person_motion.clear()

    def _resume_ambient(self) -> None:
        self._clear_due = self._clear_due or self._was_publishing
        self._paused = False
        self._explicit = False
        self._clear_focus()
        self._clear_person_motion()

    def _clear_focus(self) -> None:
        self._current_key = None
        self._current_track_id = None
        self._anchor_key = None
        self._anchor_selected_at_ms = 0
        self._challenger_key = None
        self._challenger_since_ms = 0
        self._cancel_motion()

    def _cancel_motion(self) -> None:
        self._motion_candidate_key = None
        self._motion_candidate_since_ms = 0
        self._motion_focus_key = None
        self._motion_focus_started_ms = 0
        self._motion_quiet_since_ms = 0
        self._motion_switch_key = None
        self._motion_switch_since_ms = 0
        self._motion_switch_frames = 0
        self._motion_switch_vector = None

    def _update_motion_sample(
        self,
        memory: _ObjectMemory,
        track: Mapping[str, Any],
        now: int,
    ) -> None:
        center = self._center_norm(track)
        previous_center = memory.center_norm
        previous_at = memory.motion_sample_at_ms
        memory.center_norm = center
        memory.motion_sample_at_ms = now
        if center is None or previous_center is None or previous_at is None:
            return
        elapsed_ms = now - previous_at
        if elapsed_ms <= 0:
            return
        if elapsed_ms > self.motion_max_sample_gap_ms:
            memory.velocity_x_norm_s = 0.0
            memory.velocity_y_norm_s = 0.0
            return
        delta_x = center[0] - previous_center[0]
        delta_y = center[1] - previous_center[1]
        jump = math.hypot(delta_x, delta_y)
        elapsed_s = elapsed_ms / 1_000.0
        velocity_x = delta_x / elapsed_s
        velocity_y = delta_y / elapsed_s
        sample_speed = math.hypot(velocity_x, velocity_y)
        if jump > self.motion_max_jump_norm or sample_speed > self.motion_max_sample_speed:
            memory.velocity_x_norm_s *= 0.35
            memory.velocity_y_norm_s *= 0.35
            return
        alpha = self.motion_smoothing_alpha
        memory.velocity_x_norm_s = alpha * velocity_x + (1.0 - alpha) * memory.velocity_x_norm_s
        memory.velocity_y_norm_s = alpha * velocity_y + (1.0 - alpha) * memory.velocity_y_norm_s

    def _update_memory(
        self,
        tracks: Sequence[dict[str, Any]],
        *,
        frame_token: str | int,
        now: int,
    ) -> dict[str, dict[str, Any]]:
        by_key: dict[str, dict[str, Any]] = {}
        for track in tracks:
            if not self._is_live(track):
                continue
            key = self._track_key(track)
            by_key[key] = track
            memory = self._memory.get(key)
            if memory is None or now - memory.last_seen_ms > self.memory_ms:
                memory = _ObjectMemory(now, now)
                self._memory[key] = memory
            memory.last_seen_ms = now
            if memory.last_frame_token != frame_token:
                self._update_motion_sample(memory, track, now)
                memory.last_frame_token = frame_token
                memory.stable_frames += 1
        for key in [
            key for key, memory in self._memory.items()
            if now - memory.last_seen_ms > self.memory_ms
        ]:
            self._memory.pop(key, None)
            self._motion_cooldown_until.pop(key, None)
        return by_key

    def _eligible(self, by_key: Mapping[str, dict[str, Any]], now: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for key, track in by_key.items():
            memory = self._memory[key]
            if (_text(track.get("label")).lower() in self.excluded_labels
                    or (self.person_motion_enabled and _text(track.get("label")).lower() == "person")):
                continue
            if _number(track.get("confidence")) < self.minimum_confidence:
                continue
            if _number(track.get("area_ratio"), _number((track.get("bbox") or {}).get("area_ratio"))) < self.minimum_area_ratio:
                continue
            stable = (
                memory.stable_frames >= self.stable_frames
                and now - memory.first_seen_ms >= self.stable_ms
            )
            if stable or key == self._current_key:
                result.append(track)
        # YOLO26 and YOLOE may both describe one physical object. Ambient
        # attention prefers the stable resident track when their boxes overlap
        # heavily; explicit YOLOE commands bypass this ambient dedupe and use
        # ObjectEngine's authoritative target.
        ranked = sorted(
            result,
            key=lambda track: (
                str(track.get("source") or "").startswith("yoloe"),
                -_number(track.get("confidence")),
            ),
        )
        deduplicated: list[dict[str, Any]] = []
        for track in ranked:
            if any(
                self._bbox_iou_norm(track, kept) >= self.cross_source_dedupe_iou
                for kept in deduplicated
            ):
                continue
            deduplicated.append(track)
        return deduplicated

    @staticmethod
    def _bbox_iou_norm(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
        def values(track: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
            bbox = track.get("bbox_norm")
            if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)) or len(bbox) < 4:
                return None
            try:
                x1, y1, x2, y2 = (float(bbox[index]) for index in range(4))
                return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
            except (TypeError, ValueError):
                return None

        a, b = values(left), values(right)
        if a is None or b is None:
            return 0.0
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0.0 else 0.0

    def _quality(self, track: Mapping[str, Any], now: int) -> float:
        memory = self._memory[self._track_key(track)]
        confidence = max(0.0, min(1.0, _number(track.get("confidence"))))
        area = max(0.0, _number(track.get("area_ratio"), _number((track.get("bbox") or {}).get("area_ratio"))))
        size_quality = min(1.0, math.sqrt(area) / 0.25)
        stability = min(1.0, max(
            (now - memory.first_seen_ms) / 2_000.0,
            memory.stable_frames / max(6.0, self.stable_frames * 2.0),
        ))
        center = self._center_norm(track) or (0.5, 0.5)
        centrality = max(0.0, 1.0 - math.hypot(center[0] - 0.5, center[1] - 0.5) / 0.7072)
        return 0.40 * confidence + 0.25 * size_quality + 0.20 * stability + 0.15 * centrality

    @staticmethod
    def _median(values: Sequence[float]) -> float:
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) * 0.5

    def _camera_motion(
        self,
        tracks: Sequence[dict[str, Any]],
        flow: CameraMotionEstimate,
    ) -> CameraMotionEstimate:
        if flow.valid or flow.ego_motion_active:
            return flow
        memories = [self._memory[self._track_key(track)] for track in tracks]
        # Two boxes cannot tell "one real mover" from "one camera-induced
        # mover". Without a background affine model, require a majority of at
        # least three independently tracked objects.
        if len(memories) < 3:
            return flow
        velocity_x = self._median(
            [memory.velocity_x_norm_s for memory in memories]
        )
        velocity_y = self._median(
            [memory.velocity_y_norm_s for memory in memories]
        )
        magnitude = math.hypot(velocity_x, velocity_y)
        return CameraMotionEstimate.translation(
            velocity_x,
            velocity_y,
            ego_motion_active=(
                magnitude >= self._global_motion.ego_motion_enter_norm_s
            ),
            source="track_consensus",
        )

    def _relative_motion(
        self,
        track: Mapping[str, Any],
        camera_motion: CameraMotionEstimate,
    ) -> tuple[float, float, float]:
        memory = self._memory[self._track_key(track)]
        if not camera_motion.valid:
            return 0.0, 0.0, 0.0
        camera_x, camera_y = camera_motion.velocity_at(memory.center_norm)
        residual_x = memory.velocity_x_norm_s - camera_x
        residual_y = memory.velocity_y_norm_s - camera_y
        return (
            math.hypot(residual_x, residual_y),
            residual_x,
            residual_y,
        )
        return absolute, relative

    def _motion_priority(
        self,
        tracks: Sequence[dict[str, Any]],
        now: int,
        camera_motion: CameraMotionEstimate,
    ) -> tuple[dict[str, Any] | None, bool]:
        if not self.motion_enabled or len(tracks) < 1:
            released = self._motion_focus_key is not None
            self._cancel_motion()
            return None, released
        by_key = {self._track_key(track): track for track in tracks}
        if self._motion_focus_key is not None:
            focused = by_key.get(self._motion_focus_key)
            if focused is None:
                self._cancel_motion()
                return None, True
            current_speed, _current_x, _current_y = self._relative_motion(
                focused,
                camera_motion,
            )

            # A much faster real mover may take ownership even while the robot
            # is turning, but only with a valid background affine model and
            # persistent margin/ratio evidence.
            if camera_motion.valid:
                switch_candidates: list[
                    tuple[float, dict[str, Any], float, float]
                ] = []
                for track in tracks:
                    key = self._track_key(track)
                    if key == self._motion_focus_key:
                        continue
                    speed, residual_x, residual_y = self._relative_motion(
                        track,
                        camera_motion,
                    )
                    if (
                        speed >= self.motion_relative_enter
                        and speed >= current_speed + self.motion_switch_margin
                        and speed >= current_speed * self.motion_switch_ratio
                    ):
                        switch_candidates.append(
                            (speed, track, residual_x, residual_y)
                        )
                switch_detail = (
                    max(switch_candidates, key=lambda item: item[0])
                    if switch_candidates else None
                )
                switch_target = switch_detail[1] if switch_detail is not None else None
                focus_old_enough = (
                    now - self._motion_focus_started_ms
                    >= self.motion_minimum_focus_ms
                )
                if switch_target is not None and focus_old_enough:
                    switch_key = self._track_key(switch_target)
                    if self._motion_switch_key == switch_key:
                        previous_vector = self._motion_switch_vector
                        current_vector = (switch_detail[2], switch_detail[3])
                        coherent = True
                        if previous_vector is not None:
                            denominator = max(
                                1e-8,
                                math.hypot(*previous_vector)
                                * math.hypot(*current_vector),
                            )
                            coherent = (
                                previous_vector[0] * current_vector[0]
                                + previous_vector[1] * current_vector[1]
                            ) / denominator >= self.motion_switch_direction_cosine
                        if coherent:
                            self._motion_switch_frames += 1
                        else:
                            self._motion_switch_since_ms = now
                            self._motion_switch_frames = 1
                        self._motion_switch_vector = current_vector
                    else:
                        self._motion_switch_key = switch_key
                        self._motion_switch_since_ms = now
                        self._motion_switch_frames = 1
                        self._motion_switch_vector = (
                            switch_detail[2],
                            switch_detail[3],
                        )
                    if (
                        self._motion_switch_frames
                        >= self.motion_switch_confirm_frames
                        and now - self._motion_switch_since_ms
                        >= self.motion_switch_confirm_ms
                    ):
                        previous_key = self._motion_focus_key
                        self._motion_focus_key = switch_key
                        self._motion_focus_started_ms = now
                        self._motion_quiet_since_ms = 0
                        self._motion_switch_key = None
                        self._motion_switch_since_ms = 0
                        self._motion_switch_frames = 0
                        self._motion_switch_vector = None
                        self._motion_cooldown_until[previous_key] = (
                            now + self.motion_retrigger_cooldown_ms
                        )
                        return switch_target, False
                else:
                    self._motion_switch_key = None
                    self._motion_switch_since_ms = 0
                    self._motion_switch_frames = 0
                    self._motion_switch_vector = None

            if camera_motion.ego_motion_active or not camera_motion.valid:
                # Freeze release during self-induced motion or uncertain
                # camera evidence. Invalid affine evidence also disables the
                # switch branch above, so uncertainty can never create a new
                # owner or release the confirmed one.
                self._motion_quiet_since_ms = 0
                return focused, False

            if current_speed >= self.motion_relative_exit:
                self._motion_quiet_since_ms = 0
            elif self._motion_quiet_since_ms <= 0:
                self._motion_quiet_since_ms = now
            old_enough = now - self._motion_focus_started_ms >= self.motion_minimum_focus_ms
            quiet_enough = (
                self._motion_quiet_since_ms > 0
                and now - self._motion_quiet_since_ms >= self.motion_release_ms
            )
            if not (old_enough and quiet_enough):
                return focused, False
            released_key = self._motion_focus_key
            self._cancel_motion()
            self._motion_cooldown_until[released_key] = now + self.motion_retrigger_cooldown_ms
            return None, True

        if camera_motion.ego_motion_active or not camera_motion.valid:
            self._motion_candidate_key = None
            self._motion_candidate_since_ms = 0
            return None, False

        candidates: list[tuple[float, dict[str, Any]]] = []
        for track in tracks:
            key = self._track_key(track)
            if now < self._motion_cooldown_until.get(key, 0):
                continue
            relative, _residual_x, _residual_y = self._relative_motion(
                track,
                camera_motion,
            )
            if relative >= self.motion_relative_enter:
                candidates.append((relative, track))
        if not candidates:
            self._motion_candidate_key = None
            self._motion_candidate_since_ms = 0
            return None, False
        _, candidate = max(candidates, key=lambda item: item[0])
        key = self._track_key(candidate)
        if self._motion_candidate_key != key:
            self._motion_candidate_key = key
            self._motion_candidate_since_ms = now
            return None, False
        if now - self._motion_candidate_since_ms < self.motion_confirm_ms:
            return None, False
        self._motion_focus_key = key
        self._motion_focus_started_ms = now
        self._motion_quiet_since_ms = 0
        self._motion_candidate_key = None
        self._motion_candidate_since_ms = 0
        return candidate, False

    def _activate(
        self,
        track: dict[str, Any],
        *,
        selected_by: str,
        reason: str,
        publish: bool,
    ) -> ObjectAttentionDecision:
        self._current_key = self._track_key(track)
        self._current_track_id = track.get("track_id")
        if publish:
            self._was_publishing = True
            self._clear_due = False
            decision = ObjectAttentionDecision(
                track,
                selected_by,
                reason,
                publish=True,
            )
        elif self._was_publishing or self._clear_due:
            self._was_publishing = False
            self._clear_due = False
            decision = ObjectAttentionDecision(
                None,
                selected_by,
                reason,
                publish=True,
            )
        else:
            decision = ObjectAttentionDecision(
                None,
                selected_by,
                reason,
                publish=False,
            )
        self.last_decision = decision
        return decision

    def _none(
        self,
        selected_by: str | None,
        reason: str,
        *,
        clear_if_active: bool = True,
    ) -> ObjectAttentionDecision:
        publish_clear = bool(
            clear_if_active and (self._was_publishing or self._clear_due)
        )
        if publish_clear:
            self._was_publishing = False
            self._clear_due = False
        decision = ObjectAttentionDecision(
            None,
            selected_by,
            reason,
            publish=publish_clear,
        )
        self.last_decision = decision
        return decision

    def select(
        self,
        perception: Mapping[str, Any],
        *,
        frame: Any = None,
        camera_motion: CameraMotionEstimate | None = None,
        at_ms: int | None = None,
    ) -> ObjectAttentionDecision:
        now = int(time.time() * 1000) if at_ms is None else int(at_ms)
        tracks_value = perception.get("tracks")
        tracks = [dict(item) for item in tracks_value if isinstance(item, Mapping)] if isinstance(tracks_value, list) else []
        flow = camera_motion or self._global_motion.update(
            frame,
            now,
            exclude_boxes_norm=[
                track["bbox_norm"]
                for track in tracks
                if isinstance(track.get("bbox_norm"), Sequence)
                and not isinstance(track.get("bbox_norm"), (str, bytes))
            ],
        )
        self.last_camera_motion = flow
        frame_token: str | int = (
            perception.get("unified_frame_id")
            if perception.get("unified_frame_id") is not None
            else perception.get("frame_id", now)
        )
        by_key = self._update_memory(tracks, frame_token=frame_token, now=now)
        if not self.enabled:
            self._clear_person_motion()
            return self._none(None, "object_attention_disabled")
        if self._paused:
            self._clear_person_motion()
            return self._none(None, "object_attention_paused")

        person = (self._person_motion.select_person(perception, flow, at_ms=now)
                  if self._person_motion is not None else None)
        # Keep ordinary selection/reference state current even while the person
        # temporarily owns the published Object result. Explicit cup stays cup.
        ordinary = self._select_ordinary(perception, by_key, flow, now)
        was_person = self._person_output_active
        self._person_output_active = person is not None
        if person is not None:
            self.last_decision = person
            return person
        if was_person and ordinary.track is None and not ordinary.publish:
            ordinary = replace(ordinary, publish=True)
        self.last_decision = ordinary
        return ordinary

    def _select_ordinary(
        self, perception: Mapping[str, Any], by_key: Mapping[str, dict[str, Any]],
        flow: CameraMotionEstimate, now: int,
    ) -> ObjectAttentionDecision:
        if self._explicit:
            self._cancel_motion()
            target = perception.get("target")
            target_id = target.get("track_id") if isinstance(target, Mapping) else None
            selected = by_key.get(f"track:{target_id}") if target_id is not None else None
            if selected is None:
                return self._none("command", "explicit_object_pending")
            return self._activate(
                selected,
                selected_by="command",
                reason="explicit_object_target",
                publish=True,
            )

        if self._current_key is not None and self._current_key not in by_key:
            memory = self._memory.get(self._current_key)
            if memory is not None and now - memory.last_seen_ms <= self.loss_grace_ms:
                return self._none("ambient_object", "object_briefly_occluded")

        eligible = self._eligible(by_key, now)
        if not eligible:
            if self._current_key is not None:
                memory = self._memory.get(self._current_key)
                if memory is None or now - memory.last_seen_ms > self.loss_grace_ms:
                    self._clear_focus()
            return self._none("ambient_object", "no_stable_object")

        eligible_by_key = {self._track_key(track): track for track in eligible}
        if len(eligible) == 1:
            only = eligible[0]
            key = self._track_key(only)
            if self._anchor_key != key:
                self._anchor_key = key
                self._anchor_selected_at_ms = now

        anchor = eligible_by_key.get(self._anchor_key or "")
        if anchor is None:
            anchor = max(eligible, key=lambda item: self._quality(item, now))
            self._anchor_key = self._track_key(anchor)
            self._anchor_selected_at_ms = now
            self._challenger_key = None

        camera_motion = self._camera_motion(eligible, flow)
        self.last_camera_motion = camera_motion
        motion_target, motion_released = self._motion_priority(
            eligible,
            now,
            camera_motion,
        )
        if motion_target is not None:
            return self._activate(
                motion_target,
                selected_by="motion",
                reason="fast_object_temporary_priority",
                publish=True,
            )
        if motion_released:
            return self._activate(
                anchor,
                selected_by="ambient_object",
                reason="motion_released_to_idle",
                publish=False,
            )

        if now - self._anchor_selected_at_ms >= self.anchor_minimum_hold_ms:
            others = [track for track in eligible if self._track_key(track) != self._anchor_key]
            if others:
                best = max(others, key=lambda item: self._quality(item, now))
                if self._quality(best, now) >= self._quality(anchor, now) + self.anchor_switch_margin:
                    key = self._track_key(best)
                    if self._challenger_key != key:
                        self._challenger_key = key
                        self._challenger_since_ms = now
                    elif now - self._challenger_since_ms >= self.anchor_switch_confirm_ms:
                        self._anchor_key = key
                        self._anchor_selected_at_ms = now
                        self._challenger_key = None
                        return self._activate(
                            best,
                            selected_by="ambient_object",
                            reason="stronger_object_promoted_to_anchor",
                            publish=False,
                        )
                else:
                    self._challenger_key = None
                    self._challenger_since_ms = 0
            else:
                # Single-object scenes intentionally continue through motion
                # evaluation, but there is no alternate anchor to compare.
                self._challenger_key = None
                self._challenger_since_ms = 0

        return self._activate(
            anchor,
            selected_by="ambient_object",
            reason=(
                "single_stable_object_idle"
                if len(eligible) == 1
                else "ambient_object_idle"
            ),
            publish=False,
        )


class _PersonMotionSelector(ObjectAttentionSelector):
    """Reuse motion hysteresis on people without altering normal Object state.

    The parent supplies its single background-flow result. This policy never
    derives camera motion from moving people, and never runs another flow pass.
    """
    def __init__(self, config: Mapping[str, Any]) -> None:
        motion = {**dict(config.get("motion_attention", {})),
                  **dict(config.get("person_motion_attention", {})), "enabled": True}
        super().__init__({**dict(config), "person_motion_enabled": False,
                          "ambient_excluded_labels": [], "motion_attention": motion})

    def clear(self) -> None:
        self._clear_focus()
        self._memory.clear()
        self._motion_cooldown_until.clear()
        self._was_publishing = False
        self._clear_due = False
        self.last_decision = ObjectAttentionDecision(None, None, "person_motion_cleared")

    def _camera_motion(
        self, tracks: Sequence[dict[str, Any]], flow: CameraMotionEstimate,
    ) -> CameraMotionEstimate:
        return flow  # People must never become their own camera consensus.

    @staticmethod
    def _center_norm(track: Mapping[str, Any]) -> tuple[float, float] | None:
        # Resident bbox smoothing is for output appearance, not motion
        # measurement. Pair the unfiltered center with this frame's flow.
        center = track.get("motion_center_norm")
        if isinstance(center, Mapping):
            try:
                x, y = float(center["x"]), float(center["y"])
                if math.isfinite(x) and math.isfinite(y):
                    return x, y
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        return ObjectAttentionSelector._center_norm(track)

    def _update_motion_sample(self, memory: _ObjectMemory, track: Mapping[str, Any], now: int) -> None:
        center, previous, previous_at = self._center_norm(track), memory.center_norm, memory.motion_sample_at_ms
        memory.center_norm, memory.motion_sample_at_ms = center, now
        if center is None or previous is None or previous_at is None:
            return
        elapsed_ms = now - previous_at
        compensation = self._sample_compensation
        if elapsed_ms <= 0 or elapsed_ms > self.motion_max_sample_gap_ms or not compensation.valid:
            memory.velocity_x_norm_s = memory.velocity_y_norm_s = 0.0
            return
        elapsed = elapsed_ms / 1000.0
        camera_x, camera_y = compensation.velocity_at(previous)
        residual_x = (center[0] - previous[0]) / elapsed - camera_x
        residual_y = (center[1] - previous[1]) / elapsed - camera_y
        speed = math.hypot(residual_x, residual_y)
        if speed > self.motion_max_sample_speed or speed * elapsed > self.motion_max_jump_norm:
            memory.velocity_x_norm_s *= .35
            memory.velocity_y_norm_s *= .35
            return
        # Smooth the residual, not image speed followed by an instantaneous
        # camera subtraction: that phase mismatch invents movers during a pan.
        alpha = self.motion_smoothing_alpha
        memory.velocity_x_norm_s = alpha * residual_x + (1 - alpha) * memory.velocity_x_norm_s
        memory.velocity_y_norm_s = alpha * residual_y + (1 - alpha) * memory.velocity_y_norm_s

    def _relative_motion(self, track: Mapping[str, Any], camera_motion: CameraMotionEstimate) -> tuple[float, float, float]:
        if not camera_motion.valid:
            return 0.0, 0.0, 0.0
        memory = self._memory[self._track_key(track)]
        x, y = memory.velocity_x_norm_s, memory.velocity_y_norm_s
        return math.hypot(x, y), x, y

    def select_person(
        self, perception: Mapping[str, Any], flow: CameraMotionEstimate, *, at_ms: int,
    ) -> ObjectAttentionDecision | None:
        tracks = perception.get("tracks")
        people = [dict(track) for track in tracks if isinstance(track, Mapping)
                  and _text(track.get("label")).lower() == "person" and self._is_live(track)] if isinstance(tracks, list) else []
        if self._motion_focus_key is not None and not any(
            self._track_key(person) == self._motion_focus_key for person in people
        ):
            # A cached or held body cannot own a fresh coordinate output. A
            # later reappearance must earn motion confirmation again.
            self._clear_focus()
        live_keys = {self._track_key(person) for person in people}
        for key in list(self._memory):
            if key not in live_keys:
                self._memory.pop(key)
        trusted = flow.valid and flow.source == "background_affine"
        compensation = (replace(flow, ego_motion_active=False) if trusted else
                        CameraMotionEstimate(source="person_background_unavailable"))
        self._sample_compensation = compensation
        # Valid compensation already removes ego motion. It can establish real
        # person movement AND real stopping while the camera is still turning.
        # Invalid compensation retains the existing motion owner's hold rules.
        decision = super().select({**dict(perception), "tracks": people, "target": None},
                                  camera_motion=compensation, at_ms=at_ms)
        if decision.track is None or decision.selected_by != "motion":
            return None
        return replace(decision, selected_by="person_motion", reason="fast_person_temporary_priority")
