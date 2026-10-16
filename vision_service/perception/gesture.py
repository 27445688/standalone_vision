"""Single-finger gesture recognition (MediaPipe) for the executor's CROSS_EYES cue.

The recogniser, hand tracking, single-finger detector and start/active/stop
lifecycle are ported unchanged from the v1 gesture runtime; pointing rays are
not part of v2.  ``GestureStage`` publishes the v1 gesture message on every
inference, which the executor uses to follow the finger length ratio.
"""

from __future__ import annotations

import collections
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from vision_service.config import GestureConfig, project_path
from vision_service.outputs.messages import legacy_gesture

FINGERTIP_INDICES = (
    (4, "thumb"),
    (8, "index"),
    (12, "middle"),
    (16, "ring"),
    (20, "pinky"),
)

FINGERTIP_INDEX_BY_NAME = {name: index for index, name in FINGERTIP_INDICES}



@dataclass(frozen=True)
class GestureCommandStep:
    state: str | None
    finger: str | None
    due: bool
    actionable: bool
    blocked_until_release: bool
    stop_reason: str | None = None
    gesture_instance_id: str | None = None
    phase_seq: int | None = None


class GestureCommandLifecycle:
    """Own start/heartbeat/stop state for one camera's discrete gesture."""

    def __init__(self, heartbeat_s: float, neutral_rearm_s: float = 0.25) -> None:
        self.heartbeat_s = max(0.1, float(heartbeat_s))
        self.neutral_rearm_s = max(0.0, float(neutral_rearm_s))
        self.output_active = False
        self.output_finger: str | None = None
        self.blocked_until_release = False
        self.last_output_time = 0.0
        self.gesture_instance_id: str | None = None
        self.phase_seq = 0
        self.neutral_since: float | None = None

    def block_if_held(self, detector_active: bool, detector_valid: bool) -> None:
        if detector_active or detector_valid:
            self.blocked_until_release = True
            self.neutral_since = None

    def step(
        self,
        *,
        now: float,
        gesture_updated: bool,
        detector_active: bool,
        detector_valid: bool,
        active_finger: str | None,
        suppressed_by_pointing: bool,
        held_pose: bool | None = None,
        neutral_detected: bool | None = None,
    ) -> GestureCommandStep:
        held = bool(
            detector_active or detector_valid
            if held_pose is None
            else held_pose
        )
        neutral = bool(
            not detector_active and not detector_valid
            if neutral_detected is None
            else neutral_detected
        )
        if suppressed_by_pointing and held:
            self.blocked_until_release = True
            self.neutral_since = None
        if self.blocked_until_release and gesture_updated:
            if neutral:
                if self.neutral_since is None:
                    self.neutral_since = float(now)
                if float(now) - self.neutral_since + 1e-9 >= self.neutral_rearm_s:
                    self.blocked_until_release = False
                    self.neutral_since = None
            else:
                self.neutral_since = None

        actionable = bool(
            detector_active
            and not suppressed_by_pointing
            and not self.blocked_until_release
        )
        if actionable:
            state = "start" if not self.output_active else "active"
            finger = active_finger or self.output_finger
            due = bool(
                not self.output_active
                or float(now) - self.last_output_time >= self.heartbeat_s
            )
            if due:
                if not self.output_active:
                    self.gesture_instance_id = f"gesture_{uuid.uuid4().hex[:16]}"
                    self.phase_seq = 1
                else:
                    self.phase_seq += 1
                self.output_finger = active_finger
                self.output_active = True
                self.last_output_time = float(now)
            return GestureCommandStep(
                state=state,
                finger=finger,
                due=due,
                actionable=True,
                blocked_until_release=self.blocked_until_release,
                gesture_instance_id=self.gesture_instance_id,
                phase_seq=self.phase_seq,
            )

        if self.output_active:
            finger = self.output_finger
            instance_id = self.gesture_instance_id
            self.phase_seq += 1
            phase_seq = self.phase_seq
            self.output_active = False
            self.output_finger = None
            self.last_output_time = float(now)
            self.gesture_instance_id = None
            self.blocked_until_release = True
            self.neutral_since = float(now) if gesture_updated and neutral else None
            return GestureCommandStep(
                state="stop",
                finger=finger,
                due=True,
                actionable=False,
                blocked_until_release=self.blocked_until_release,
                stop_reason=(
                    "pointing_mode" if suppressed_by_pointing else "gesture_released"
                ),
                gesture_instance_id=instance_id,
                phase_seq=phase_seq,
            )

        return GestureCommandStep(
            state=None,
            finger=None,
            due=False,
            actionable=False,
            blocked_until_release=self.blocked_until_release,
        )


def empty_gesture() -> dict[str, Any]:
    return {
        "name": "no_hand",
        "score": 0.0,
        "fingertips": [],
        "landmarks": [],
        "handedness": "unknown",
        "handedness_score": 0.0,
        "hand_track_id": None,
        "primary_hand_track_id": None,
        "hands": [],
        **hand_size_metrics([], None),
    }


def hand_size_metrics(
    landmarks: list[dict[str, Any]],
    active_finger: str | None,
    frame_size: tuple[int, int] | None = None,
) -> dict[str, float]:
    if len(landmarks) != 21:
        return {
            "hand_area_ratio": 0.0,
            "hand_width_ratio": 0.0,
            "hand_height_ratio": 0.0,
            "active_finger_length_ratio": 0.0,
        }
    try:
        xs = [min(1.0, max(0.0, float(item["x"]))) for item in landmarks]
        ys = [min(1.0, max(0.0, float(item["y"]))) for item in landmarks]
    except (KeyError, TypeError, ValueError):
        return hand_size_metrics([], None)
    width_ratio = max(xs) - min(xs)
    height_ratio = max(ys) - min(ys)
    finger_joints = {
        "thumb": (1, 2, 3, 4),
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    indices = finger_joints.get(str(active_finger or "").lower())
    finger_length = 0.0
    if indices:
        if frame_size is None:
            # Backward-compatible fallback when the caller has no frame shape.
            scale_x = scale_y = 1.0
        else:
            frame_width, frame_height = frame_size
            scale_x = max(1.0, float(frame_width) - 1.0)
            scale_y = max(1.0, float(frame_height) - 1.0)
        points = [(xs[index] * scale_x, ys[index] * scale_y) for index in indices]
        finger_length = sum(
            math.hypot(points[index + 1][0] - points[index][0], points[index + 1][1] - points[index][1])
            for index in range(len(points) - 1)
        ) / math.hypot(scale_x, scale_y)
    return {
        "hand_area_ratio": round(width_ratio * height_ratio, 6),
        "hand_width_ratio": round(width_ratio, 6),
        "hand_height_ratio": round(height_ratio, 6),
        "active_finger_length_ratio": round(finger_length, 6),
    }


def hand_bbox_norm(landmarks: list[dict[str, Any]], padding: float = 0.02) -> list[float] | None:
    if len(landmarks) != 21:
        return None
    try:
        xs = [float(item["x"]) for item in landmarks]
        ys = [float(item["y"]) for item in landmarks]
    except (KeyError, TypeError, ValueError):
        return None
    return [
        round(max(0.0, min(xs) - padding), 6),
        round(max(0.0, min(ys) - padding), 6),
        round(min(1.0, max(xs) + padding), 6),
        round(min(1.0, max(ys) + padding), 6),
    ]



@dataclass(slots=True)
class _HandTrackMemory:
    track_id: int
    center: tuple[float, float]
    handedness: str
    missed: int = 0


class HandTrackAssigner:
    """Associate MediaPipe hand observations with short-lived stable IDs."""

    def __init__(
        self,
        max_hands: int,
        *,
        max_missed_frames: int = 8,
        max_distance_norm: float = 0.28,
    ) -> None:
        self.max_hands = max(1, int(max_hands))
        self.max_missed_frames = max(1, int(max_missed_frames))
        self.max_distance_norm = max(0.05, float(max_distance_norm))
        self.next_track_id = 1
        self.tracks: dict[int, _HandTrackMemory] = {}

    @staticmethod
    def _center(hand: Mapping[str, Any]) -> tuple[float, float]:
        landmarks = hand.get("landmarks")
        if isinstance(landmarks, list) and len(landmarks) == 21:
            try:
                wrist = landmarks[0]
                return float(wrist["x"]), float(wrist["y"])
            except (KeyError, TypeError, ValueError):
                pass
        bbox = hand_bbox_norm(list(landmarks or []), padding=0.0)
        if bbox is not None:
            return (bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5
        return 0.5, 0.5

    @property
    def live_track_ids(self) -> set[int]:
        return set(self.tracks)

    def update(self, observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        observations = [dict(item) for item in observations[: self.max_hands]]
        centers = [self._center(item) for item in observations]
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            for index, observation in enumerate(observations):
                center = centers[index]
                distance = math.hypot(
                    center[0] - track.center[0],
                    center[1] - track.center[1],
                )
                observed_handedness = str(
                    observation.get("handedness") or "unknown"
                ).lower()
                handedness_conflict = bool(
                    track.handedness not in {"", "unknown"}
                    and observed_handedness not in {"", "unknown"}
                    and track.handedness != observed_handedness
                )
                if distance > self.max_distance_norm:
                    continue
                pairs.append(
                    (distance + (self.max_distance_norm * 0.75 if handedness_conflict else 0.0), track_id, index)
                )
        pairs.sort(key=lambda item: item[0])
        assigned_tracks: set[int] = set()
        assigned_observations: set[int] = set()
        for _cost, track_id, index in pairs:
            if track_id in assigned_tracks or index in assigned_observations:
                continue
            observation = observations[index]
            track = self.tracks[track_id]
            track.center = centers[index]
            track.handedness = str(
                observation.get("handedness") or track.handedness or "unknown"
            ).lower()
            track.missed = 0
            observation["hand_track_id"] = track_id
            assigned_tracks.add(track_id)
            assigned_observations.add(index)

        for index, observation in enumerate(observations):
            if index in assigned_observations:
                continue
            track_id = self.next_track_id
            self.next_track_id += 1
            handedness = str(observation.get("handedness") or "unknown").lower()
            self.tracks[track_id] = _HandTrackMemory(
                track_id=track_id,
                center=centers[index],
                handedness=handedness,
            )
            observation["hand_track_id"] = track_id
            assigned_tracks.add(track_id)

        for track_id, track in list(self.tracks.items()):
            if track_id in assigned_tracks:
                continue
            track.missed += 1
            if track.missed > self.max_missed_frames:
                self.tracks.pop(track_id, None)
        return observations


class GestureEngine:
    def __init__(
        self,
        model_path: Path,
        smoothing_window: int,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        num_hands: int = 1,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.vision = vision
        self.smoothing_window = max(1, int(smoothing_window))
        self.histories: dict[int, collections.deque[tuple[str, float]]] = {}
        self.hand_assigner = HandTrackAssigner(max(1, int(num_hands)))
        self.primary_hand_track_id: int | None = None
        options = vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.hand_assigner.max_hands,
            min_hand_detection_confidence=float(min_hand_detection_confidence),
            min_hand_presence_confidence=float(min_hand_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        self.timestamp_ms = -1

    def infer(self, frame: Any) -> dict[str, Any]:
        import cv2

        frame_h, frame_w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        monotonic_ms = time.monotonic_ns() // 1_000_000
        self.timestamp_ms = max(self.timestamp_ms + 1, monotonic_ms)
        result = self.recognizer.recognize_for_video(image, self.timestamp_ms)
        output = empty_gesture()
        hands: list[dict[str, Any]] = []
        result_landmarks = list(getattr(result, "hand_landmarks", None) or [])
        result_gestures = list(getattr(result, "gestures", None) or [])
        result_handedness = list(getattr(result, "handedness", None) or [])
        for hand_index, hand_landmarks in enumerate(result_landmarks):
            if not hand_landmarks:
                continue
            hand = empty_gesture()
            hand.pop("hands", None)
            hand.pop("primary_hand_track_id", None)
            if hand_index < len(result_gestures) and result_gestures[hand_index]:
                top = result_gestures[hand_index][0]
                hand["name"] = str(top.category_name or "no_hand")
                hand["score"] = float(top.score)
            landmarks = [
                {"x": float(min(1.0, max(0.0, item.x))), "y": float(min(1.0, max(0.0, item.y))), "z": float(item.z)}
                for item in hand_landmarks
            ]
            hand["landmarks"] = landmarks
            hand["fingertips"] = [
                {
                    "name": name,
                    "x": int(landmarks[index]["x"] * (frame_w - 1)),
                    "y": int(landmarks[index]["y"] * (frame_h - 1)),
                    "normalized_x": round(landmarks[index]["x"], 4),
                    "normalized_y": round(landmarks[index]["y"], 4),
                }
                for index, name in FINGERTIP_INDICES
            ]
            if hand_index < len(result_handedness) and result_handedness[hand_index]:
                try:
                    category = result_handedness[hand_index][0]
                    hand["handedness"] = str(
                        category.category_name or "unknown"
                    ).lower()
                    hand["handedness_score"] = round(float(category.score), 4)
                except (AttributeError, IndexError, TypeError, ValueError):
                    pass
            hand.update(hand_size_metrics(landmarks, None, (frame_w, frame_h)))
            hands.append(hand)

        hands = self.hand_assigner.update(hands)
        for hand in hands:
            track_id = int(hand["hand_track_id"])
            history = self.histories.setdefault(
                track_id,
                collections.deque(maxlen=self.smoothing_window),
            )
            history.append((str(hand["name"]), float(hand["score"])))
            name = collections.Counter(item[0] for item in history).most_common(1)[0][0]
            scores = [score for item_name, score in history if item_name == name]
            hand["name"] = name
            hand["score"] = sum(scores) / max(1, len(scores))
        for track_id in list(self.histories):
            if track_id not in self.hand_assigner.live_track_ids:
                self.histories.pop(track_id, None)

        by_id = {int(hand["hand_track_id"]): hand for hand in hands}
        if self.primary_hand_track_id not in by_id:
            primary = max(
                hands,
                key=lambda hand: (
                    float(hand.get("hand_area_ratio") or 0.0),
                    float(hand.get("handedness_score") or 0.0),
                    float(hand.get("score") or 0.0),
                    -int(hand.get("hand_track_id") or 0),
                ),
                default=None,
            )
            self.primary_hand_track_id = (
                int(primary["hand_track_id"]) if primary is not None else None
            )
        primary = by_id.get(self.primary_hand_track_id or -1)
        if primary is not None:
            output.update(primary)
        output["primary_hand_track_id"] = self.primary_hand_track_id
        output["hands"] = hands
        return output

    def close(self) -> None:
        self.recognizer.close()


class SingleFingerCommandDetector:
    FINGER_JOINTS = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    TIP_INDICES = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

    def __init__(self, config: dict[str, Any]) -> None:
        self.enabled = bool(config.get("enabled", True))
        self.command = str(config.get("command", "CROSS_EYES"))
        self.allowed_fingers = {str(name).strip().lower() for name in config.get("allowed_fingers", ["index", "middle"])}
        self.height_margin_ratio = float(config.get("height_margin_ratio", 0.45))
        self.minimum_straightness = float(config.get("minimum_straightness", 0.82))
        self.fold_tolerance_ratio = float(config.get("fold_tolerance_ratio", 0.18))
        self.score_threshold = float(config.get("score_threshold", 0.75))
        self.window_size = max(1, int(config.get("window_size", 4)))
        self.confirm_frames = min(self.window_size, max(1, int(config.get("confirm_frames", 3))))
        self.release_frames = max(1, int(config.get("release_frames", 3)))
        self.max_upward_deviation_deg = max(
            0.0, min(90.0, float(config.get("max_upward_deviation_deg", 30.0)))
        )
        self.minimum_hold_s = max(0.0, float(config.get("minimum_hold_s", 0.0)))
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=self.window_size)
        self.last_result: dict[str, Any] = {"valid": False, "finger": None, "score": 0.0}
        self.active = False
        self.active_finger: str | None = None
        self.active_score = 0.0
        self.release_count = 0
        self.command_active = False
        self._pose_started_at: float | None = None
        self._command_release_count = 0

    @property
    def held_pose(self) -> bool:
        """Whether a confirmed one-finger pose is still held.

        ``active`` intentionally includes a sideways index finger: ASR pointing
        uses that signal, while ``command_active`` is restricted to the
        upright pose used for the independent CROSS_EYES command.
        """

        return bool(self.active or self.last_result.get("valid"))

    def reset_confirmation(self) -> None:
        """Drop confirmation history after clear or a new command epoch."""

        self.history.clear()
        self.last_result = {"valid": False, "finger": None, "score": 0.0}
        self.active = False
        self.active_finger = None
        self.active_score = 0.0
        self.release_count = 0
        self.command_active = False
        self._pose_started_at = None
        self._command_release_count = 0

    @staticmethod
    def _point(landmarks: list[dict[str, float]], index: int) -> np.ndarray:
        item = landmarks[index]
        return np.array([float(item["x"]), float(item["y"])], dtype=np.float64)

    def _finger_score(self, finger: str, landmarks: list[dict[str, float]], palm_axis: np.ndarray, palm_length: float) -> dict[str, Any]:
        wrist = self._point(landmarks, 0)
        joint_points = [self._point(landmarks, index) for index in self.FINGER_JOINTS[finger]]
        projections = [float(np.dot(point - wrist, palm_axis)) for point in joint_points]
        direct_length = float(np.linalg.norm(joint_points[-1] - joint_points[0]))
        chain_length = sum(float(np.linalg.norm(joint_points[index + 1] - joint_points[index])) for index in range(3))
        straightness = direct_length / max(chain_length, 1e-6)
        monotonic_steps = sum(projections[index + 1] > projections[index] for index in range(3))
        extension_score = min(1.0, 0.65 * straightness + 0.35 * (monotonic_steps / 3.0))
        other_heights = [float(np.dot(self._point(landmarks, index) - wrist, palm_axis)) for name, index in self.TIP_INDICES.items() if name != finger]
        height_advantage = projections[-1] - max(other_heights)
        required_advantage = palm_length * self.height_margin_ratio
        height_score = min(1.0, max(0.0, height_advantage / max(required_advantage, 1e-6)))
        folded_checks = []
        for other_name, joints in self.FINGER_JOINTS.items():
            if other_name == finger:
                continue
            pip_height = float(np.dot(self._point(landmarks, joints[1]) - wrist, palm_axis))
            tip_height = float(np.dot(self._point(landmarks, joints[-1]) - wrist, palm_axis))
            folded_checks.append(tip_height <= pip_height + palm_length * self.fold_tolerance_ratio)
        folded_score = sum(folded_checks) / max(1, len(folded_checks))
        score = extension_score * 0.4 + height_score * 0.4 + folded_score * 0.2
        return {
            "finger": finger,
            "valid": straightness >= self.minimum_straightness and height_advantage >= required_advantage and folded_score >= 2.0 / 3.0 and score >= self.score_threshold,
            "score": round(score, 4),
            "straightness": round(straightness, 4),
            "height_advantage": round(height_advantage, 4),
            "required_advantage": round(required_advantage, 4),
            "folded_score": round(folded_score, 4),
        }

    def update(
        self,
        gesture: dict[str, Any],
        *,
        now: float | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        current_now = time.monotonic() if now is None else float(now)
        landmarks = gesture.get("landmarks", [])
        if len(landmarks) != 21:
            self.last_result = {"valid": False, "finger": None, "score": 0.0}
        else:
            wrist = self._point(landmarks, 0)
            palm_vector = self._point(landmarks, 9) - wrist
            palm_length = float(np.linalg.norm(palm_vector))
            if palm_length <= 1e-6:
                self.last_result = {"valid": False, "finger": None, "score": 0.0}
            else:
                scores = [self._finger_score(finger, landmarks, palm_vector / palm_length, palm_length) for finger in ("index", "middle") if finger in self.allowed_fingers]
                self.last_result = max(scores, key=lambda item: item["score"]) if scores else {"valid": False, "finger": None, "score": 0.0}
                if self.last_result.get("valid"):
                    selected = str(self.last_result.get("finger") or "")
                    joints = self.FINGER_JOINTS.get(selected)
                    if joints:
                        base = self._point(landmarks, joints[0])
                        tip = self._point(landmarks, joints[-1])
                        dx = float(tip[0] - base[0])
                        upward = float(base[1] - tip[1])
                        self.last_result["upward_angle_deg"] = round(
                            math.degrees(math.atan2(abs(dx), max(upward, 1e-9))),
                            4,
                        )
                        self.last_result["command_valid"] = bool(
                            upward > 0.0
                            and self.last_result["upward_angle_deg"]
                            <= self.max_upward_deviation_deg
                        )
                    else:
                        self.last_result["upward_angle_deg"] = 90.0
                        self.last_result["command_valid"] = False
                else:
                    self.last_result["upward_angle_deg"] = 90.0
                    self.last_result["command_valid"] = False
        if "upward_angle_deg" not in self.last_result:
            self.last_result["upward_angle_deg"] = 90.0
        if "command_valid" not in self.last_result:
            self.last_result["command_valid"] = False
        self.history.append(self.last_result)
        return self._resolve_command(current_now)

    def _resolve_command(self, now: float) -> dict[str, Any] | None:
        valid_items = [item for item in self.history if item.get("valid")]
        counts = collections.Counter(str(item["finger"]) for item in valid_items)
        confirmed = counts.most_common(1)[0][0] if counts and counts.most_common(1)[0][1] >= self.confirm_frames else None
        if confirmed is not None:
            self.release_count = 0
            matching = [item for item in valid_items if item.get("finger") == confirmed]
            if not self.active or self.active_finger != confirmed:
                self._pose_started_at = now
                self._command_release_count = 0
            self.active = True
            self.active_finger = confirmed
            self.active_score = round(sum(float(item["score"]) for item in matching) / len(matching), 4)
            current_is_same = bool(
                self.last_result.get("valid")
                and self.last_result.get("finger") == confirmed
            )
            upright = bool(self.last_result.get("command_valid"))
            held_long_enough = bool(
                self._pose_started_at is not None
                and now - self._pose_started_at + 1e-9 >= self.minimum_hold_s
            )
            if current_is_same and upright and held_long_enough:
                self._command_release_count = 0
                if not self.command_active:
                    self.command_active = True
                    return {
                        "command": self.command,
                        "finger": confirmed,
                        "score": self.active_score,
                        "confirm_frames": len(matching),
                        "window_size": self.window_size,
                    }
            elif self.command_active:
                self._command_release_count += 1
                if self._command_release_count >= self.release_frames:
                    self.command_active = False
                    self._command_release_count = 0
            return None
        if self.active:
            self.release_count += 1
            if self.release_count >= self.release_frames:
                self.active = False
                self.active_finger = None
                self.active_score = 0.0
                self.release_count = 0
                self.command_active = False
                self._pose_started_at = None
                self._command_release_count = 0
                self.history.clear()
        return None


@dataclass(slots=True)
class _HandState:
    detector: SingleFingerCommandDetector
    lifecycle: GestureCommandLifecycle
    raw: dict[str, Any]
    missed: int = 0


class GestureStage:
    """Runs MediaPipe at most ``max_fps`` and returns the v1 gesture message."""

    def __init__(self, config: GestureConfig, *, engine: Any | None = None) -> None:
        self.config = config
        self.single = dict(config.single_finger)
        self.engine = engine or GestureEngine(
            project_path(config.model), config.smoothing_window, config.min_hand_detection_confidence,
            config.min_hand_presence_confidence, config.min_tracking_confidence, config.num_hands)
        self.interval_s = 1.0 / max(0.1, config.max_fps)
        self.hands: dict[int, _HandState] = {}
        self.primary: int | None = None
        self._last_run = -1e9
        self.last_hands: list[dict[str, Any]] = []
        self.last_message: dict[str, Any] | None = None
        self.last_finger: str | None = None

    def _new_state(self, raw: dict[str, Any]) -> _HandState:
        return _HandState(SingleFingerCommandDetector({"enabled": True, **self.single}),
                          GestureCommandLifecycle(float(self.single.get("heartbeat_interval_s", 0.5)),
                                                  float(self.single.get("neutral_rearm_s", 0.25))),
                          dict(raw))

    def process(self, image: Any, now: float | None = None) -> dict[str, Any] | None:
        now = time.monotonic() if now is None else now
        if now - self._last_run < self.interval_s:
            return None
        self._last_run = now
        size = (int(image.shape[1]), int(image.shape[0]))
        result = self.engine.infer(image)
        self.last_hands = list(result.get("hands") or [])
        observed = {int(hand["hand_track_id"]): hand for hand in result.get("hands") or []
                    if hand.get("hand_track_id") is not None}
        for track_id, raw in observed.items():
            state = self.hands.setdefault(track_id, self._new_state(raw))
            state.raw, state.missed = dict(raw), 0
            state.detector.update(raw, now=now, frame_size=size)
        for track_id, state in self.hands.items():
            if track_id not in observed:
                state.missed += 1
                state.detector.update(empty_gesture(), now=now, frame_size=size)
        steps: dict[int, GestureCommandStep] = {}
        for track_id, state in list(self.hands.items()):
            detector = state.detector
            step = state.lifecycle.step(now=now, gesture_updated=True, detector_active=detector.command_active,
                                        detector_valid=detector.held_pose, active_finger=detector.active_finger,
                                        suppressed_by_pointing=False, held_pose=detector.held_pose,
                                        neutral_detected=not detector.held_pose)
            steps[track_id] = step
            if (state.missed > self.config.hand_state_max_missed and not detector.held_pose
                    and not state.lifecycle.output_active and not step.due):
                del self.hands[track_id]
                del steps[track_id]
        self._choose_primary(steps, result.get("primary_hand_track_id"))
        if self.primary is None or self.primary not in steps:
            self.last_message, self.last_finger = legacy_gesture("idle", 0.0), None
            return self.last_message
        state, step = self.hands[self.primary], steps[self.primary]
        finger = step.finger or state.detector.active_finger
        ratio = hand_size_metrics(state.raw.get("landmarks", []), finger, size)["active_finger_length_ratio"]
        self.last_message = legacy_gesture(step.state or ("active" if state.detector.command_active else "idle"), ratio)
        self.last_finger = finger
        return self.last_message

    def overlay(self) -> dict[str, Any]:
        """Hands (normalised landmarks) and the last command state, for the preview window."""
        gesture = (self.last_message or {}).get("gesture") or {}
        return {"state": gesture.get("state"), "finger": self.last_finger,
                "hands": [{"landmarks": hand.get("landmarks") or [], "name": hand.get("name"),
                           "score": hand.get("score")} for hand in self.last_hands]}

    def _choose_primary(self, steps: dict[int, GestureCommandStep], engine_primary: Any) -> None:
        due = [track_id for track_id, step in steps.items() if step.due]
        if due and self.primary not in due:
            self.primary = max(due, key=lambda track_id: (steps[track_id].actionable,
                                                          steps[track_id].state == "start", -track_id))
        elif self.primary not in steps:
            self.primary = int(engine_primary) if engine_primary in steps else (min(steps) if steps else None)

    def close(self) -> None:
        close = getattr(self.engine, "close", None)
        if callable(close):
            close()
