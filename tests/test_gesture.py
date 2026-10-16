"""Single-finger gesture regressions ported from v1, plus GestureStage behaviour."""

from __future__ import annotations

import math
import unittest

import numpy as np

from vision_service.config import GestureConfig
from vision_service.perception.gesture import (
    GestureCommandLifecycle,
    GestureStage,
    HandTrackAssigner,
    SingleFingerCommandDetector,
    hand_bbox_norm,
    hand_size_metrics,
)


class GestureCoreTests(unittest.TestCase):
    @staticmethod
    def _landmarks() -> list[dict[str, float]]:
        return [
            {"x": 0.2 + (index % 5) * 0.1, "y": 0.2 + (index // 5) * 0.1, "z": 0.0}
            for index in range(21)
        ]

    @staticmethod
    def _single_index_landmarks(*, direction: str = "up") -> list[dict[str, float]]:
        landmarks = [
            {"x": 0.5, "y": 0.65, "z": 0.0}
            for _ in range(21)
        ]
        if direction == "up":
            landmarks[0].update(x=0.5, y=0.8)
            landmarks[9].update(x=0.5, y=0.6)
            for index, y in zip((5, 6, 7, 8), (0.55, 0.4, 0.25, 0.1)):
                landmarks[index].update(x=0.5, y=y)
            landmarks[4].update(x=0.42, y=0.65)
            for joints in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
                for index, (x, y) in zip(
                    joints,
                    ((0.5, 0.6), (0.55, 0.55), (0.57, 0.6), (0.55, 0.65)),
                ):
                    landmarks[index].update(x=x, y=y)
        else:
            landmarks[0].update(x=0.2, y=0.5)
            landmarks[9].update(x=0.4, y=0.5)
            for index, x in zip((5, 6, 7, 8), (0.35, 0.45, 0.55, 0.65)):
                landmarks[index].update(x=x, y=0.5)
            landmarks[4].update(x=0.25, y=0.5)
            for joints in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
                for index, x in zip(joints, (0.35, 0.4, 0.38, 0.35)):
                    landmarks[index].update(x=x, y=0.5)
        return landmarks

    @staticmethod
    def _single_finger_config(**overrides: float | int) -> dict[str, object]:
        config: dict[str, object] = {
            "allowed_fingers": ["index", "middle"],
            "height_margin_ratio": 0.45,
            "minimum_straightness": 0.82,
            "fold_tolerance_ratio": 0.18,
            "score_threshold": 0.75,
            "window_size": 4,
            "confirm_frames": 3,
            "release_frames": 3,
            "max_upward_deviation_deg": 30.0,
            "minimum_hold_s": 0.4,
        }
        config.update(overrides)
        return config

    def test_hand_size_metrics_use_frame_ratios(self) -> None:
        landmarks = self._landmarks()
        metrics = hand_size_metrics(landmarks, "index", (200, 100))
        self.assertAlmostEqual(metrics["hand_width_ratio"], 0.4)
        self.assertAlmostEqual(metrics["hand_height_ratio"], 0.4)
        self.assertAlmostEqual(metrics["hand_area_ratio"], 0.16)
        self.assertGreater(metrics["active_finger_length_ratio"], 0.0)
        self.assertEqual(hand_size_metrics([], "index")["hand_area_ratio"], 0.0)

    def test_two_hand_track_ids_survive_result_order_changes(self) -> None:
        assigner = HandTrackAssigner(2, max_distance_norm=0.3)

        def hand(x: float, handedness: str) -> dict[str, object]:
            landmarks = [
                {"x": x, "y": 0.5, "z": 0.0} for _ in range(21)
            ]
            return {"landmarks": landmarks, "handedness": handedness}

        first = assigner.update([hand(0.2, "left"), hand(0.8, "right")])
        left_id = first[0]["hand_track_id"]
        right_id = first[1]["hand_track_id"]
        self.assertNotEqual(left_id, right_id)

        reordered = assigner.update(
            [hand(0.76, "right"), hand(0.24, "left")]
        )
        self.assertEqual(reordered[0]["hand_track_id"], right_id)
        self.assertEqual(reordered[1]["hand_track_id"], left_id)

    def test_active_finger_length_uses_pixel_chain_over_frame_diagonal(self) -> None:
        landmarks = self._landmarks()
        for index, x in zip((5, 6, 7, 8), (0.1, 0.2, 0.3, 0.4)):
            landmarks[index].update(x=x, y=0.5)
        metrics = hand_size_metrics(landmarks, "index", (200, 100))
        expected = (0.3 * 199.0) / math.hypot(199.0, 99.0)
        self.assertAlmostEqual(metrics["active_finger_length_ratio"], expected, places=6)

    def test_active_finger_length_keeps_normalized_fallback_without_frame(self) -> None:
        landmarks = self._landmarks()
        for index, x in zip((5, 6, 7, 8), (0.1, 0.2, 0.3, 0.4)):
            landmarks[index].update(x=x, y=0.5)
        metrics = hand_size_metrics(landmarks, "index")
        self.assertAlmostEqual(
            metrics["active_finger_length_ratio"],
            0.3 / math.sqrt(2.0),
            places=6,
        )

    def test_sideways_index_is_held_but_not_cross_eyes(self) -> None:
        detector = SingleFingerCommandDetector(
            self._single_finger_config(minimum_hold_s=0.0)
        )
        gesture = {"landmarks": self._single_index_landmarks(direction="right")}
        for timestamp in (0.0, 0.1, 0.2):
            detector.update(gesture, now=timestamp, frame_size=(640, 480))
        self.assertTrue(detector.active)
        self.assertEqual(detector.active_finger, "index")
        self.assertFalse(detector.command_active)
        self.assertAlmostEqual(detector.last_result["upward_angle_deg"], 90.0)

    def test_cross_eyes_requires_consecutive_frames_and_minimum_hold(self) -> None:
        detector = SingleFingerCommandDetector(self._single_finger_config())
        gesture = {"landmarks": self._single_index_landmarks()}
        empty = {"landmarks": []}

        detector.update(gesture, now=0.0, frame_size=(640, 480))
        detector.update(gesture, now=0.1, frame_size=(640, 480))
        detector.update(empty, now=0.2, frame_size=(640, 480))
        detector.update(gesture, now=0.3, frame_size=(640, 480))
        detector.update(gesture, now=0.4, frame_size=(640, 480))
        detector.update(gesture, now=0.5, frame_size=(640, 480))
        self.assertFalse(detector.command_active)

        detector.update(gesture, now=0.69, frame_size=(640, 480))
        self.assertFalse(detector.command_active)
        activation = detector.update(
            gesture,
            now=0.7,
            frame_size=(640, 480),
        )
        self.assertTrue(detector.command_active)
        self.assertEqual(activation["command"], "CROSS_EYES")

    def test_clear_reset_drops_preconfirmation_history(self) -> None:
        detector = SingleFingerCommandDetector(
            self._single_finger_config(minimum_hold_s=0.0)
        )
        gesture = {"landmarks": self._single_index_landmarks()}
        detector.update(gesture, now=0.0, frame_size=(640, 480))
        detector.update(gesture, now=0.1, frame_size=(640, 480))
        self.assertTrue(detector.held_pose)
        detector.reset_confirmation()
        self.assertFalse(detector.command_active)
        detector.update(gesture, now=0.2, frame_size=(640, 480))
        self.assertFalse(detector.command_active)

    def test_hand_bbox_is_clamped(self) -> None:
        landmarks = self._landmarks()
        landmarks[0]["x"] = 0.0
        landmarks[-1]["y"] = 1.0
        self.assertEqual(hand_bbox_norm(landmarks), [0.0, 0.18, 0.62, 1.0])


    def test_gesture_lifecycle_emits_start_heartbeat_and_stop(self) -> None:
        lifecycle = GestureCommandLifecycle(0.5, neutral_rearm_s=0.25)
        started = lifecycle.step(
            now=10.0,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="index",
            suppressed_by_pointing=False,
        )
        self.assertEqual(started.state, "start")
        self.assertTrue(started.due)
        self.assertTrue(started.actionable)
        self.assertIsNotNone(started.gesture_instance_id)
        self.assertEqual(started.phase_seq, 1)

        held = lifecycle.step(
            now=10.2,
            gesture_updated=False,
            detector_active=True,
            detector_valid=True,
            active_finger="index",
            suppressed_by_pointing=False,
        )
        self.assertEqual(held.state, "active")
        self.assertFalse(held.due)

        heartbeat = lifecycle.step(
            now=10.5,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="index",
            suppressed_by_pointing=False,
        )
        self.assertEqual(heartbeat.state, "active")
        self.assertTrue(heartbeat.due)
        self.assertEqual(heartbeat.gesture_instance_id, started.gesture_instance_id)
        self.assertEqual(heartbeat.phase_seq, 2)

        stopped = lifecycle.step(
            now=10.6,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="index",
            suppressed_by_pointing=True,
        )
        self.assertEqual(stopped.state, "stop")
        self.assertEqual(stopped.stop_reason, "pointing_mode")
        self.assertTrue(stopped.due)
        self.assertEqual(stopped.gesture_instance_id, started.gesture_instance_id)
        self.assertEqual(stopped.phase_seq, 3)
        self.assertTrue(stopped.blocked_until_release)

    def test_gesture_lifecycle_clear_blocks_held_hand_until_release(self) -> None:
        lifecycle = GestureCommandLifecycle(0.5, neutral_rearm_s=0.1)
        started = lifecycle.step(
            now=0.9,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="middle",
            suppressed_by_pointing=False,
        )
        self.assertEqual(started.state, "start")
        lifecycle.block_if_held(True, True)
        blocked = lifecycle.step(
            now=1.0,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="middle",
            suppressed_by_pointing=False,
        )
        self.assertTrue(blocked.blocked_until_release)
        self.assertFalse(blocked.actionable)
        self.assertEqual(blocked.state, "stop")
        self.assertTrue(blocked.due)

        held = lifecycle.step(
            now=1.05,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="middle",
            suppressed_by_pointing=False,
        )
        self.assertTrue(held.blocked_until_release)
        self.assertFalse(held.due)

        released = lifecycle.step(
            now=1.1,
            gesture_updated=True,
            detector_active=False,
            detector_valid=False,
            active_finger=None,
            suppressed_by_pointing=False,
            neutral_detected=True,
        )
        self.assertTrue(released.blocked_until_release)

        rearmed = lifecycle.step(
            now=1.2,
            gesture_updated=True,
            detector_active=False,
            detector_valid=False,
            active_finger=None,
            suppressed_by_pointing=False,
            neutral_detected=True,
        )
        self.assertFalse(rearmed.blocked_until_release)

        restarted = lifecycle.step(
            now=1.3,
            gesture_updated=True,
            detector_active=True,
            detector_valid=True,
            active_finger="middle",
            suppressed_by_pointing=False,
        )
        self.assertEqual(restarted.state, "start")
        self.assertTrue(restarted.due)


if __name__ == "__main__":
    unittest.main()


class _FakeEngine:
    """Returns one scripted hand list per inference."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.closed = False

    def infer(self, _image):
        hands = self.frames.pop(0) if self.frames else []
        return {"hands": hands, "primary_hand_track_id": hands[0]["hand_track_id"] if hands else None}

    def close(self):
        self.closed = True


class GestureStageTests(unittest.TestCase):
    def _hand(self):
        return {"hand_track_id": 1, "landmarks": GestureCoreTests._single_index_landmarks(), "name": "Pointing_Up",
                "score": 0.9}

    def test_stage_publishes_start_active_then_stop_with_finger_ratio(self) -> None:
        config = GestureConfig(max_fps=1000.0, single_finger={"minimum_hold_s": 0.0, "confirm_frames": 3,
                                                              "window_size": 4, "release_frames": 3,
                                                              "heartbeat_interval_s": 0.5})
        frames = [[self._hand()]] * 6 + [[]] * 6
        stage = GestureStage(config, engine=_FakeEngine(frames))
        image = np.zeros((480, 640, 3), np.uint8)
        states = []
        for index in range(len(frames)):
            message = stage.process(image, now=index * 0.1)
            self.assertEqual(message["type"], "vision.perception")
            self.assertEqual(message["kind"], "gesture")
            states.append((message["gesture"]["state"], message["gesture"]["active_finger_length_ratio"]))
        names = [state for state, _ratio in states]
        self.assertIn("start", names)
        self.assertIn("stop", names)
        self.assertLess(names.index("start"), names.index("stop"))
        start_ratio = states[names.index("start")][1]
        self.assertGreater(start_ratio, 0.0)

    def test_stage_respects_max_fps(self) -> None:
        stage = GestureStage(GestureConfig(max_fps=10.0), engine=_FakeEngine([[]] * 5))
        image = np.zeros((10, 10, 3), np.uint8)
        self.assertIsNotNone(stage.process(image, now=1.0))
        self.assertIsNone(stage.process(image, now=1.05))
        self.assertIsNotNone(stage.process(image, now=1.11))

    def test_overlay_reports_hands_and_finger_without_changing_the_wire_message(self) -> None:
        config = GestureConfig(max_fps=1000.0, single_finger={"minimum_hold_s": 0.0, "confirm_frames": 3,
                                                              "window_size": 4, "release_frames": 3})
        stage = GestureStage(config, engine=_FakeEngine([[self._hand()]] * 4))
        image = np.zeros((480, 640, 3), np.uint8)
        for index in range(4):
            message = stage.process(image, now=index * 0.1)
        overlay = stage.overlay()
        self.assertEqual(set(message["gesture"]), {"state", "active_finger_length_ratio"})
        self.assertIn(overlay["state"], ("start", "active"))
        self.assertEqual(overlay["finger"], "index")
        self.assertEqual(len(overlay["hands"][0]["landmarks"]), 21)
        self.assertEqual(overlay["hands"][0]["name"], "Pointing_Up")

    def test_no_hands_reports_idle(self) -> None:
        stage = GestureStage(GestureConfig(max_fps=1000.0), engine=_FakeEngine([[]]))
        message = stage.process(np.zeros((10, 10, 3), np.uint8), now=0.0)
        self.assertEqual(message["gesture"], {"state": "idle", "active_finger_length_ratio": 0.0})
