from __future__ import annotations

import math
import unittest

import numpy as np

from .fusion import (
    GestureCommandLifecycle,
    HandTrackAssigner,
    PointingConfirmation,
    SingleFingerCommandDetector,
    clip_pointing_ray,
    compute_pointing_ray,
    finger_tip_norm,
    hand_bbox_norm,
    hand_size_metrics,
    is_confirmed_index_pointing,
    ray_box_score,
    ray_frame_endpoint_px,
    ray_target_intersection,
    render_hand_debug,
    should_run_gesture_inference,
    should_suppress_gesture_command,
)


class GestureFusionTests(unittest.TestCase):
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

    def test_pointing_mode_forces_inference_between_interval_frames(self) -> None:
        self.assertFalse(should_run_gesture_inference(1, 2, False))
        self.assertTrue(should_run_gesture_inference(2, 2, False))
        self.assertTrue(should_run_gesture_inference(1, 2, True))

    def test_only_confirmed_index_is_a_pointing_pose(self) -> None:
        self.assertTrue(is_confirmed_index_pointing(True, "index"))
        self.assertFalse(is_confirmed_index_pointing(False, "index"))
        self.assertFalse(is_confirmed_index_pointing(True, "middle"))

    def test_pointing_suppresses_independent_command_for_any_confirmed_finger(self) -> None:
        self.assertTrue(should_suppress_gesture_command(True, True))
        self.assertFalse(should_suppress_gesture_command(True, False))
        self.assertFalse(should_suppress_gesture_command(False, True))

    def test_sideways_index_remains_pointing_but_not_cross_eyes(self) -> None:
        detector = SingleFingerCommandDetector(
            self._single_finger_config(minimum_hold_s=0.0)
        )
        gesture = {"landmarks": self._single_index_landmarks(direction="right")}
        for timestamp in (0.0, 0.1, 0.2):
            detector.update(gesture, now=timestamp, frame_size=(640, 480))
        self.assertTrue(detector.active)
        self.assertTrue(
            is_confirmed_index_pointing(detector.active, detector.active_finger)
        )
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

    def test_finger_tip_norm_uses_selected_finger(self) -> None:
        gesture = {"landmarks": self._single_index_landmarks()}
        self.assertEqual(finger_tip_norm(gesture, "index"), {"x": 0.5, "y": 0.1})
        self.assertIsNone(finger_tip_norm(gesture, None))

    def test_hand_bbox_is_clamped(self) -> None:
        landmarks = self._landmarks()
        landmarks[0]["x"] = 0.0
        landmarks[-1]["y"] = 1.0
        self.assertEqual(hand_bbox_norm(landmarks), [0.0, 0.18, 0.62, 1.0])

    def test_pointing_ray_scores_forward_box(self) -> None:
        landmarks = self._landmarks()
        landmarks[5].update(x=0.2, y=0.5)
        landmarks[6].update(x=0.3, y=0.5)
        landmarks[8].update(x=0.4, y=0.5)
        ray = compute_pointing_ray({"landmarks": landmarks}, (1000, 1000))
        self.assertIsNotNone(ray)
        self.assertGreater(ray_box_score(ray, (600, 400, 800, 600), (1000, 1000)), 0.4)
        self.assertEqual(ray_box_score(ray, (0, 400, 100, 600), (1000, 1000)), 0.0)

    def test_pointing_confirmation_counts_same_candidate_and_resets(self) -> None:
        confirmation = PointingConfirmation(3, 0.42)
        self.assertFalse(confirmation.update(7, 0.8))
        self.assertFalse(confirmation.update(7, 0.8))
        self.assertTrue(confirmation.update(7, 0.8))
        self.assertEqual(confirmation.confirm_frames, 3)

        self.assertFalse(confirmation.update(8, 0.8))
        self.assertEqual(confirmation.candidate_id, 8)
        self.assertEqual(confirmation.confirm_frames, 1)
        self.assertFalse(confirmation.update(8, 0.2))
        self.assertIsNone(confirmation.candidate_id)
        self.assertEqual(confirmation.confirm_frames, 0)

    def test_pointing_confirmation_rejects_close_top_two_candidates(self) -> None:
        confirmation = PointingConfirmation(2, 0.42, 0.08)
        self.assertFalse(confirmation.update_ranked([(7, 0.60), (8, 0.55)]))
        self.assertEqual(confirmation.status, "ambiguous")
        self.assertIsNone(confirmation.candidate_id)
        self.assertEqual(len(confirmation.candidate_scores), 2)

        self.assertFalse(confirmation.update_ranked([(7, 0.72), (8, 0.55)]))
        self.assertEqual(confirmation.status, "confirming")
        self.assertTrue(confirmation.update_ranked([(7, 0.71), (8, 0.54)]))
        self.assertEqual(confirmation.status, "confirmed")
        self.assertEqual(confirmation.candidate_id, 7)

    @staticmethod
    def _horizontal_ray() -> dict[str, object]:
        return {
            "origin": {"x": 0.2, "y": 0.5},
            "direction": {"x": 1.0, "y": 0.0},
            "tip_px": {"x": 200, "y": 500},
        }

    def test_real_bbox_intersection_rejects_center_score_false_positive(self) -> None:
        ray = self._horizontal_ray()
        missed_box = (400, 510, 900, 800)
        self.assertGreater(ray_box_score(ray, missed_box, (1000, 1000)), 0.42)
        self.assertIsNone(
            ray_target_intersection(ray, {"bbox": missed_box}, (1000, 1000))
        )

        hit = ray_target_intersection(
            ray,
            {"bbox": (400, 400, 800, 600)},
            (1000, 1000),
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "bbox")
        self.assertAlmostEqual(hit["point_norm"]["x"], 0.4)
        self.assertAlmostEqual(hit["point_norm"]["y"], 0.5)

    def test_clipped_ray_uses_mask_then_bbox_and_inside_exit(self) -> None:
        ray = self._horizontal_ray()
        mask_target = {
            "track_id": 9,
            "bbox": (350, 300, 800, 700),
            "mask_polygon": [(500, 450), (700, 450), (700, 550), (500, 550)],
        }
        clipped = clip_pointing_ray(ray, mask_target, (1000, 1000))
        self.assertTrue(clipped["terminated"])
        self.assertEqual(clipped["clip_source"], "mask")
        self.assertEqual(clipped["hit_track_id"], 9)
        self.assertAlmostEqual(clipped["end_norm"]["x"], 0.5)

        mask_miss = dict(mask_target)
        mask_miss["mask_polygon"] = [(500, 600), (700, 600), (700, 700), (500, 700)]
        self.assertIsNone(ray_target_intersection(ray, mask_miss, (1000, 1000)))

        bbox_only = clip_pointing_ray(
            ray,
            {"track_id": 10, "bbox": (400, 400, 800, 600)},
            (1000, 1000),
        )
        self.assertEqual(bbox_only["clip_source"], "bbox")
        self.assertAlmostEqual(bbox_only["end_norm"]["x"], 0.4)

        inside_ray = {
            "origin": {"x": 0.5, "y": 0.5},
            "direction": {"x": 1.0, "y": 0.0},
            "tip_px": {"x": 500, "y": 500},
        }
        inside_hit = ray_target_intersection(
            inside_ray,
            {"bbox": (400, 400, 600, 600)},
            (1000, 1000),
        )
        self.assertAlmostEqual(inside_hit["point_norm"]["x"], 0.6)

    def test_render_uses_confirmed_endpoint_and_frame_boundary_fallback(self) -> None:
        class FakeCV2:
            FONT_HERSHEY_SIMPLEX = 0

            def __init__(self) -> None:
                self.lines: list[tuple[tuple[int, int], tuple[int, int]]] = []

            def line(self, _frame, start, end, *_args) -> None:
                self.lines.append((start, end))

            def circle(self, *_args) -> None:
                pass

            def putText(self, *_args) -> None:
                pass

        ray = {
            "origin": {"x": 0.25, "y": 0.25},
            "direction": {"x": 1.0, "y": 1.0},
            "tip_px": {"x": 50, "y": 25},
            "end_px": {"x": 120, "y": 60},
        }
        fake = FakeCV2()
        render_hand_debug(
            fake,
            np.zeros((100, 200, 3), dtype=np.uint8),
            {"landmarks": [], "fingertips": []},
            ray,
        )
        self.assertEqual(fake.lines[-1], ((50, 25), (120, 60)))

        unclipped = dict(ray)
        unclipped.pop("end_px")
        self.assertEqual(ray_frame_endpoint_px(unclipped, (200, 100)), (199, 99))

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
