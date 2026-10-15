from __future__ import annotations

import unittest

import cv2
import numpy as np

from unified_runtime.object_attention import (
    CameraMotionEstimate,
    GlobalMotionEstimator,
    ObjectAttentionSelector,
)
from unified_runtime.output_projection import compact_object


def track(
    track_id: int,
    *,
    label: str = "cup",
    confidence: float = 0.9,
    center_x: float = 0.25,
    source: str = "yolo26",
) -> dict:
    half_width = 0.08
    x1 = center_x - half_width
    x2 = center_x + half_width
    return {
        "track_id": track_id,
        "label": label,
        "confidence": confidence,
        "source": source,
        "state": "tracking",
        "fresh": True,
        "bbox": {
            "x1": int(round(x1 * 1000)),
            "y1": 200,
            "x2": int(round(x2 * 1000)),
            "y2": 500,
            "area_ratio": 0.048,
        },
        "bbox_norm": [x1, 0.2, x2, 0.5],
        "center_norm": {"x": center_x, "y": 0.35},
        "area_ratio": 0.048,
    }


def perception(frame_id: int, tracks: list[dict], target: dict | None = None) -> dict:
    value = {
        "frame_id": frame_id,
        "unified_frame_id": frame_id,
        "tracks": tracks,
    }
    if target is not None:
        value["target"] = target
    return value


STATIC_CAMERA = CameraMotionEstimate.translation(0.0, 0.0, source="test")


class ObjectAttentionTests(unittest.TestCase):
    def selector(self, **overrides) -> ObjectAttentionSelector:
        config = {
            "stable_ms": 0,
            "stable_frames": 1,
            "anchor_minimum_hold_ms": 1_000,
            "anchor_switch_confirm_ms": 10_000,
            "motion_attention": {
                "speed_enter_norm_per_s": 0.20,
                "speed_exit_norm_per_s": 0.08,
                "relative_speed_enter_norm_per_s": 0.10,
                "relative_speed_exit_norm_per_s": 0.04,
                "confirm_ms": 250,
                "release_ms": 600,
                "minimum_focus_ms": 800,
                "smoothing_alpha": 0.55,
                "max_single_jump_norm": 0.35,
            },
        }
        config.update(overrides)
        return ObjectAttentionSelector(config)

    def test_ambient_static_objects_remain_internal_and_silent(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96, center_x=0.3)
        chair = track(2, label="chair", confidence=0.82, center_x=0.7)
        decision = selector.select(perception(1, [cup, chair]), at_ms=1_000)
        self.assertIsNone(decision.track)
        self.assertFalse(decision.publish)
        self.assertEqual(selector._anchor_key, "track:1")

    def test_single_static_object_is_silent_but_single_mover_can_publish(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96, center_x=0.30)
        idle = selector.select(
            perception(1, [cup]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        self.assertIsNone(idle.track)
        self.assertFalse(idle.publish)
        candidate = selector.select(
            perception(2, [track(1, confidence=0.96, center_x=0.38)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        active = selector.select(
            perception(3, [track(1, confidence=0.96, center_x=0.50)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertFalse(candidate.publish)
        self.assertEqual(active.track["track_id"], 1)
        self.assertTrue(active.publish)

    def test_single_static_object_remains_safe_after_anchor_hold_expires(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96, center_x=0.30)
        first = selector.select(
            perception(1, [cup]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        after_hold = selector.select(
            perception(2, [cup]),
            camera_motion=STATIC_CAMERA,
            at_ms=3_000,
        )
        self.assertIsNone(first.track)
        self.assertFalse(first.publish)
        self.assertIsNone(after_hold.track)
        self.assertFalse(after_hold.publish)
        self.assertEqual(selector._anchor_key, "track:1")

    def test_scene_can_shrink_from_multiple_objects_to_one(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96, center_x=0.30)
        chair = track(2, label="chair", confidence=0.82, center_x=0.70)
        selector.select(
            perception(1, [cup, chair]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        one_left = selector.select(
            perception(2, [cup]),
            camera_motion=STATIC_CAMERA,
            at_ms=3_000,
        )
        self.assertIsNone(one_left.track)
        self.assertFalse(one_left.publish)
        self.assertEqual(selector._anchor_key, "track:1")

    def test_old_named_tracking_interface_is_authoritative(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.98, center_x=0.3)
        bottle = track(2, label="bottle", confidence=0.72, center_x=0.7)
        selector.select(perception(1, [cup, bottle]), at_ms=1_000)
        command = {
            "type": "vision.command",
            "action": "track_object",
            "target": "object",
            "query": "bottle",
        }
        selector.apply_command(command)
        selected = selector.select(
            perception(2, [cup, bottle], target=bottle),
            at_ms=1_200,
        )
        self.assertEqual(selected.track["track_id"], 2)
        self.assertEqual(selected.selected_by, "command")
        self.assertTrue(selected.publish)
        room = compact_object(
            perception(2, [cup, bottle], target=bottle),
            selected.track,
        )
        self.assertEqual(len(room["tracks"]), 1)
        self.assertEqual(room["tracks"][0]["label"], "bottle")
        self.assertNotIn("track_id", room["tracks"][0])

    def test_object_clear_restores_ambient_but_global_clear_pauses(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96, center_x=0.3)
        bottle = track(2, label="bottle", confidence=0.75, center_x=0.7)
        selector.apply_command(
            {"action": "track_object", "target": "object", "query": "bottle"}
        )
        selector.select(perception(1, [cup, bottle], target=bottle), at_ms=1_000)
        selector.apply_command({"action": "clear_tracking", "target": "object"})
        restored = selector.select(perception(2, [cup, bottle]), at_ms=1_200)
        self.assertIsNone(restored.track)
        self.assertTrue(restored.publish)
        self.assertEqual(restored.selected_by, "ambient_object")
        silent = selector.select(perception(3, [cup, bottle]), at_ms=1_300)
        self.assertIsNone(silent.track)
        self.assertFalse(silent.publish)

        selector.apply_command({"action": "clear_tracking", "target": "visual"})
        paused = selector.select(perception(4, [cup, bottle]), at_ms=1_400)
        self.assertIsNone(paused.track)
        self.assertEqual(paused.reason, "object_attention_paused")

    def test_current_identification_binds_to_attention_track(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.96)
        selector.select(perception(1, [cup]), at_ms=1_000)
        prepared = selector.prepare_command(
            {
                "action": "track_object",
                "target": "object",
                "intent": "identify_object",
                "reference": "current",
            }
        )
        self.assertEqual(prepared["track_id"], 1)

    def test_fast_object_temporarily_preempts_and_returns_to_anchor(self) -> None:
        selector = self.selector()
        anchor = track(1, confidence=0.97, center_x=0.25)
        mover = track(2, confidence=0.82, center_x=0.60)
        selector.select(
            perception(1, [anchor, mover]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        confirming = selector.select(
            perception(2, [anchor, track(2, confidence=0.82, center_x=0.68)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        moving = selector.select(
            perception(3, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertIsNone(confirming.track)
        self.assertFalse(confirming.publish)
        self.assertEqual(moving.track["track_id"], 2)
        self.assertTrue(moving.publish)
        self.assertEqual(moving.reason, "fast_object_temporary_priority")

        selector.select(
            perception(4, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_750,
        )
        selector.select(
            perception(5, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=2_050,
        )
        selector.select(
            perception(6, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=2_700,
        )
        returned = selector.select(
            perception(7, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=3_400,
        )
        self.assertIsNone(returned.track)
        self.assertTrue(returned.publish)
        self.assertEqual(returned.reason, "motion_released_to_idle")
        silent = selector.select(
            perception(8, [anchor, track(2, confidence=0.82, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=4_100,
        )
        self.assertFalse(silent.publish)

    def test_robot_follows_mover_without_static_objects_stealing_focus(self) -> None:
        selector = self.selector()
        a = track(1, label="cup", confidence=0.97, center_x=0.20)
        b = track(2, label="chair", confidence=0.85, center_x=0.50)
        mover = track(3, label="ball", confidence=0.88, center_x=0.72)
        selector.select(
            perception(1, [a, b, mover]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        selector.select(
            perception(2, [a, b, track(3, label="ball", confidence=0.88, center_x=0.79)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        acquired = selector.select(
            perception(3, [a, b, track(3, label="ball", confidence=0.88, center_x=0.90)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertEqual(acquired.track["track_id"], 3)

        # The robot pans right to follow the ball. The ball stays nearly fixed
        # in image coordinates while world-static A/B move left together.
        camera_pan = CameraMotionEstimate.translation(
            -0.40,
            0.0,
            ego_motion_active=True,
            source="test_affine",
        )
        for frame_id, at_ms, shift in (
            (4, 1_750, 0.10),
            (5, 2_000, 0.20),
            (6, 2_300, 0.30),
        ):
            decision = selector.select(
                perception(
                    frame_id,
                    [
                        track(1, label="cup", confidence=0.97, center_x=0.20 - shift),
                        track(2, label="chair", confidence=0.85, center_x=0.50 - shift),
                        track(3, label="ball", confidence=0.88, center_x=0.90),
                    ],
                ),
                camera_motion=camera_pan,
                at_ms=at_ms,
            )
            self.assertEqual(decision.track["track_id"], 3)
            self.assertEqual(decision.selected_by, "motion")

    def test_jitter_and_common_camera_motion_do_not_preempt(self) -> None:
        selector = self.selector()
        for frame_id, at_ms, first_x, second_x in (
            (1, 1_000, 0.25, 0.65),
            (2, 1_250, 0.254, 0.654),
            (3, 1_500, 0.249, 0.649),
            # Both boxes then move quickly together like a camera pan.
            (4, 1_750, 0.34, 0.74),
            (5, 2_000, 0.43, 0.83),
        ):
            camera = (
                CameraMotionEstimate.translation(
                    0.36,
                    0.0,
                    ego_motion_active=True,
                    source="test_affine",
                )
                if frame_id >= 4
                else STATIC_CAMERA
            )
            decision = selector.select(
                perception(
                    frame_id,
                    [
                        track(1, confidence=0.97, center_x=first_x),
                        track(2, confidence=0.82, center_x=second_x),
                    ],
                ),
                camera_motion=camera,
                at_ms=at_ms,
            )
            self.assertIsNone(decision.track)
            self.assertFalse(decision.publish)
            self.assertNotEqual(decision.reason, "fast_object_temporary_priority")

    def test_single_frame_cross_scene_jump_is_filtered(self) -> None:
        selector = self.selector()
        anchor = track(1, confidence=0.97, center_x=0.25)
        other = track(2, confidence=0.82, center_x=0.55)
        selector.select(
            perception(1, [anchor, other]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        jumped = selector.select(
            perception(2, [anchor, track(2, confidence=0.82, center_x=0.95)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        after = selector.select(
            perception(3, [anchor, track(2, confidence=0.82, center_x=0.95)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertIsNone(jumped.track)
        self.assertFalse(jumped.publish)
        self.assertIsNone(after.track)
        self.assertFalse(after.publish)

    def test_trustworthy_faster_real_mover_can_take_over_during_robot_turn(self) -> None:
        selector = self.selector()
        a = track(1, confidence=0.97, center_x=0.16)
        current = track(2, label="ball", confidence=0.88, center_x=0.48)
        faster = track(3, label="bottle", confidence=0.84, center_x=0.72)
        selector.select(
            perception(1, [a, current, faster]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        selector.select(
            perception(2, [a, track(2, label="ball", confidence=0.88, center_x=0.55), faster]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        acquired = selector.select(
            perception(3, [a, track(2, label="ball", confidence=0.88, center_x=0.66), faster]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertEqual(acquired.track["track_id"], 2)

        camera_pan = CameraMotionEstimate.translation(
            -0.20,
            0.0,
            ego_motion_active=True,
            source="test_affine",
        )
        # Let the original mover remain locked while the head turn stabilizes;
        # world-static tracks follow the camera affine motion.
        for frame_id, at_ms, static_shift in (
            (4, 1_750, 0.05),
            (5, 2_000, 0.10),
            (6, 2_300, 0.16),
        ):
            held = selector.select(
                perception(
                    frame_id,
                    [
                        track(1, confidence=0.97, center_x=0.16 - static_shift),
                        track(2, label="ball", confidence=0.88, center_x=0.66),
                        track(3, label="bottle", confidence=0.84, center_x=0.72 - static_shift),
                    ],
                ),
                camera_motion=camera_pan,
                at_ms=at_ms,
            )
            self.assertEqual(held.track["track_id"], 2)

        decision = acquired
        for frame_id, at_ms, fast_x in (
            (7, 2_500, 0.64),
            (8, 2_650, 0.72),
            (9, 2_850, 0.80),
            (10, 3_050, 0.88),
        ):
            decision = selector.select(
                perception(
                    frame_id,
                    [
                        track(1, confidence=0.97, center_x=0.0),
                        track(2, label="ball", confidence=0.88, center_x=0.66),
                        track(3, label="bottle", confidence=0.84, center_x=fast_x),
                    ],
                ),
                camera_motion=camera_pan,
                at_ms=at_ms,
            )
        self.assertEqual(decision.track["track_id"], 3)
        self.assertEqual(decision.selected_by, "motion")

    def test_uncertain_camera_motion_holds_owner_and_forbids_new_switch(self) -> None:
        selector = self.selector()
        anchor = track(1, confidence=0.97, center_x=0.25)
        mover = track(2, label="ball", confidence=0.88, center_x=0.60)
        selector.select(
            perception(1, [anchor, mover]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_000,
        )
        selector.select(
            perception(2, [anchor, track(2, label="ball", confidence=0.88, center_x=0.68)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_200,
        )
        acquired = selector.select(
            perception(3, [anchor, track(2, label="ball", confidence=0.88, center_x=0.80)]),
            camera_motion=STATIC_CAMERA,
            at_ms=1_500,
        )
        self.assertEqual(acquired.track["track_id"], 2)

        uncertain = CameraMotionEstimate(source="affine_low_confidence")
        for frame_id, at_ms in ((4, 2_500), (5, 3_500), (6, 4_500)):
            held = selector.select(
                perception(
                    frame_id,
                    [anchor, track(2, label="ball", confidence=0.88, center_x=0.80)],
                ),
                camera_motion=uncertain,
                at_ms=at_ms,
            )
            self.assertEqual(held.track["track_id"], 2)
            self.assertEqual(held.selected_by, "motion")

    def test_missing_object_never_projects_its_cached_coordinate(self) -> None:
        selector = self.selector(loss_grace_ms=350)
        cup = track(1, confidence=0.96)
        selector.apply_command(
            {"action": "track_object", "target": "object", "query": "cup"}
        )
        selected = selector.select(
            perception(1, [cup], target=cup),
            at_ms=1_000,
        )
        self.assertEqual(selected.track["track_id"], 1)
        self.assertTrue(selected.publish)
        missing = selector.select(perception(2, []), at_ms=1_100)
        self.assertIsNone(missing.track)
        self.assertTrue(missing.publish)
        self.assertEqual(compact_object(perception(2, []), missing.track)["tracks"], [])
        still_missing = selector.select(perception(3, []), at_ms=1_200)
        self.assertFalse(still_missing.publish)

    def test_explicit_target_cannot_be_preempted_by_motion(self) -> None:
        selector = self.selector()
        cup = track(1, confidence=0.92, center_x=0.25)
        mover = track(2, label="bottle", confidence=0.88, center_x=0.60)
        selector.apply_command(
            {"action": "track_object", "target": "object", "query": "cup"}
        )
        for frame_id, at_ms, moving_x in (
            (1, 1_000, 0.60),
            (2, 1_200, 0.70),
            (3, 1_500, 0.86),
        ):
            decision = selector.select(
                perception(
                    frame_id,
                    [cup, track(2, label="bottle", confidence=0.88, center_x=moving_x)],
                    target=cup,
                ),
                at_ms=at_ms,
            )
            self.assertEqual(decision.track["track_id"], 1)
            self.assertEqual(decision.selected_by, "command")

    def test_ambient_cross_model_duplicate_prefers_resident_track(self) -> None:
        selector = self.selector()
        resident = track(1, confidence=0.85, center_x=0.4, source="yolo26")
        duplicate = track(900000, confidence=0.96, center_x=0.405, source="yoloe_tracker")
        selected = selector.select(perception(1, [resident, duplicate]), at_ms=1_000)
        self.assertIsNone(selected.track)
        self.assertFalse(selected.publish)
        self.assertEqual(selector._anchor_key, "track:1")

    def test_background_optical_flow_estimates_camera_translation(self) -> None:
        estimator = GlobalMotionEstimator(cv2, max_width=320, minimum_points=8)
        first = np.zeros((180, 320, 3), dtype=np.uint8)
        for y in range(20, 170, 30):
            for x in range(20, 310, 40):
                cv2.circle(first, (x, y), 3, (255, 255, 255), -1)
        transform = np.asarray([[1.0, 0.0, 8.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        second = cv2.warpAffine(first, transform, (320, 180))
        self.assertFalse(estimator.update(first, 1_000).valid)
        estimate = estimator.update(second, 1_200)
        self.assertTrue(estimate.valid)
        velocity_x, velocity_y = estimate.velocity_at((0.5, 0.5))
        self.assertAlmostEqual(velocity_x, 0.125, delta=0.025)
        self.assertAlmostEqual(velocity_y, 0.0, delta=0.02)
        self.assertTrue(estimate.ego_motion_active)

    def test_background_affine_models_camera_rotation_by_position(self) -> None:
        estimator = GlobalMotionEstimator(cv2, max_width=320, minimum_points=8)
        first = np.zeros((180, 320, 3), dtype=np.uint8)
        for y in range(15, 175, 20):
            for x in range(15, 315, 25):
                cv2.circle(first, (x, y), 2, (255, 255, 255), -1)
        rotation = cv2.getRotationMatrix2D((160, 90), 3.0, 1.0)
        second = cv2.warpAffine(first, rotation, (320, 180))
        estimator.update(first, 1_000)
        estimate = estimator.update(second, 1_200)
        self.assertTrue(estimate.valid)
        left_velocity = estimate.velocity_at((0.2, 0.5))
        right_velocity = estimate.velocity_at((0.8, 0.5))
        self.assertGreater(abs(left_velocity[1] - right_velocity[1]), 0.05)


if __name__ == "__main__":
    unittest.main()
