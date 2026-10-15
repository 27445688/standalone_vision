"""Person motion temporarily overrides Object choice using one background flow."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from unified_runtime.object_attention import CameraMotionEstimate, ObjectAttentionSelector


def track(identity, label, x, *, fresh=True, state="tracking"):
    return {"track_id": identity, "label": label, "confidence": .95, "source": "yolo26",
            "fresh": fresh, "state": state,
            "bbox": {"x1": round((x - .04) * 1000), "y1": 100,
                     "x2": round((x + .04) * 1000), "y2": 800},
            "bbox_norm": [x - .04, .1, x + .04, .8],
            "center_norm": {"x": x, "y": .45}, "area_ratio": .056}


def camera(x=0.0, *, active=False, source="background_affine"):
    return CameraMotionEstimate.translation(x, 0.0, ego_motion_active=active, source=source)


class PersonMotionAttentionTests(unittest.TestCase):
    def selector(self, *, enabled=True, motion_overrides=None):
        config = {"stable_ms": 0, "stable_frames": 1, "ambient_excluded_labels": ["person", "hand"],
                  "motion_attention": {"relative_speed_enter_norm_per_s": .1,
                      "relative_speed_exit_norm_per_s": .04, "confirm_ms": 150,
                      "minimum_focus_ms": 300, "release_ms": 200, "smoothing_alpha": 1.0,
                      "switch_margin_norm_per_s": .12, "switch_min_speed_ratio": 1.5,
                      "switch_confirm_ms": 150, "switch_confirm_frames": 3,
                      "retrigger_cooldown_ms": 400}}
        config["motion_attention"].update(motion_overrides or {})
        if enabled:
            config["person_motion_enabled"] = True
        selector = ObjectAttentionSelector(config)
        selector.apply_command({"action": "track_object", "target": "object", "query": "cup"})
        return selector

    def sample(self, selector, frame_id, at_ms, people, *, motion=None, explicit=True, mover=None):
        cup = track(1, "cup", .8)
        tracks = [cup, *people]
        if mover is not None:
            tracks.append(mover)
        perception = {"frame_id": frame_id, "unified_frame_id": frame_id,
                      "captured_at_ms": at_ms, "expires_at_ms": at_ms + 500,
                      "frame_width": 1000, "frame_height": 1000, "tracks": tracks,
                      "target": cup if explicit else None}
        return selector.select(perception, camera_motion=camera() if motion is None else motion, at_ms=at_ms)

    def acquire(self, selector):
        for frame_id, at_ms, x in ((1, 1000, .2), (2, 1100, .24), (3, 1300, .32)):
            result = self.sample(selector, frame_id, at_ms, [track(9, "person", x)])
        self.assertIsNotNone(result.track)
        self.assertEqual(result.track["track_id"], 9, "Confirmed person motion must override the explicit cup")
        return result

    def test_fast_person_overrides_explicit_cup_and_restores_it_when_stopped(self):
        selector = self.selector()
        chosen = self.acquire(selector)
        self.assertTrue(chosen.publish)
        self.assertEqual(chosen.track["label"], "person")
        self.assertEqual(chosen.track["bbox"], track(9, "person", .32)["bbox"])
        self.assertIs(selector.last_decision, chosen)
        self.assertEqual(selector.current_track_id, 1, "The underlying normal Object reference remains cup")
        self.sample(selector, 4, 1400, [track(9, "person", .32)])
        restored = self.sample(selector, 5, 1600, [track(9, "person", .32)])
        self.assertEqual(restored.track["track_id"], 1)
        self.assertEqual(restored.selected_by, "command")
        self.assertTrue(restored.publish)

    def test_world_stopped_person_releases_even_while_camera_motion_is_active(self):
        selector = self.selector()
        self.acquire(selector)
        # Person image motion equals camera-induced motion: residual speed is zero.
        self.sample(selector, 4, 1400, [track(9, "person", .34)], motion=camera(.2, active=True))
        restored = self.sample(selector, 5, 1600, [track(9, "person", .38)], motion=camera(.2, active=True))
        self.assertEqual(restored.track["label"], "cup")

    def test_accelerating_camera_alone_does_not_make_static_person_override_cup(self):
        selector = self.selector(motion_overrides={"smoothing_alpha": .55})
        for frame_id, at_ms, x, speed in ((1, 1000, .2, 0), (2, 1100, .23, .3),
                                        (3, 1200, .29, .6), (4, 1300, .38, .9),
                                        (5, 1400, .5, 1.2)):
            result = self.sample(selector, frame_id, at_ms, [track(9, "person", x)],
                                 motion=camera(speed, active=bool(speed)))
            self.assertEqual(result.track["track_id"], 1)

    def test_real_resident_smoothing_and_payload_do_not_invent_camera_only_person_motion(self):
        import numpy as np
        from types import SimpleNamespace
        from object_runtime.detector import ResidentObjectDetector
        from object_runtime.perception_builder import candidate_track_payload

        positions = iter((200, 230, 290, 380, 500))
        class FakeYolo:
            def track(self, *_args, **_kwargs):
                center = next(positions)
                box = SimpleNamespace(conf=np.array([.95]), cls=np.array([0]), id=np.array([9]),
                                      xyxy=np.array([[center - 40, 100, center + 40, 800]]))
                return [SimpleNamespace(names={0: "person"}, boxes=[box])]
        detector = ResidentObjectDetector(FakeYolo(), {"image_size": 640, "max_detections": 10,
                                                      "bbox_smoothing_alpha": .45, "_preserve_motion_center": True}, {"person"})
        selector = self.selector(motion_overrides={"smoothing_alpha": .55})
        cache = {}
        decisions = []
        for frame_id, at_ms, speed in ((1, 1000, 0), (2, 1100, .3), (3, 1200, .6),
                                     (4, 1300, .9), (5, 1400, 1.2)):
            _display, current = detector.detect(np.zeros((1000, 1000, 3), np.uint8),
                                               frame_index=frame_id, now=at_ms / 1000, track_cache=cache)
            projected = candidate_track_payload(current[0], 1000, 1000, include_motion_center=True)
            decisions.append(self.sample(selector, frame_id, at_ms, [projected],
                                         motion=camera(speed, active=bool(speed))))
        self.assertEqual([decision.track["track_id"] for decision in decisions], [1] * 5)
        self.assertEqual(projected["center_norm"]["x"], .394)
        self.assertEqual(projected["motion_center_norm"]["x"], .5)
        self.assertEqual(projected["bbox"]["x1"], 354)

    def test_uncertain_compensation_does_not_guess_that_confirmed_person_stopped(self):
        selector = self.selector()
        self.acquire(selector)
        uncertain = CameraMotionEstimate(source="insufficient_background_points")
        for frame_id, at_ms in ((4, 1400), (5, 1800), (6, 2200)):
            result = self.sample(selector, frame_id, at_ms, [track(9, "person", .32)], motion=uncertain)
            self.assertEqual(result.track["track_id"], 9)
        self.sample(selector, 7, 2400, [track(9, "person", .32)])
        restored = self.sample(selector, 8, 2600, [track(9, "person", .32)])
        self.assertEqual(restored.track["track_id"], 1)

    def test_invalid_or_person_consensus_motion_cannot_acquire_person(self):
        for motion in (CameraMotionEstimate(source="insufficient_background_points"), camera(source="track_consensus")):
            with self.subTest(source=motion.source):
                selector = self.selector()
                for frame_id, at_ms, x in ((1, 1000, .2), (2, 1100, .24), (3, 1300, .32), (4, 1500, .4)):
                    people = [track(9, "person", x), track(10, "person", .55), track(11, "person", .7)]
                    result = self.sample(selector, frame_id, at_ms, people, motion=motion)
                    self.assertEqual(result.track["track_id"], 1)

    def test_missing_hold_and_idless_people_restore_cup_without_cached_boxes(self):
        variants = ([], [track(9, "person", .4, fresh=False, state="hold")], [track(None, "person", .4)])
        for people in variants:
            with self.subTest(people=people):
                selector = self.selector()
                self.acquire(selector)
                restored = self.sample(selector, 4, 1400, people)
                self.assertEqual(restored.track["track_id"], 1)

    def test_small_challenger_speed_difference_does_not_switch_person(self):
        selector = self.selector()
        self.acquire(selector)
        for frame_id, at_ms, a, b in ((4, 1400, .36, .55), (5, 1600, .44, .635),
                                    (6, 1800, .52, .72), (7, 2000, .6, .805)):
            result = self.sample(selector, frame_id, at_ms, [track(9, "person", a), track(10, "person", b)])
            self.assertEqual(result.track["track_id"], 9)

    def test_global_stop_clears_override_and_object_resume_requires_new_confirmation(self):
        selector = self.selector()
        self.acquire(selector)
        selector.apply_command({"action": "clear_tracking", "target": "visual"})
        stopped = self.sample(selector, 4, 1400, [track(9, "person", .36)])
        self.assertIsNone(stopped.track)
        selector.apply_command({"action": "track_object", "target": "object", "query": "cup"})
        resumed = self.sample(selector, 5, 1500, [track(9, "person", .4)])
        self.assertEqual(resumed.track["track_id"], 1)

    def test_disabled_person_feature_and_nonperson_mover_preserve_existing_explicit_choice(self):
        for enabled, label in ((False, "person"), (True, "bottle")):
            with self.subTest(person_feature=enabled, moving_label=label):
                selector = self.selector(enabled=enabled)
                for frame_id, at_ms, x in ((1, 1000, .2), (2, 1100, .24), (3, 1300, .32)):
                    result = self.sample(selector, frame_id, at_ms, [track(9, label, x)])
                    self.assertEqual(result.track["track_id"], 1)

    def test_ambient_static_person_is_not_a_target_and_release_returns_to_empty(self):
        selector = self.selector()
        selector.apply_command({"action": "clear_object_tracking", "target": "object"})
        idle = self.sample(selector, 1, 1000, [track(9, "person", .2)], explicit=False)
        self.assertIsNone(idle.track)
        self.sample(selector, 2, 1100, [track(9, "person", .24)], explicit=False)
        active = self.sample(selector, 3, 1300, [track(9, "person", .32)], explicit=False)
        self.assertEqual((active.track or {}).get("track_id"), 9)
        self.sample(selector, 4, 1400, [track(9, "person", .32)], explicit=False)
        idle = self.sample(selector, 5, 1600, [track(9, "person", .32)], explicit=False)
        self.assertIsNone(idle.track)
        self.assertTrue(idle.publish)

    def test_person_policy_uses_one_background_update_per_frame(self):
        selector = self.selector()
        cup = track(1, "cup", .8)
        with patch("unified_runtime.object_attention.GlobalMotionEstimator.update", return_value=camera()) as update:
            for frame_id, at_ms, x in ((1, 1000, .2), (2, 1100, .24), (3, 1300, .32)):
                result = selector.select({"frame_id": frame_id, "tracks": [cup, track(9, "person", x)], "target": cup}, at_ms=at_ms)
            self.assertEqual((result.track or {}).get("track_id"), 9)
            self.assertEqual(update.call_count, 3)


if __name__ == "__main__":
    unittest.main()
