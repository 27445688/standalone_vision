"""Real main + real ObjectAttention: Face stays live while Object follows person."""
from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from unified_runtime import test_independent_publication as fixture
from unified_runtime.object_attention import CameraMotionEstimate, ObjectAttentionSelector


class MainPersonMotionTests(unittest.TestCase):
    def test_person_motion_transitions_empty_person_empty_without_revoking_face(self):
        positions = [.4, .44, .48, .52, .52, .52, .52, .52]
        clock = {"time_ms": int(time.time() * 1000), "frame": 0}
        selected = []

        class TimedCapture(fixture._Capture):
            def read(self):
                self.last_frame_sequence += 1
                clock["frame"] = self.last_frame_sequence
                clock["time_ms"] += 100
                now = clock["time_ms"]
                self.last_frame_received_at_ms = self.last_frame_observed_at_ms = now
                self.last_frame_metadata = {"received_at_ms": now, "source_session_id": "main-person-test",
                    "source_frame_id": self.last_frame_sequence, "source_captured_at_ms": now,
                    "clock_synchronized": True}
                return True, self.frame.copy()

        def person_track():
            x = positions[clock["frame"] - 1]
            return {"track_id": 9, "label": "person", "confidence": .95, "source": "yolo26",
                    "fresh": True, "state": "tracking",
                    "bbox": {"x1": round((x - .05) * 100), "y1": 10,
                             "x2": round((x + .05) * 100), "y2": 90},
                    "bbox_norm": [x - .05, .1, x + .05, .9],
                    "center_norm": {"x": x, "y": .5}, "area_ratio": .08}

        def object_selector(_active_frames):
            selector = ObjectAttentionSelector({"person_motion_enabled": True,
                "stable_ms": 0, "stable_frames": 1,
                "motion_attention": {"relative_speed_enter_norm_per_s": .1,
                    "relative_speed_exit_norm_per_s": .04, "confirm_ms": 150,
                    "minimum_focus_ms": 300, "release_ms": 200, "smoothing_alpha": 1.0}})
            selected.append(selector)
            return selector

        background = CameraMotionEstimate.translation(0, 0, source="background_affine")
        harness = fixture.IndependentPublicationTests(methodName="test_idle_selected_face_and_object_both_publish_each_cycle")
        with (patch.object(fixture, "_Capture", TimedCapture),
              patch.object(fixture, "_object", side_effect=person_track),
              patch.object(fixture, "_ObjectSelector", side_effect=object_selector),
              patch.object(fixture.entrypoint.time, "time", side_effect=lambda: clock["time_ms"] / 1000),
              patch("unified_runtime.object_attention.GlobalMotionEstimator.update", return_value=background) as flow):
            emitted, publisher = harness.run_main(frames=len(positions))
        self.assertEqual(len(selected), 1)
        self.assertIsInstance(selected[0], ObjectAttentionSelector)
        self.assertEqual(flow.call_count, len(positions))
        faces = harness.messages(emitted, "face")
        objects = harness.messages(emitted, "object")
        self.assertEqual([item["frame_id"] for item in faces], list(range(1, 9)))
        self.assertTrue(all(item["payload"]["tracks"] for item in faces))
        self.assertEqual(harness.messages(emitted, "face", live=False), [])
        self.assertEqual([item["frame_id"] for item in objects], list(range(1, 9)))
        self.assertEqual([item["frame_id"] for item in objects if item["payload"]["tracks"]], [4, 5, 6])
        for item in objects:
            if item["payload"]["tracks"]:
                self.assertEqual(set(item["payload"]["tracks"][0]), {"label", "bbox"})
                self.assertEqual(item["payload"]["tracks"][0]["label"], "person")
                self.assertEqual(item["payload"]["tracks"][0]["bbox"], {"x1": 47, "y1": 10, "x2": 57, "y2": 90})
        self.assertTrue(publisher._coordinates["face"].payload["tracks"])
        self.assertEqual(publisher._coordinates["object"].payload["tracks"], [])


if __name__ == "__main__":
    unittest.main()
