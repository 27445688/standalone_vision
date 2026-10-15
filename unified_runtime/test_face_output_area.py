"""Source-pixel face area on the compact wire contract; no camera or model."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest

from unified_runtime.output_projection import (
    compact_face, compact_gesture, compact_object, with_perception_metadata,
)


def face(bbox=None, **fields):
    return {"name": None, "expression": None,
            "bbox": bbox or {"x1": 480, "y1": 200, "x2": 800, "y2": 584}, **fields}


class FaceOutputAreaTests(unittest.TestCase):
    def test_source_1280_by_960_face_is_ten_percent_and_preserves_nulls(self):
        selected = face(area_ratio=0.99)
        perception = {"tracks": [selected], "frame_width": 1280, "frame_height": 960,
                      "frame_size": [1280, 960], "analysis_frame_size": [640, 480]}
        original = deepcopy(perception)
        self.assertEqual(compact_face(perception), {
            "type": "vision.perception", "kind": "face", "tracks": [{
                "name": None, "bbox": {"x1": 480, "y1": 200, "x2": 800, "y2": 584},
                "expression": None, "area_ratio": 0.1,
            }],
        })
        self.assertEqual(perception, original)

    def test_area_changes_with_actual_source_size_including_portrait_and_square(self):
        selected = face({"x1": 10, "y1": 20, "x2": 110, "y2": 220}, area_ratio=0.1)
        for width, height in ((800, 600), (1000, 1000), (960, 1280), (1920, 1080)):
            with self.subTest(source=(width, height)):
                payload = compact_face({"frame_width": width, "frame_height": height}, selected)
                self.assertEqual(payload["tracks"][0].get("area_ratio"), round(20_000 / (width * height), 6))

    def test_frame_size_is_a_source_size_fallback_but_analysis_size_is_not(self):
        selected = face(area_ratio=0.8)
        from_size = compact_face({"frame_size": [1280, 960], "analysis_frame_size": [320, 240]}, selected)
        self.assertEqual(from_size["tracks"][0].get("area_ratio"), 0.1)
        from_pair = compact_face({"frame_width": 1280, "frame_height": 960,
                                  "frame_size": [640, 480]}, selected)
        self.assertEqual(from_pair["tracks"][0].get("area_ratio"), 0.1)

    def test_ratio_uses_final_rounded_integer_bbox_and_six_decimal_places(self):
        selected = face({"x1": .49, "y1": .49, "x2": 10.51, "y2": 20.51})
        projected = compact_face({"frame_size": [101, 103]}, selected)["tracks"][0]
        self.assertEqual(projected["bbox"], {"x1": 0, "y1": 0, "x2": 11, "y2": 21})
        self.assertEqual(projected.get("area_ratio"), round(231 / 10403, 6))
        self.assertNotEqual(projected.get("area_ratio"), round(10.02 * 20.02 / 10403, 6))

    def test_full_frame_is_one_and_projection_keeps_only_the_selected_face(self):
        full = face({"x1": 0, "y1": 0, "x2": 1280, "y2": 960}, name="Alice", expression="高兴")
        payload = compact_face({"frame_width": 1280, "frame_height": 960,
                                "tracks": [face(), full]}, full)
        self.assertEqual(len(payload["tracks"]), 1)
        self.assertEqual(payload["tracks"][0].get("area_ratio"), 1.0)
        self.assertEqual(set(payload), {"type", "kind", "tracks"})
        self.assertEqual(set(payload["tracks"][0]), {"name", "bbox", "expression", "area_ratio"})
        self.assertEqual(payload["tracks"][0]["name"], "Alice")
        self.assertEqual(payload["tracks"][0]["expression"], "高兴")

    def test_empty_and_explicit_revocation_stay_empty(self):
        empty = {"type": "vision.perception", "kind": "face", "tracks": []}
        self.assertEqual(compact_face({"frame_size": [1280, 960], "tracks": []}), empty)
        self.assertEqual(compact_face({"frame_size": [1280, 960], "tracks": [face()]}, None), empty)

    def test_offline_calls_require_an_explicit_valid_ratio_when_source_size_is_absent(self):
        projected = compact_face({}, face(area_ratio=0.123456789))
        self.assertEqual(projected["tracks"][0].get("area_ratio"), 0.123457)
        self.assertEqual(compact_face({"analysis_frame_size": [1280, 960]}, face())["tracks"], [])
        for ratio in (None, True, float("nan"), float("inf"), -0.1, 1.1, "0.1"):
            with self.subTest(ratio=ratio):
                self.assertEqual(compact_face({}, face(area_ratio=ratio))["tracks"], [])
        self.assertEqual(compact_face({}, face(area_ratio=0.0))["tracks"][0].get("area_ratio"), 0.0)

    def test_invalid_source_metadata_does_not_fall_back_to_a_claimed_ratio(self):
        for dimensions in ({"frame_width": 0, "frame_height": 960}, {"frame_width": 1280},
                           {"frame_size": [1280, -1]}, {"frame_size": [float("nan"), 960]}):
            with self.subTest(dimensions=dimensions):
                self.assertEqual(compact_face(dimensions, face(area_ratio=0.1))["tracks"], [])

    def test_invalid_or_out_of_source_bbox_is_not_a_valid_face_output(self):
        for bbox in ({"x1": 10, "y1": 10, "x2": 10, "y2": 30},
                     {"x1": 20, "y1": 10, "x2": 10, "y2": 30},
                     {"x1": -10, "y1": 10, "x2": 100, "y2": 30},
                     {"x1": 0, "y1": 0, "x2": 1281, "y2": 960},
                     {"x1": float("nan"), "y1": 0, "x2": 10, "y2": 10}):
            with self.subTest(bbox=bbox):
                try:
                    payload = compact_face({"frame_size": [1280, 960]}, face(bbox))
                except (TypeError, ValueError, OverflowError) as exc:
                    self.fail(f"Invalid face geometry should produce empty tracks: {exc}")
                self.assertEqual(payload["tracks"], [])

    def test_object_and_gesture_wire_fields_do_not_change(self):
        selected = {"label": "cup", "bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 220}, "area_ratio": .1}
        self.assertEqual(compact_object({"frame_size": [1280, 960]}, selected), {
            "type": "vision.perception", "kind": "object",
            "tracks": [{"label": "cup", "bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 220}}],
        })
        self.assertEqual(compact_gesture({"gesture": {"state": "active", "active_finger_length_ratio": .2}}), {
            "type": "vision.perception", "kind": "gesture",
            "gesture": {"state": "active", "active_finger_length_ratio": .2},
        })

    def test_v2_metadata_still_wraps_the_same_face_track(self):
        payload = compact_face({"frame_size": [1280, 960]}, face())
        packet = SimpleNamespace(camera_id="camera", frame_id=7, captured_at_ms=1000, received_at_ms=1010,
                                 width=1280, height=960, source_session_id=None, source_frame_id=None,
                                 source_captured_at_ms=None, clock_synchronized=False)
        wrapped = with_perception_metadata(payload, packet, expires_at_ms=1500)
        self.assertEqual(wrapped["protocol_version"], 2)
        self.assertEqual(wrapped["frame_size"], [1280, 960])
        self.assertEqual(wrapped["tracks"], payload["tracks"])
        self.assertEqual(wrapped["tracks"][0].get("area_ratio"), .1)
        self.assertNotIn("frame_size", payload)


if __name__ == "__main__":
    unittest.main()
