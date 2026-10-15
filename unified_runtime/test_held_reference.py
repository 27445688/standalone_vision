"""Held-reference regressions from the code audit, without model inference."""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

import numpy as np

from common.frame_packet import FramePacket
from gesture_runtime.fusion import GestureCommandStep, PointingConfirmation
from object_runtime.command_state import ObjectCommandState
from object_runtime.reference_resolver import ResidentQueryFallbackPolicy
from object_runtime.target_selector import TargetSelector
from unified_runtime.gesture_pipeline import GestureFrame, GestureHandFrame
from unified_runtime.object_engine import ObjectEngine


def candidate(track_id, box):
    x1, y1, x2, y2 = box
    return {"track_id": track_id, "class": "cup", "confidence": .99,
            "stable_confidence": .99, "bbox": tuple(box),
            "center": ((x1 + x2) / 2, (y1 + y2) / 2),
            "area": (x2 - x1) * (y2 - y1), "fresh": True,
            "source": "yolo26", "last_seen": time.monotonic()}


def engine_with(detections):
    engine = ObjectEngine.__new__(ObjectEngine)
    engine.command_state = ObjectCommandState(supported_classes={"cup"}, class_aliases={},
        force_open_vocab=False, configured_target=None, auto_motion_default=False)
    engine.selector = TargetSelector({"target_candidate_confirm_frames": 3})
    engine.pointing_confirmation = PointingConfirmation(3, .42, .08)
    engine.auto_pointing = False
    engine.track_cache = {}
    engine.track_hold_s = 1.5
    engine.minimum_area_ratio = .002
    engine.ttl_ms = 500
    engine.avoidance_threshold = .7
    engine.avoidance_excluded = {"person"}
    engine.held_reference_min_score = .15
    engine.fallback = ResidentQueryFallbackPolicy({"enabled": False}, .3)
    engine.fallback_diagnostics = {}
    engine.open_vocab = SimpleNamespace(clear=lambda: None, set_query=lambda query: None,
        update=lambda *args, **kwargs: None, last_error=None)
    engine.resident_detector = SimpleNamespace(
        detect=lambda *args, **kwargs: ([dict(item) for item in detections],
                                       [dict(item) for item in detections]))
    return engine


def gesture(boxes, frame_id):
    step = GestureCommandStep(None, None, False, False, False)
    hands = []
    for index, (x1, y1, x2, y2) in enumerate(boxes, 1):
        raw = {"landmarks": [{"x": x1, "y": y1}, {"x": x2, "y": y2}] +
               [{"x": (x1 + x2) / 2, "y": (y1 + y2) / 2}] * 19}
        hands.append(GestureHandFrame(index, raw, {}, step, None, False, True, True,
            frame_id, 1000 + frame_id * 100))
    return GestureFrame(hands[0].raw if hands else {}, {}, step, None, False, True, hands,
        frame_id, 1000 + frame_id * 100)


def process(engine, boxes, frame_id):
    packet = FramePacket("audit", frame_id, 1000 + frame_id * 100,
                         np.zeros((100, 100, 3), np.uint8))
    return engine.process(packet, gesture(boxes, frame_id))


class HeldReferenceTests(unittest.TestCase):
    def test_current_identification_keeps_explicit_track_without_a_hand(self):
        engine = engine_with([candidate(6, [75, 45, 85, 55])])
        engine.apply_command({"action": "track_object", "target": "object", "track_id": 6,
                              "intent": "identify_object", "reference": "current"})
        self.assertEqual(process(engine, [], 1).target["track_id"], 6)

    def test_pointing_keeps_distant_target_but_cannot_override_held_constraint(self):
        for reference in ("pointing", "held_by_hand"):
            with self.subTest(reference=reference):
                engine = engine_with([candidate(5, [75, 45, 85, 55])])
                engine.apply_command({"action": "track_object", "target": "object", "query": "cup",
                                      "gesture_required": True, "reference": reference})
                for frame_id in range(1, 4):
                    observed = gesture([[.05, .45, .15, .55]], frame_id)
                    observed.hands[0].pointing_pose_valid = True
                    observed.hands[0].pointing_ray = {"origin": {"x": .1, "y": .5},
                        "direction": {"x": 1., "y": 0.}, "tip_px": {"x": 10, "y": 50}}
                    result = engine.process(FramePacket("audit", frame_id, 1000 + frame_id * 100,
                        np.zeros((100, 100, 3), np.uint8)), observed)
                if reference == "pointing":
                    self.assertEqual(result.target["track_id"], 5)
                else:
                    self.assertIsNone(result.target)

    def test_far_cup_is_not_held_even_after_three_frames(self):
        engine = engine_with([candidate(5, [75, 45, 85, 55])])
        engine.apply_command({"action": "track_object", "target": "object",
                              "query": "cup", "reference": "held_by_hand"})
        for frame_id in range(1, 4):
            result = process(engine, [[.05, .45, .15, .55]], frame_id)
        self.assertIsNone(result.target)

    def test_middle_cup_is_not_identified_as_held_by_separate_hands(self):
        engine = engine_with([candidate(6, [45, 45, 55, 55])])
        engine.apply_command({"action": "track_object", "target": "object",
                              "intent": "identify_object", "reference": "held_by_hand"})
        result = process(engine, [[.05, .45, .15, .55], [.85, .45, .95, .55]], 1)
        self.assertIsNone(result.target)
        self.assertEqual(result.perception["identification"]["state"], "ambiguous")

    def test_genuine_held_target_is_revoked_when_hand_moves_away(self):
        engine = engine_with([candidate(5, [5, 45, 15, 55])])
        engine.apply_command({"action": "track_object", "target": "object",
                              "query": "cup", "reference": "held_by_hand"})
        for frame_id in range(1, 4):
            result = process(engine, [[.05, .45, .15, .55]], frame_id)
        self.assertEqual(result.target["track_id"], 5)
        self.assertEqual(result.target["held_reference_hand_track_id"], 1)
        self.assertIsNone(process(engine, [[.85, .45, .95, .55]], 4).target)

    def test_two_genuinely_held_objects_remain_ambiguous_for_identification(self):
        engine = engine_with([candidate(5, [5, 45, 15, 55]), candidate(6, [85, 45, 95, 55])])
        engine.apply_command({"action": "track_object", "target": "object",
                              "intent": "identify_object", "reference": "held_by_hand"})
        result = process(engine, [[.05, .45, .15, .55], [.85, .45, .95, .55]], 1)
        self.assertIsNone(result.target)
        self.assertEqual(result.perception["identification"]["reason"], "held_candidates_multiple")


if __name__ == "__main__":
    unittest.main()
