from __future__ import annotations

import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np


STANDALONE_ROOT = Path(__file__).resolve().parent.parent
if str(STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(STANDALONE_ROOT))

from object_runtime.command_state import ObjectCommandState
from object_runtime.detector import OpenVocabularyTargetManager
from object_runtime.reference_resolver import (
    ObjectReferenceResolver,
    ResidentQueryFallbackPolicy,
)
from object_runtime.identification import resolve_reference_candidate
from object_runtime.target_selector import TargetSelector


def candidate(
    track_id: int,
    label: str,
    *,
    confidence: float = 0.9,
    bbox: tuple[int, int, int, int] = (10, 10, 30, 30),
    now: float = 10.0,
    source: str = "yolo26",
) -> dict:
    x1, y1, x2, y2 = bbox
    return {
        "class": label,
        "raw_class": label,
        "confidence": confidence,
        "stable_confidence": confidence,
        "bbox": bbox,
        "center": ((x1 + x2) // 2, (y1 + y2) // 2),
        "area": max(1, (x2 - x1) * (y2 - y1)),
        "track_id": track_id,
        "fresh": True,
        "last_seen": now,
        "motion_offset": 0.0,
        "source": source,
    }


class ReferenceResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        clock = patch("common.vision_protocol.now_ms", return_value=100)
        clock.start()
        self.addCleanup(clock.stop)
        self.resolver = ObjectReferenceResolver(
            supported_classes={"cup", "mouse", "remote", "cell phone", "keyboard"},
            class_aliases={"手机": "cell phone", "水杯": "cup"},
        )

    def test_resolves_alias_separator_and_unique_typo(self) -> None:
        self.assertEqual(self.resolver.resolve("手机").target_class, "cell phone")
        self.assertEqual(self.resolver.resolve("cell-phone").target_class, "cell phone")
        fuzzy = self.resolver.resolve("keybord")
        self.assertEqual(fuzzy.target_class, "keyboard")
        self.assertEqual(fuzzy.match_type, "fuzzy_class")

    def test_complex_description_remains_open_vocab(self) -> None:
        self.assertFalse(self.resolver.resolve("red cup").resolved)
        self.assertFalse(self.resolver.resolve("桌上左边的杯子").resolved)
        self.assertFalse(self.resolver.resolve("手里拿着的耳机").resolved)

    def test_command_state_keeps_simple_and_complex_queries_separate(self) -> None:
        state = ObjectCommandState(
            supported_classes={"cup", "keyboard"},
            class_aliases={"杯子": "cup"},
            force_open_vocab=False,
            configured_target=None,
            auto_motion_default=False,
        )
        resident = state.apply(
            {
                "action": "track_object",
                "query": "keybord",
                "request_id": "resident",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertEqual(resident.mode, "named_target")
        self.assertEqual(state.requested_target_class, "keyboard")

        open_vocab = state.apply(
            {
                "action": "track_object",
                "query": "red cup",
                "request_id": "open",
                "priority": 70,
                "issued_at_ms": 2,
            }
        )
        self.assertEqual(open_vocab.mode, "open_vocab")
        self.assertEqual(state.requested_model_query, "red cup")

        protected_attributes = state.apply(
            {
                "action": "track_object",
                "query": "红色杯子",
                "model_prompt": "cup",
                "request_id": "attributes",
                "priority": 70,
                "issued_at_ms": 3,
            }
        )
        self.assertEqual(protected_attributes.mode, "open_vocab")
        self.assertEqual(state.requested_model_query, "红色杯子")

        headphones = state.apply(
            {
                "action": "track_visual",
                "query": "手里拿着的耳机",
                "request_id": "headphones",
                "priority": 70,
                "issued_at_ms": 4,
            }
        )
        self.assertEqual(headphones.mode, "open_vocab")
        self.assertIsNone(state.requested_target_class)
        self.assertEqual(state.requested_query, "手里拿着的耳机")
        self.assertEqual(state.requested_model_query, "手里拿着的耳机")


class ResidentFallbackPolicyTests(unittest.TestCase):
    def make_policy(self) -> ResidentQueryFallbackPolicy:
        return ResidentQueryFallbackPolicy(
            {
                "resident_wait_frames": 3,
                "resident_wait_s": 0,
                "resident_match_confirm_frames": 2,
                "confusion_confirm_frames": 2,
                "confusion_min_confidence": 0.2,
                "confusion_classes": {"mouse": ["cell phone", "remote"]},
                "fallback_prompts": {"mouse": "computer mouse"},
            },
            0.3,
        )

    def test_escalates_after_resident_timeout(self) -> None:
        policy = self.make_policy()
        policy.reset("mouse", "鼠标", now=1.0)
        self.assertFalse(policy.observe([], now=1.1).should_escalate)
        self.assertFalse(policy.observe([], now=1.2).should_escalate)
        decision = policy.observe([], now=1.3)
        self.assertTrue(decision.should_escalate)
        self.assertEqual(decision.model_prompt, "computer mouse")

    def test_stable_resident_match_prevents_escalation(self) -> None:
        policy = self.make_policy()
        policy.reset("mouse", "鼠标", now=1.0)
        mouse = candidate(1, "mouse")
        policy.observe([mouse], now=1.1)
        stable = policy.observe([mouse], now=1.2)
        self.assertFalse(stable.should_escalate)
        self.assertEqual(stable.state, "resident_stable")

    def test_persistent_confuser_escalates_early(self) -> None:
        policy = self.make_policy()
        policy.reset("mouse", "鼠标", now=1.0)
        phone = candidate(2, "cell phone")
        self.assertFalse(policy.observe([phone], now=1.1).should_escalate)
        decision = policy.observe([phone], now=1.2)
        self.assertTrue(decision.should_escalate)
        self.assertEqual(decision.diagnostics["confusion_labels"], ["cell phone"])


class StableMultiObjectSelectionTests(unittest.TestCase):
    def make_selector(self) -> TargetSelector:
        return TargetSelector(
            {
                "confidence": 0.3,
                "continuation_confidence": 0.1,
                "track_hold_s": 1.0,
                "target_candidate_confirm_frames": 3,
                "target_candidate_score_margin": 0.08,
            }
        )

    @staticmethod
    def select(selector: TargetSelector, detections: list[dict], now: float = 10.0):
        return selector.select(
            current_detections=detections,
            track_cache={f"id:{item['track_id']}": item for item in detections},
            frame_size=(100, 100),
            now=now,
            minimum_area=1.0,
            requested_target_class="cup",
            requested_model_query=None,
            pointing_mode=False,
            auto_motion_enabled=False,
            open_candidate=None,
            pointing_candidate=None,
        )

    def test_single_candidate_requires_configured_confirmation(self) -> None:
        selector = self.make_selector()
        cup = candidate(1, "cup")
        first = self.select(selector, [cup])
        second = self.select(selector, [cup])
        third = self.select(selector, [cup])
        self.assertIsNone(first.target)
        self.assertIsNone(second.target)
        self.assertEqual(third.target["track_id"], 1)

    def test_close_same_class_candidates_are_ambiguous(self) -> None:
        selector = self.make_selector()
        left = candidate(1, "cup", confidence=0.9, bbox=(10, 10, 30, 30))
        right = candidate(2, "cup", confidence=0.86, bbox=(60, 10, 80, 30))
        result = self.select(selector, [left, right])
        self.assertIsNone(result.target)
        self.assertEqual(result.diagnostics["state"], "ambiguous")
        self.assertEqual(result.diagnostics["candidate_count"], 2)

    def test_locked_track_does_not_switch_on_confidence_fluctuation(self) -> None:
        selector = self.make_selector()
        current = candidate(1, "cup", confidence=0.31)
        rival = candidate(2, "cup", confidence=0.99, bbox=(60, 10, 90, 40))
        selector.active_track_id = 1
        selector.active_target_source = "named"
        selector.previous_target = current
        result = self.select(selector, [current, rival])
        self.assertEqual(result.target["track_id"], 1)

    def test_fallback_yoloe_target_is_not_filtered_by_coco_label(self) -> None:
        selector = TargetSelector({"confidence": 0.3})
        resident = candidate(1, "cell phone")
        grounded = candidate(900001, "computer mouse", source="yoloe")
        result = selector.select(
            current_detections=[resident, grounded],
            track_cache={"id:1": resident, "id:900001": grounded},
            frame_size=(100, 100),
            now=10.0,
            minimum_area=1.0,
            requested_target_class="mouse",
            requested_model_query="computer mouse",
            pointing_mode=False,
            auto_motion_enabled=False,
            open_candidate=grounded,
            pointing_candidate=None,
        )
        self.assertIs(result.target, grounded)
        self.assertEqual(resident["class"], "cell phone")
        self.assertEqual(selector.active_target_source, "open_vocab")

    def test_held_geometry_beats_nearby_high_confidence_same_class(self) -> None:
        selector = TargetSelector(
            {
                "confidence": 0.3,
                "target_candidate_confirm_frames": 1,
                "target_candidate_score_margin": 0.08,
            }
        )
        hand = [0.45, 0.05, 0.75, 0.35]
        held = candidate(
            1,
            "cell phone",
            confidence=0.40,
            bbox=(50, 10, 70, 30),
        )
        nearby_table = candidate(
            2,
            "cell phone",
            confidence=0.90,
            bbox=(30, 10, 50, 30),
        )
        for item in (held, nearby_table):
            resolution = resolve_reference_candidate(
                "held_by_hand",
                [item],
                hand_bbox=hand,
                frame_size=(100, 100),
            )
            self.assertEqual(resolution.state, "resolved")
            assert resolution.candidate is not None
            item["held_reference_score"] = resolution.candidate[
                "held_reference_score"
            ]

        result = selector.select(
            current_detections=[held, nearby_table],
            track_cache={"id:1": held, "id:2": nearby_table},
            frame_size=(100, 100),
            now=10.0,
            minimum_area=1.0,
            requested_target_class="cell phone",
            requested_model_query=None,
            pointing_mode=False,
            auto_motion_enabled=False,
            open_candidate=None,
            pointing_candidate=None,
        )
        self.assertIsNotNone(result.target)
        self.assertEqual(result.target["track_id"], 1)


class OpenVocabularyAcquisitionTests(unittest.TestCase):
    @staticmethod
    def result(confidences: list[float]) -> SimpleNamespace:
        boxes = [
            SimpleNamespace(
                conf=np.array([confidence]),
                xyxy=np.array([[10.0 + index * 40, 10.0, 30.0 + index * 40, 30.0]]),
                cls=np.array([0]),
                id=None,
            )
            for index, confidence in enumerate(confidences)
        ]
        return SimpleNamespace(names={0: "computer mouse"}, boxes=boxes, masks=None)

    def test_initial_close_candidates_remain_ambiguous(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "candidate_confirm_frames": 1,
                "candidate_score_margin": 0.08,
            },
            (100, 100),
        )

        class FakeModel:
            def predict(self, *_args, **_kwargs):
                return [OpenVocabularyAcquisitionTests.result([0.80, 0.76])]

        manager.query = "computer mouse"
        manager.applied_query = manager.query
        manager.model = FakeModel()
        selected = manager._relocalize(np.zeros((100, 100, 3), dtype=np.uint8), 1)
        self.assertIsNone(selected)
        self.assertEqual(manager.last_diagnostics["state"], "ambiguous")

    def test_held_geometry_selects_lower_confidence_candidate(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "candidate_confirm_frames": 1,
                "candidate_score_margin": 0.08,
                "held_reference_min_score": 0.15,
            },
            (100, 100),
        )

        class FakeModel:
            def predict(self, *_args, **_kwargs):
                return [OpenVocabularyAcquisitionTests.result([0.95, 0.60])]

        manager.query = "headphones"
        manager.applied_query = manager.query
        manager.model = FakeModel()
        manager.tracker_factory = None
        selected = manager._relocalize(
            np.zeros((100, 100, 3), dtype=np.uint8),
            1,
            held_reference_bbox_norm=[0.45, 0.05, 0.75, 0.35],
        )
        self.assertIsNotNone(selected)
        self.assertEqual(selected["bbox"], (50, 10, 70, 30))
        self.assertEqual(selected["confidence"], 0.60)
        self.assertGreater(selected["held_reference_score"], 0.15)

    def test_yoloe_candidate_outside_hand_reference_is_rejected(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "candidate_confirm_frames": 1,
                "held_reference_min_score": 0.15,
            },
            (100, 100),
        )

        class FakeModel:
            def predict(self, *_args, **_kwargs):
                return [OpenVocabularyAcquisitionTests.result([0.95])]

        manager.query = "headphones"
        manager.applied_query = manager.query
        manager.model = FakeModel()
        selected = manager._relocalize(
            np.zeros((100, 100, 3), dtype=np.uint8),
            1,
            held_reference_bbox_norm=[0.70, 0.70, 0.90, 0.90],
        )
        self.assertIsNone(selected)
        self.assertEqual(manager.last_diagnostics["reason"], "no_held_candidates")

    def test_held_query_waits_for_hand_before_yoloe_inference(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "candidate_confirm_frames": 1,
                "relocate_interval_frames": 8,
                "held_reference_min_score": 0.15,
            },
            (100, 100),
        )

        class CountingModel:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, *_args, **_kwargs):
                self.calls += 1
                return [OpenVocabularyAcquisitionTests.result([0.8])]

        model = CountingModel()
        manager.query = "headphones"
        manager.applied_query = manager.query
        manager.model = model
        manager.tracker_factory = None
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        self.assertIsNone(
            manager.update(
                frame,
                1,
                held_reference_required=True,
            )
        )
        self.assertEqual(model.calls, 0)
        self.assertEqual(manager.last_diagnostics["state"], "waiting_for_hand")

        selected = manager.update(
            frame,
            2,
            held_reference_bbox_norm=[0.05, 0.05, 0.35, 0.35],
            held_reference_required=True,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(model.calls, 1)
        self.assertEqual(selected["bbox"], (10, 10, 30, 30))

    def test_relocalize_miss_preserves_existing_tracker(self) -> None:
        manager = OpenVocabularyTargetManager(
            {"enabled": True, "relocate_interval_frames": 1},
            (100, 100),
        )

        class EmptyModel:
            @staticmethod
            def predict(*_args, **_kwargs):
                return [SimpleNamespace(names={}, boxes=[])]

        class MovingTracker:
            @staticmethod
            def update(_frame):
                return True, (12.0, 10.0, 20.0, 20.0)

        manager.query = "computer mouse"
        manager.applied_query = manager.query
        manager.model = EmptyModel()
        manager.last_candidate = candidate(
            900001,
            "computer mouse",
            source="yoloe",
        )
        manager.tracker = MovingTracker()
        manager.last_relocalize_frame = 0
        tracked = manager.update(np.zeros((100, 100, 3), dtype=np.uint8), 1)
        self.assertIsNotNone(tracked)
        self.assertEqual(tracked["source"], "yoloe_tracker")
        self.assertTrue(tracked["fresh"])
        self.assertEqual(manager.last_diagnostics["state"], "miss")
        self.assertTrue(manager.last_diagnostics["tracker_preserved"])

    def test_repeated_relocalize_misses_revoke_tracker_coordinate(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "relocate_interval_frames": 1,
                "max_relocalize_misses": 2,
                "max_tracker_unconfirmed_s": 0,
            },
            (100, 100),
        )

        class EmptyModel:
            @staticmethod
            def predict(*_args, **_kwargs):
                return [SimpleNamespace(names={}, boxes=[])]

        class MovingTracker:
            @staticmethod
            def update(_frame):
                return True, (12.0, 10.0, 20.0, 20.0)

        manager.query = "computer mouse"
        manager.applied_query = manager.query
        manager.model = EmptyModel()
        manager.last_candidate = candidate(
            900001,
            "computer mouse",
            source="yoloe",
        )
        manager.tracker = MovingTracker()
        manager.last_relocalize_frame = 0
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertIsNotNone(manager.update(frame, 1))
        self.assertIsNone(manager.update(frame, 2))
        self.assertIsNone(manager.tracker)
        self.assertIsNone(manager.last_candidate)
        self.assertEqual(manager.last_diagnostics["state"], "lost")
        self.assertFalse(manager.last_diagnostics["tracker_preserved"])

    def test_relocalize_does_not_teleport_existing_id_to_far_candidate(self) -> None:
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "candidate_confirm_frames": 1,
                "relocalize_max_center_distance_norm": 0.2,
                "relocalize_min_iou": 0.02,
            },
            (100, 100),
        )

        far_result = SimpleNamespace(
            names={0: "computer mouse"},
            boxes=[
                SimpleNamespace(
                    conf=np.array([0.95]),
                    xyxy=np.array([[70.0, 70.0, 90.0, 90.0]]),
                    cls=np.array([0]),
                    id=None,
                )
            ],
            masks=None,
        )

        class FarModel:
            @staticmethod
            def predict(*_args, **_kwargs):
                return [far_result]

        manager.query = "computer mouse"
        manager.applied_query = manager.query
        manager.model = FarModel()
        original = candidate(900001, "computer mouse", source="yoloe")
        manager.last_candidate = dict(original)
        selected = manager._relocalize(
            np.zeros((100, 100, 3), dtype=np.uint8),
            8,
        )
        self.assertIsNone(selected)
        self.assertEqual(manager.last_candidate["bbox"], original["bbox"])
        self.assertEqual(manager.last_diagnostics["state"], "reacquiring")
        self.assertEqual(
            manager.last_diagnostics["reason"],
            "relocalization_candidates_too_far",
        )


if __name__ == "__main__":
    unittest.main()
