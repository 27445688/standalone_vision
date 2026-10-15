from __future__ import annotations

import sys
import unittest
from unittest.mock import patch
from pathlib import Path


STANDALONE_ROOT = Path(__file__).resolve().parent.parent
if str(STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(STANDALONE_ROOT))

from common.vision_protocol import infer_asr_route, normalize_command
from object_runtime.command_state import ObjectCommandState


class IdentificationProtocolTests(unittest.TestCase):
    def test_object_questions_do_not_become_detector_queries(self) -> None:
        cases = {
            "这是什么": "current",
            "手里拿的是什么": "held_by_hand",
            "你能看出来我手里拿的是什么吗": "held_by_hand",
            "我指的是什么": "pointing",
            "你认识这个吗": "current",
        }
        for text, reference in cases.items():
            with self.subTest(text=text):
                route = infer_asr_route(text)
                self.assertIsNotNone(route)
                self.assertEqual(route["action"], "track_object")
                self.assertEqual(route["intent"], "identify_object")
                self.assertEqual(route["target"], "object")
                self.assertEqual(route["reference"], reference)
                self.assertEqual(route["query"], "")
                self.assertIsNone(route["category_hint"])
                self.assertEqual(route["gesture_required"], reference == "pointing")

    def test_face_questions_keep_tracking_action(self) -> None:
        current = infer_asr_route("这个人是谁")
        self.assertEqual(current["action"], "track_face")
        self.assertEqual(current["intent"], "identify_face")
        self.assertEqual(current["reference"], "current")
        self.assertEqual(current["query"], "")

        pointing = infer_asr_route("我指的是谁")
        self.assertEqual(pointing["action"], "track_face")
        self.assertEqual(pointing["intent"], "identify_face")
        self.assertEqual(pointing["reference"], "pointing")
        self.assertTrue(pointing["gesture_required"])

    def test_named_held_object_still_supplies_yoloe_query(self) -> None:
        route = infer_asr_route("看我手里的耳机")
        self.assertEqual(route["action"], "track_object")
        self.assertEqual(route["intent"], "track_object")
        self.assertEqual(route["reference"], "held_by_hand")
        self.assertEqual(route["category_hint"], "耳机")
        self.assertEqual(route["query"], "耳机")

        command = normalize_command(
            {"type": "asr", "text": "看我手里的耳机", "timestamp_ms": 1_000},
            received_at_ms=1_000,
        )
        self.assertEqual(command["text"], "看我手里的耳机")
        self.assertEqual(command["reference"], "held_by_hand")
        self.assertEqual(command["category_hint"], "耳机")
        self.assertEqual(command["query"], "耳机")

    def test_structured_pure_question_is_canonicalized_without_query(self) -> None:
        command = normalize_command(
            {
                "type": "vision.command",
                "action": "track_object",
                "intent": "identify_object",
                "target": "object",
                "reference": "held_by_hand",
                "query": "手里拿的是什么",
                "text": "手里拿的是什么",
                "timestamp_ms": 2_000,
            },
            received_at_ms=2_000,
        )
        self.assertEqual(command["query"], "")
        self.assertIsNone(command["category_hint"])
        self.assertEqual(command["text"], "手里拿的是什么")


class IdentificationCommandStateTests(unittest.TestCase):
    def setUp(self) -> None:
        clock = patch("common.vision_protocol.now_ms", return_value=100)
        clock.start()
        self.addCleanup(clock.stop)

    def make_state(self) -> ObjectCommandState:
        return ObjectCommandState(
            supported_classes={"cup"},
            class_aliases={"杯子": "cup"},
            force_open_vocab=False,
            configured_target=None,
            auto_motion_default=True,
        )

    def test_pure_identification_never_starts_yoloe_or_auto_motion(self) -> None:
        state = self.make_state()
        decision = state.apply(
            {
                "action": "track_object",
                "intent": "identify_object",
                "reference": "held_by_hand",
                "query": "",
                "category_hint": None,
                "request_id": "identify-held",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.mode, "identify_object")
        self.assertTrue(state.identification_requested)
        self.assertEqual(state.reference, "held_by_hand")
        self.assertIsNone(state.category_hint)
        self.assertIsNone(state.requested_query)
        self.assertIsNone(state.requested_model_query)
        self.assertIsNone(state.requested_target_class)
        self.assertFalse(state.auto_motion_enabled)
        self.assertIsNone(decision.open_vocab_query)

    def test_current_identification_preserves_attention_track_id(self) -> None:
        state = self.make_state()
        state.apply(
            {
                "action": "track_object",
                "intent": "identify_object",
                "reference": "current",
                "track_id": 42,
                "request_id": "identify-current-42",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertEqual(state.reference_track_id, 42)

    def test_pointing_identification_keeps_reference_without_model_prompt(self) -> None:
        state = self.make_state()
        decision = state.apply(
            {
                "action": "track_object",
                "intent": "identify_object",
                "reference": "pointing",
                "gesture_required": True,
                "query": "",
                "request_id": "identify-pointing",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertTrue(state.pointing_mode)
        self.assertTrue(state.identification_requested)
        self.assertIsNone(state.requested_model_query)
        self.assertIsNone(decision.open_vocab_query)

    def test_named_held_object_keeps_open_vocabulary_path(self) -> None:
        state = self.make_state()
        decision = state.apply(
            {
                "action": "track_object",
                "intent": "track_object",
                "reference": "held_by_hand",
                "query": "耳机",
                "category_hint": "耳机",
                "request_id": "track-headphones",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertFalse(state.identification_requested)
        self.assertEqual(state.reference, "held_by_hand")
        self.assertEqual(state.category_hint, "耳机")
        self.assertEqual(state.requested_query, "耳机")
        self.assertEqual(state.requested_model_query, "耳机")
        self.assertEqual(decision.open_vocab_query, "耳机")

    def test_clear_resets_identification_fields(self) -> None:
        state = self.make_state()
        state.apply(
            {
                "action": "track_object",
                "intent": "identify_object",
                "reference": "current",
                "request_id": "identify-current",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        state.apply(
            {
                "action": "clear_tracking",
                "request_id": "clear",
                "priority": 70,
                "issued_at_ms": 2,
            }
        )
        self.assertFalse(state.identification_requested)
        self.assertEqual(state.reference, "scene")
        self.assertIsNone(state.category_hint)

    def test_identified_label_promotes_to_yoloe_tracking(self) -> None:
        state = self.make_state()
        state.apply(
            {
                "action": "track_object",
                "intent": "identify_object",
                "reference": "held_by_hand",
                "request_id": "identify",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertTrue(state.activate_identified_label("wireless earbud"))
        self.assertFalse(state.identification_requested)
        self.assertEqual(state.requested_model_query, "wireless earbud")
        self.assertEqual(state.requested_query, "wireless earbud")


if __name__ == "__main__":
    unittest.main()
