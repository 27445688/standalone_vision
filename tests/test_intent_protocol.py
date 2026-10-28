from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from tests.helpers import person
from vision_service.intent.marks import (bind_names, choose_marks, complete_sentences, draw_marks, finish,
                                         names_sentence)
from vision_service.intent.protocol import InvalidIntent, parse_intent, result_message

EXAMPLE = {
    "type": "vision.intent",
    "ts": 1793000000000,
    "data": {
        "version": 1,
        "intent_id": "vi-3f9c2a7b1d4e4a6b",
        "conversation_id": "5b0e8c1d9f2a4e7b8c6d3a1f0e9b7c2d",
        "route": "cloud",
        "question": "你看看左边有什么",
        "fresh_frame": True,
        "after_action": {"script_id": "look_left", "receipt": "finished", "wait_ms": 1380},
        "deadline_ms": 3500,
        "source": "robot_main_brain",
    },
}


def message(**data) -> str:
    return json.dumps({**EXAMPLE, "data": {**EXAMPLE["data"], **data}}, ensure_ascii=False)


class ParseIntentTests(unittest.TestCase):
    def test_the_protocol_example_parses(self) -> None:
        request = parse_intent(message(), received_ms=5000)
        self.assertEqual(request.intent_id, "vi-3f9c2a7b1d4e4a6b")
        self.assertEqual(request.conversation_id, "5b0e8c1d9f2a4e7b8c6d3a1f0e9b7c2d")
        self.assertEqual(request.route, "cloud")
        self.assertEqual(request.question, "你看看左边有什么")
        self.assertTrue(request.fresh_frame)
        self.assertEqual(request.deadline_ms, 3500)
        action = request.after_action
        self.assertEqual((action.script_id, action.receipt, action.wait_ms), ("look_left", "finished", 1380))
        self.assertEqual(request.received_ms, 5000)

    def test_other_traffic_on_the_channel_is_ignored(self) -> None:
        for text in ('{"type": "action_trigger", "data": {"script_id": "look_left"}}',
                     json.dumps({"type": "vision.intent.result", "data": {"version": 1, "intent_id": "vi-1"}}),
                     message(version=2), "not json", "[1, 2]"):
            with self.subTest(text=text[:40]):
                self.assertIsNone(parse_intent(text, received_ms=0))

    def test_bad_fields_are_rejected_with_the_intent_id(self) -> None:
        for field, value in (("route", "both"), ("fresh_frame", "true"), ("deadline_ms", 0),
                             ("deadline_ms", True), ("deadline_ms", "3500"), ("question", 12)):
            with self.subTest(field=field, value=value):
                with self.assertRaises(InvalidIntent) as caught:
                    parse_intent(message(**{field: value}), received_ms=0)
                self.assertEqual(caught.exception.intent_id, "vi-3f9c2a7b1d4e4a6b")
                self.assertIn(field, str(caught.exception))

    def test_an_intent_id_that_cannot_be_echoed_is_reported_without_one(self) -> None:
        for text in (message(intent_id=None), message(intent_id=""), message(intent_id=12),
                     json.dumps({"type": "vision.intent", "data": "look"})):
            with self.subTest(text=text[:60]):
                with self.assertRaises(InvalidIntent) as caught:
                    parse_intent(text, received_ms=0)
                self.assertIsNone(caught.exception.intent_id)
        with self.assertRaises(InvalidIntent) as caught:
            parse_intent(message(intent_id="vi 1/2"), received_ms=0)
        self.assertEqual(caught.exception.intent_id, "vi 1/2")

    def test_fields_only_used_for_wording_are_lenient(self) -> None:
        request = parse_intent(message(question="看" * 250, after_action="look_left", conversation_id=None),
                               received_ms=0)
        self.assertEqual(len(request.question), 200)
        self.assertIsNone(request.after_action)
        self.assertEqual(request.conversation_id, "")

    def test_a_dict_is_accepted_as_well_as_text(self) -> None:
        self.assertEqual(parse_intent(EXAMPLE, received_ms=1).intent_id, "vi-3f9c2a7b1d4e4a6b")

    def test_result_message_carries_every_field(self) -> None:
        sent = result_message("vi-1", "c-1", status="ok", route="cloud", model="m" * 80, description="左边是白墙。",
                              frame_after_request_ms=60, latency_ms=1650, error=None, now_ms=7)
        self.assertEqual(sent, {"type": "vision.intent.result", "ts": 7, "data": {
            "version": 1, "intent_id": "vi-1", "conversation_id": "c-1", "status": "ok", "route": "cloud",
            "model": "m" * 64, "description": "左边是白墙。", "frame_after_request_ms": 60, "latency_ms": 1650,
            "error": None}})


ZHANG = person(3, (900, 0, 1100, 600), (960, 40, 1020, 110), name="张三")
LI_BACK_TURNED = person(2, (1500, 0, 1700, 600), name="李四")  # body only: the name is held by tracking
STRANGER = person(1, (0, 0, 200, 600), (60, 40, 120, 110))


class MarkTests(unittest.TestCase):
    def test_named_people_are_numbered_left_to_right(self) -> None:
        marks = choose_marks([STRANGER, LI_BACK_TURNED, ZHANG], 1920, 1080, limit=6)
        self.assertEqual([(mark.number, mark.name, mark.subject_id, mark.side) for mark in marks],
                         [(1, "张三", "person_3", "画面中间"), (2, "李四", "person_2", "画面右边")])

    def test_the_mark_limit_keeps_the_largest_people(self) -> None:
        small = person(1, (0, 0, 100, 200), name="甲")
        big = person(2, (1500, 0, 1900, 1000), name="乙")
        self.assertEqual([(mark.number, mark.name) for mark in choose_marks([small, big], 1920, 1080, limit=1)],
                         [(1, "乙")])

    def test_marks_are_drawn_on_a_copy(self) -> None:
        image = np.zeros((1080, 1920, 3), np.uint8)
        drawn = draw_marks(cv2, image, choose_marks([person(3, (900, 300, 1100, 900), name="张三")], 1920, 1080,
                                                    limit=6))
        self.assertEqual(int(image.sum()), 0)
        self.assertEqual(drawn[600, 900].tolist(), [255, 0, 255])  # the box's left edge
        self.assertIs(draw_marks(cv2, image, []), image)


class DescriptionTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.marks = choose_marks([LI_BACK_TURNED, ZHANG], 1920, 1080, limit=6)

    def test_the_first_tag_of_each_mark_becomes_the_name(self) -> None:
        text, used = bind_names("穿黑衣服的男子【1】坐在桌前，【1】在打字，远处有人[3]。", self.marks)
        self.assertEqual(text, "穿黑衣服的男子（张三）坐在桌前，在打字，远处有人。")
        self.assertEqual(used, {1})

    def test_names_the_model_did_not_tag_get_a_sentence_of_their_own(self) -> None:
        self.assertEqual(names_sentence([mark for mark in self.marks if mark.number == 2]), "认出的人：李四在画面右边。")
        self.assertEqual(names_sentence(self.marks), "认出的人：张三在画面中间，李四在画面右边。")
        self.assertEqual(names_sentence([]), "")

    def test_finish_makes_one_paragraph_within_the_limit(self) -> None:
        text = "**左边**是一面白墙\n- 中间有一张白色桌子。桌上放着蓝色水桶。右边有打印机。"
        self.assertEqual(finish(text, 300), "左边是一面白墙。中间有一张白色桌子。桌上放着蓝色水桶。右边有打印机。")
        self.assertEqual(finish(text, 25), "左边是一面白墙。中间有一张白色桌子。")

    def test_cut_off_text_keeps_whole_sentences_only(self) -> None:
        self.assertEqual(complete_sentences("左边是白墙。中间有一张桌"), "左边是白墙。")
        self.assertEqual(complete_sentences("中间有一张桌"), "")


if __name__ == "__main__":
    unittest.main()
