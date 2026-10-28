from __future__ import annotations

import json
import unittest

from tests.helpers import people_frame, person
from vision_service.description.observations import (PresenceDebounce, build_observations, compose_description,
                                                      keep_positive, parse_person_answer, position_of)
from vision_service.types import Box, Detection

PERSON_KEYS = {"subject_id", "label", "name", "known", "identity_state", "identity_confidence", "position",
               "action", "action_detail", "holding", "clothing", "expression", "is_gaze_target"}
TOP_KEYS = {"version", "people_count", "looking_at", "people", "environment", "objects", "changes"}


class ParsingTests(unittest.TestCase):
    def test_two_line_answers(self) -> None:
        self.assertEqual(parse_person_answer("在做：坐着看电脑拿着：手机，黑色"), ("坐着看电脑", "黑色的手机", None))
        self.assertEqual(parse_person_answer("做：戴帽子拿着：无"), ("戴帽子", None, None))
        self.assertEqual(parse_person_answer("动作：站着 手里：看不到手"), ("站着", None, None))
        self.assertEqual(parse_person_answer("穿着宇航服站立，手持头盔。"), ("穿着宇航服站立，手持头盔", None, None))

    def test_three_line_answers_carry_clothing(self) -> None:
        # LM Studio answers arrive with the line breaks squeezed out
        self.assertEqual(parse_person_answer("在做：坐着看电脑拿着：手机，黑色穿着：黑色外套"),
                         ("坐着看电脑", "黑色的手机", "黑色外套"))
        self.assertEqual(parse_person_answer("在做：站着\n拿着：无\n穿着：看不清"), ("站着", None, None))
        self.assertEqual(parse_person_answer("穿着：穿白色T恤 在做：打字 拿着：无"), ("打字", None, "白色T恤"))

    def test_environment_keeps_only_the_surroundings(self) -> None:
        from vision_service.description.observations import scene_only
        self.assertEqual(scene_only("室内场景，人物坐桌前，有耳机和柜子"), "室内场景，有耳机和柜子")
        self.assertEqual(scene_only("室内场景，穿着黑色衣服的人"), "室内场景")
        self.assertEqual(scene_only("室内学习场景，人物专注工作"), "室内学习场景")
        self.assertEqual(scene_only("办公环境，有电脑和耳机"), "办公环境，有电脑和耳机")

    def test_negative_or_unsure_clauses_are_dropped(self) -> None:
        self.assertEqual(keep_positive("坐在桌前，手里没有拿东西，看不清表情"), "坐在桌前")
        self.assertEqual(keep_positive("没有明显动作"), "")


class PresenceTests(unittest.TestCase):
    def test_a_one_round_blip_is_not_reported(self) -> None:
        presence = PresenceDebounce(rounds=2)
        self.assertEqual(presence.update({"p1": "张三"}), [])  # the starting state
        self.assertEqual(presence.update({}), [])  # missing for one round
        self.assertEqual(presence.update({"p1": "张三"}), [])
        self.assertEqual(presence.update({"p1": "张三", "p2": "一位朋友"}), [])  # seen once
        self.assertEqual(presence.update({"p1": "张三"}), [])  # gone again before it counted

    def test_coming_and_going_need_two_rounds_in_a_row(self) -> None:
        presence = PresenceDebounce(rounds=2)
        presence.update({"p1": "张三"})
        self.assertEqual(presence.update({"p1": "张三", "p2": "一位朋友"}), [])
        self.assertEqual(presence.update({"p1": "张三", "p2": "一位朋友"}),
                         [{"type": "appeared", "subject_id": "p2", "label": "一位朋友"}])
        self.assertEqual(presence.update({"p2": "一位朋友"}), [])
        self.assertEqual(presence.update({"p2": "一位朋友"}), [{"type": "left", "subject_id": "p1", "label": "张三"}])


class ObservationTests(unittest.TestCase):
    def frame(self):
        return people_frame([person(3, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                             person(7, (1500, 300, 1700, 700)), person(9, (860, 500, 1000, 760))],
                            [Detection("cell phone", Box(300, 500, 360, 560), 0.8, 1), Detection("cup", Box(1200, 900, 1260, 960), 0.7, 2)])

    def test_schema_keys_are_always_present_and_json_safe(self) -> None:
        frame = self.frame()
        observations = build_observations(frame, frame.people, previous={})
        self.assertEqual(set(observations), TOP_KEYS)
        self.assertTrue(all(set(row) == PERSON_KEYS for row in observations["people"]))
        json.dumps(observations, ensure_ascii=False)
        empty = build_observations(people_frame([]), [])
        self.assertEqual(set(empty), TOP_KEYS)
        self.assertEqual((empty["people"], empty["objects"], empty["changes"], empty["looking_at"]), ([], [], [], None))

    def test_labels_positions_and_object_binding(self) -> None:
        frame = self.frame()
        observations = build_observations(frame, frame.people, looking_at="person_7",
                                          object_names={"cell phone": "手机", "cup": "杯子"})
        labels = [(row["subject_id"], row["label"], row["position"]["side"], row["position"]["distance"])
                  for row in observations["people"]]
        self.assertEqual(labels, [("person_3", "张三", "left", "near"), ("person_7", "一位朋友", "right", "middle"),
                                  ("person_9", "另一位朋友", "center", "far")])
        self.assertEqual([row["is_gaze_target"] for row in observations["people"]], [False, True, False])
        phone, cup = observations["objects"]
        self.assertEqual((phone["name"], phone["near_subject_id"], phone["near_label"]), ("手机", "person_3", "张三"))
        self.assertEqual((cup["name"], cup["near_subject_id"]), ("杯子", None))

    def test_changes_are_structured(self) -> None:
        frame = self.frame()
        observations = build_observations(frame, frame.people[:1], previous={"person_5": "一位朋友"})
        self.assertEqual(observations["changes"], [
            {"type": "appeared", "subject_id": "person_3", "label": "张三"},
            {"type": "left", "subject_id": "person_5", "label": "一位朋友"}])

    def test_description_has_one_sentence_per_person_led_by_the_label(self) -> None:
        frame = self.frame()
        observations = build_observations(frame, frame.people[:2], answers={"person_3": ("坐着看手机", "黑色的手机")},
                                          environment="办公室，桌上有电脑", previous={"person_7": "一位朋友"})
        self.assertEqual(compose_description(observations),
                         "张三刚出现。张三在左边，离我比较近，坐着看手机，手里拿着黑色的手机。一位朋友在右边。周围是办公室，桌上有电脑。")
        self.assertEqual(compose_description(build_observations(people_frame([]), [])), "现在没看到人。")

    def test_clothing_is_a_field_and_part_of_the_sentence(self) -> None:
        frame = self.frame()
        observations = build_observations(frame, frame.people[:1],
                                          answers={"person_3": ("坐着看手机", None, "坐着看手机", "黑色外套")},
                                          environment="办公室")
        self.assertEqual(observations["people"][0]["clothing"], "黑色外套")
        self.assertEqual(compose_description(observations), "张三在左边，离我比较近，穿黑色外套，坐着看手机。周围是办公室。")

    def test_position_text(self) -> None:
        self.assertEqual(position_of(Box(700, 0, 1200, 1000), 1920, 1080)["text"], "在我面前")
        self.assertEqual(position_of(Box(1700, 600, 1800, 800), 1920, 1080)["text"], "在右边，离我比较远")


if __name__ == "__main__":
    unittest.main()
