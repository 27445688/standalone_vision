from __future__ import annotations

import unittest

from tests.helpers import people_frame, person
from vision_service.description.facts import (
    FACTS_LIMIT,
    build_facts,
    encode,
    template_description,
    validate_facts,
)
from vision_service.gaze.controller import GazeDecision
from vision_service.outputs.messages import legacy_face, legacy_gesture, people_message
from vision_service.types import Box, Detection


class LegacyMessageTests(unittest.TestCase):
    def test_legacy_face_is_exactly_the_v1_contract(self) -> None:
        target = person(1, (0, 0, 400, 1000), (100, 80, 220, 240), name="张三")
        message = legacy_face(target, 1280, 960, "高兴")
        self.assertEqual(message, {"type": "vision.perception", "kind": "face", "tracks": [
            {"name": "张三", "bbox": {"x1": 100, "y1": 80, "x2": 220, "y2": 240}, "expression": "高兴",
             "area_ratio": 0.015625}]})
        self.assertEqual(legacy_face(None, 1280, 960)["tracks"], [])
        self.assertEqual(legacy_face(person(2, (0, 0, 10, 10)), 1280, 960)["tracks"], [])

    def test_legacy_gesture_shape(self) -> None:
        self.assertEqual(legacy_gesture("active", 0.08),
                         {"type": "vision.perception", "kind": "gesture",
                          "gesture": {"state": "active", "active_finger_length_ratio": 0.08}})

    def test_people_message_lists_everyone_with_gaze(self) -> None:
        frame = people_frame([person(1, (0, 0, 400, 1000), (100, 80, 220, 240), name="张三"),
                              person(2, (900, 0, 1300, 1000))])
        gaze = GazeDecision(frame.people[0], "locked", "tracking", "person_1", "r1")
        message = people_message(frame, gaze, camera_id="camera-a", ttl_ms=500)
        self.assertEqual(message["type"], "vision.people")
        self.assertEqual(message["expires_at_ms"], frame.frame.timestamp_ms + 500)
        self.assertEqual(message["gaze"]["subject_id"], "person_1")
        first, second = message["people"]
        self.assertEqual((first["name"], first["identity_state"], first["face_bbox"]["x1"]), ("张三", "identified", 100))
        self.assertEqual((second["face_bbox"], second["identity_state"]), (None, "no_face"))


class FactsTests(unittest.TestCase):
    def test_brain_rules(self) -> None:
        good = {"subjects": [{"id": "person_1", "kind": "person", "confidence": 0.9}],
                "relations": [], "uncertainties": [], "changes": []}
        self.assertTrue(validate_facts(good))
        bad = [
            {},
            {**good, "extra": []},
            {**good, "subjects": [{"id": "p", "kind": "person", "name": "x"}]},
            {**good, "subjects": [{"id": " ", "kind": "person"}]},
            {**good, "subjects": [{"id": "p", "kind": "person", "confidence": 1.5}]},
            {**good, "subjects": [{"id": "p", "kind": "person", "attributes": ["a"] * 9}]},
            {**good, "relations": [{"subject": "a", "relation": "b"}]},
            {**good, "changes": [1]},
            {**good, "subjects": [{"id": f"p{i}", "kind": "person"} for i in range(13)]},
        ]
        for index, value in enumerate(bad):
            with self.subTest(index=index):
                self.assertFalse(validate_facts(value))
        identity = {**good, "subjects": [{"id": "p", "kind": "person", "identity": {"name": "张三"}}]}
        self.assertFalse(validate_facts(identity))
        self.assertTrue(validate_facts(identity, allow_identity=True))

    def test_subject_ids_positions_actions_and_changes(self) -> None:
        frame = people_frame([person(3, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                              person(7, (1500, 600, 1700, 900))],
                             [Detection("cup", Box(150, 600, 250, 700), 0.8, 11)])
        facts = build_facts(frame, actions={"person_3": "低头看手机"}, previous_people={"person_3", "person_5"})
        subjects = {item["id"]: item for item in facts["subjects"]}
        self.assertEqual(subjects["person_3"]["action"], "低头看手机")
        self.assertEqual(subjects["person_3"]["position"], "画面左侧近处")
        self.assertEqual(subjects["person_7"]["position"], "画面右侧远处")
        self.assertEqual(subjects["cup_11"]["position"], "person_3附近")
        self.assertNotIn("identity", subjects["person_3"])
        self.assertEqual(facts["changes"], ["person_7进入画面", "person_5离开画面"])
        self.assertTrue(validate_facts(facts))
        with_identity = build_facts(frame, include_identity=True)
        self.assertEqual(with_identity["subjects"][0]["identity"]["name"], "张三")

    def test_crowded_scene_is_trimmed_to_the_budget(self) -> None:
        people = [person(i, (i * 100, 0, i * 100 + 90, 900), name="很长的名字" * 3) for i in range(1, 16)]
        objects = [Detection("cell phone", Box(i, i, i + 10, i + 10), 0.9, 100 + i) for i in range(10)]
        frame = people_frame(people, objects)
        facts = build_facts(frame, actions={p.subject_id: "正在一边打电话一边来回走动并挥手" for p in people},
                            previous_people=set())
        self.assertTrue(validate_facts(facts))
        self.assertLessEqual(len(encode(facts)), FACTS_LIMIT)
        self.assertTrue(all(item["kind"] == "person" for item in facts["subjects"]))

    def test_template_description_is_chinese(self) -> None:
        frame = people_frame([person(1, (0, 0, 100, 400))], [Detection("cup", Box(0, 0, 5, 5), 0.9, 1),
                                                             Detection("cell phone", Box(0, 0, 5, 5), 0.8, 2)])
        self.assertEqual(template_description(frame), "我看到1个人，旁边能看到杯子、手机。")
        self.assertEqual(template_description(people_frame([])), "我现在没看到人。")
        named = people_frame([person(1, (0, 0, 300, 900), (50, 50, 150, 170), name="张三"),
                              person(2, (900, 0, 1100, 500), (950, 40, 1010, 110))])
        self.assertEqual(template_description(named), "我看到张三，还有另外1个人。")
        self.assertEqual(template_description(named, mention_names=False), "我看到2个人。")


if __name__ == "__main__":
    unittest.main()
