from __future__ import annotations

import unittest

from tests.helpers import people_frame, person
from vision_service.gaze.controller import GazeController


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000

    def __call__(self) -> int:
        return self.now


def scene(*people):
    return people_frame(list(people))


ZHANG = dict(name="张三")
SMALL_FACE = (100, 100, 160, 170)      # 60 x 70
LARGE_FACE = (800, 100, 950, 280)      # 150 x 180


class DefaultPolicyTests(unittest.TestCase):
    def test_largest_face_wins_and_ties_keep_current(self) -> None:
        gaze = GazeController()
        a = person(1, (50, 50, 300, 900), SMALL_FACE)
        b = person(2, (700, 50, 1100, 900), LARGE_FACE)
        decision = gaze.update(scene(a, b))
        self.assertEqual((decision.mode, decision.subject_id), ("default", "person_2"))
        same_a = person(1, (50, 50, 300, 900), (0, 0, 150, 180))
        self.assertEqual(gaze.update(scene(b, same_a)).subject_id, "person_2")

    def test_no_face_means_idle(self) -> None:
        decision = GazeController().update(scene(person(1, (0, 0, 100, 400))))
        self.assertEqual((decision.state, decision.person), ("idle", None))


class LookAtTests(unittest.TestCase):
    def test_name_target_overrides_largest_face(self) -> None:
        gaze = GazeController()
        gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG), person(2, (700, 0, 1100, 900), LARGE_FACE)))
        status, reply = gaze.look_at({"name": "张三"}, request_id="r1", known_names=["张三"])
        self.assertEqual((status, reply["state"], reply["subject_id"]), (200, "tracking", "person_1"))
        decision = gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG),
                                     person(2, (700, 0, 1100, 900), LARGE_FACE)))
        self.assertEqual((decision.mode, decision.subject_id, decision.request_id), ("locked", "person_1", "r1"))

    def test_unknown_name_and_bad_targets_are_rejected(self) -> None:
        gaze = GazeController()
        self.assertEqual(gaze.look_at({"name": "李四"}, known_names=["张三"])[0], 404)
        for target in (None, {}, {"name": "a", "subject_id": "b"}, {"name": ""}, {"color": "red"}, {"largest": 1}):
            with self.subTest(target=target):
                self.assertEqual(gaze.look_at(target)[0], 400)
        self.assertEqual(gaze.look_at({"name": "张三"}, duration_ms=-1)[0], 400)

    def test_waiting_then_lost_returns_to_default(self) -> None:
        clock = Clock()
        gaze = GazeController(lost_timeout_ms=2000, clock=clock)
        _status, reply = gaze.look_at({"name": "张三"})
        self.assertEqual(reply["state"], "waiting")
        stranger = person(2, (700, 0, 1100, 900), LARGE_FACE)
        self.assertEqual(gaze.update(scene(stranger)).state, "waiting")
        clock.now += 2500
        decision = gaze.update(scene(stranger))
        self.assertEqual((decision.mode, decision.subject_id), ("default", "person_2"))
        self.assertEqual(gaze.snapshot()["last_event"]["reason"], "target_lost")

    def test_target_turning_away_keeps_lock_without_face(self) -> None:
        gaze = GazeController()
        gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG)))
        gaze.look_at({"subject_id": "person_1"})
        held = person(1, (0, 0, 300, 900), None, name="张三", state="identified")
        decision = gaze.update(scene(held, person(2, (700, 0, 1100, 900), LARGE_FACE)))
        self.assertEqual((decision.subject_id, decision.person.face), ("person_1", None))

    def test_subject_lock_reacquires_by_learned_name(self) -> None:
        gaze = GazeController()
        gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG)))
        gaze.look_at({"subject_id": "person_1"})
        gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG)))
        new_track = person(9, (20, 0, 320, 900), SMALL_FACE, **ZHANG)
        self.assertEqual(gaze.update(scene(new_track)).subject_id, "person_9")

    def test_duplicate_names_pick_largest_and_flag_ambiguity(self) -> None:
        gaze = GazeController()
        gaze.look_at({"name": "张三"})
        decision = gaze.update(scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG),
                                     person(2, (700, 0, 1100, 900), LARGE_FACE, **ZHANG)))
        self.assertEqual((decision.subject_id, decision.ambiguous), ("person_2", True))

    def test_duration_and_release(self) -> None:
        clock = Clock()
        gaze = GazeController(clock=clock)
        frame = scene(person(1, (0, 0, 300, 900), SMALL_FACE, **ZHANG))
        gaze.look_at({"name": "张三"}, duration_ms=1000)
        self.assertEqual(gaze.update(frame).mode, "locked")
        clock.now += 1000
        self.assertEqual(gaze.update(frame).mode, "default")
        gaze.look_at({"name": "张三"})
        self.assertTrue(gaze.release(request_id="stop")["released"])
        self.assertEqual(gaze.update(frame).mode, "default")
        self.assertEqual(gaze.look_at({"largest": True})[1]["state"], "default")


if __name__ == "__main__":
    unittest.main()
