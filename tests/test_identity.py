from __future__ import annotations

import collections
import unittest
from types import SimpleNamespace

from tests.helpers import people_frame, person
from tests.test_fusion import face
from tests.test_fusion import person as body
from vision_service.ops.preview import identity_text
from vision_service.perception.face_stage import identity_of
from vision_service.perception.face_tracking import update_identity
from vision_service.perception.fusion import FusionClock, PersonFaceFusion

def packet(frame_id: int, at_ms: int) -> FusionClock:
    return FusionClock(frame_id, at_ms, "camera-a")


CONFIG = {"vote_window": 12, "min_votes": 6}


def new_track() -> SimpleNamespace:
    return SimpleNamespace(identity_history=collections.deque(), identity_name=None, identity_votes=0,
                           identity_candidate=None, identity_score=None, identity_margin=None)


def vote(track, names) -> None:
    for name in names:
        update_identity(track, {"name": name, "score": 0.5 if name else 0.4, "candidate_name": "张三"}, CONFIG)


class IdentityVotingTests(unittest.TestCase):
    def test_votes_need_not_be_consecutive(self) -> None:
        track = new_track()
        vote(track, ["张三", None] * 5 + [None, "张三"])  # 6 of the last 12 frames, never 2 in a row
        self.assertEqual(identity_of(track, 6), ("张三", "identified", 0.5))

    def test_any_vote_for_another_name_blocks_confirmation(self) -> None:
        track = new_track()
        vote(track, ["张三"] * 5 + ["李四"] + ["张三"] * 3)
        self.assertIsNone(track.identity_name)

    def test_a_confirmed_name_survives_missed_frames_and_drops_when_no_votes_remain(self) -> None:
        track = new_track()
        vote(track, ["张三"] * 6)
        vote(track, [None] * 11)
        self.assertEqual(track.identity_name, "张三")
        vote(track, [None])
        self.assertIsNone(track.identity_name)

    def test_too_few_votes_stay_unconfirmed(self) -> None:
        track = new_track()
        vote(track, ["张三", None, None] * 4)  # 4 of 12
        self.assertEqual(identity_of(track, 6)[1], "unknown")


class FusionHoldTests(unittest.TestCase):
    def test_visible_but_unsettled_face_keeps_the_persons_name(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4, identity_hold_ms=3000)
        box, head = [0.18, 0.05, 0.56, 0.95], [0.30, 0.12, 0.42, 0.30]
        fusion.update(packet(1, 1000), [face(7, head, "Alice")], [body(12, box)])
        held = fusion.update(packet(2, 2000), [face(7, head)], [body(12, box)])
        self.assertEqual((held.entities[0]["name"], held.entities[0]["identity_state"]), ("Alice", "held"))
        expired = fusion.update(packet(3, 4500), [face(7, head)], [body(12, box)])
        self.assertIsNone(expired.entities[0]["name"])

    def test_a_different_confirmed_name_replaces_the_held_one(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4, identity_hold_ms=3000)
        box, head = [0.18, 0.05, 0.56, 0.95], [0.30, 0.12, 0.42, 0.30]
        fusion.update(packet(1, 1000), [face(7, head, "Alice")], [body(12, box)])
        switched = fusion.update(packet(2, 1500), [face(7, head, "Bob")], [body(12, box)])
        self.assertEqual(switched.entities[0]["name"], "Bob")


class PreviewIdentityTextTests(unittest.TestCase):
    def test_unrecognised_face_shows_its_closest_match(self) -> None:
        frame = people_frame([person(1, (0, 0, 300, 900), (50, 50, 150, 170), state="unknown")])
        target = frame.people[0]
        target.face.raw = SimpleNamespace(identity_candidate="张三", identity_score=0.4123)
        self.assertEqual(identity_text(target), "unknown（最像张三 0.41）")
        named = people_frame([person(2, (0, 0, 300, 900), (50, 50, 150, 170), name="李四")]).people[0]
        self.assertEqual(identity_text(named), "李四")


if __name__ == "__main__":
    unittest.main()
