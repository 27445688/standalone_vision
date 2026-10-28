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


class TurnedAwayTests(unittest.TestCase):
    """A recognised person who turns away keeps the name on the tracked body."""

    BOX, HEAD = [0.18, 0.05, 0.56, 0.95], [0.30, 0.12, 0.42, 0.30]

    def fusion(self, **overrides) -> PersonFaceFusion:
        values = dict(minimum_score=0.4, identity_hold_ms=3000, identity_track_hold_ms=600_000)
        values.update(overrides)
        return PersonFaceFusion(**values)

    def test_the_name_stays_on_the_body_while_it_is_tracked(self) -> None:
        fusion = self.fusion()
        fusion.update(packet(1, 1000), [face(7, self.HEAD, "Alice")], [body(12, self.BOX)])
        later = fusion.update(packet(2, 61_000), [], [body(12, self.BOX)])  # a minute with the back turned
        self.assertEqual((later.entities[0]["name"], later.entities[0]["identity_state"]), ("Alice", "held"))

    def test_the_tracked_name_has_a_time_limit(self) -> None:
        fusion = self.fusion(identity_track_hold_ms=10_000)
        fusion.update(packet(1, 1000), [face(7, self.HEAD, "Alice")], [body(12, self.BOX)])
        self.assertEqual(fusion.update(packet(2, 9000), [], [body(12, self.BOX)]).entities[0]["name"], "Alice")
        self.assertIsNone(fusion.update(packet(3, 12_000), [], [body(12, self.BOX)]).entities[0]["name"])

    def test_without_a_track_hold_the_name_goes_after_the_short_hold(self) -> None:
        fusion = self.fusion(identity_track_hold_ms=0)
        fusion.update(packet(1, 1000), [face(7, self.HEAD, "Alice")], [body(12, self.BOX)])
        self.assertIsNone(fusion.update(packet(2, 5000), [], [body(12, self.BOX)]).entities[0]["name"])

    def test_bodies_that_overlap_keep_a_name_only_briefly(self) -> None:
        fusion = self.fusion()
        alice, bob = body(12, [0.10, 0.05, 0.40, 0.95]), body(20, [0.60, 0.05, 0.90, 0.95])
        fusion.update(packet(1, 1000), [face(7, [0.20, 0.12, 0.30, 0.30], "Alice")], [alice, bob])
        crossing = [body(12, [0.30, 0.05, 0.60, 0.95]), body(20, [0.35, 0.05, 0.65, 0.95])]
        brief = {item["person_track_id"]: item for item in fusion.update(packet(2, 2000), [], crossing).entities}
        self.assertEqual(brief[12]["name"], "Alice")  # within the short hold
        later = {item["person_track_id"]: item for item in fusion.update(packet(3, 5000), [], crossing).entities}
        self.assertIsNone(later[12]["name"])  # who is who is no longer certain

    def test_a_face_recognised_elsewhere_takes_the_name_from_a_turned_away_body(self) -> None:
        fusion = self.fusion()
        left, right = body(12, [0.02, 0.03, 0.40, 0.98]), body(20, [0.60, 0.03, 0.98, 0.98])
        fusion.update(packet(1, 1000), [face(7, [0.15, 0.10, 0.25, 0.25], "Alice")], [left, right])
        result = fusion.update(packet(2, 9000), [face(8, [0.72, 0.10, 0.82, 0.25], "Alice")], [left, right])
        entities = {item["person_track_id"]: item for item in result.entities}
        self.assertIsNone(entities[12]["name"])
        self.assertEqual(entities[20]["name"], "Alice")

    def test_a_face_still_being_voted_on_keeps_the_tracked_name(self) -> None:
        fusion = self.fusion()
        fusion.update(packet(1, 1000), [face(7, self.HEAD, "Alice")], [body(12, self.BOX)])
        fusion.update(packet(2, 30_000), [], [body(12, self.BOX)])  # back turned for half a minute
        turning = fusion.update(packet(3, 30_100), [face(9, self.HEAD, state="pending")], [body(12, self.BOX)])
        self.assertEqual(turning.entities[0]["name"], "Alice")
        settled = fusion.update(packet(4, 30_600), [face(9, self.HEAD, state="unknown")], [body(12, self.BOX)])
        self.assertIsNone(settled.entities[0]["name"])  # the face voted: it is not Alice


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
