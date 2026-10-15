from __future__ import annotations

import unittest

import numpy as np

from common.frame_packet import FramePacket
from unified_runtime.person_face_fusion import PersonFaceFusion


def packet(frame_id: int = 1) -> FramePacket:
    return FramePacket("reb_vision", frame_id, 1000 + frame_id, np.zeros((480, 640, 3), np.uint8))


def face(track_id: int, box: list[float], name: str | None = None) -> dict:
    return {
        "track_id": track_id,
        "bbox_norm": box,
        "name": name,
        "identity": {"name": name, "confidence": 0.88 if name else None},
    }


def person(track_id: int, box: list[float]) -> dict:
    return {"track_id": track_id, "label": "person", "bbox_norm": box, "fresh": True, "confidence": 0.9}


class PersonFaceFusionTests(unittest.TestCase):
    def test_fresh_face_owner_revokes_conflicting_held_identity_in_any_order(self) -> None:
        people = [person(10, [0, 0, .45, 1]), person(20, [.55, 0, 1, 1])]
        for order in (people, list(reversed(people))):
            with self.subTest(order=[item["track_id"] for item in order]):
                fusion = PersonFaceFusion()
                fusion.update(packet(1), [face(7, [.15, .1, .25, .25], "Alice")], people)
                result = fusion.update(packet(2), [face(7, [.7, .1, .8, .25], "Alice")], order)
                entities = {item["person_track_id"]: item for item in result.entities}
                self.assertIsNone(entities[10]["face_track_id"])
                self.assertIsNone(entities[10]["name"])
                self.assertEqual(entities[20]["face_track_id"], "7")
                self.assertEqual(result.face_links["7"]["person_track_id"], 20)
                # The revoked owner must not reappear when the face is hidden.
                held = fusion.update(packet(3), [], order)
                self.assertEqual([item["person_track_id"] for item in held.entities
                                  if item["face_track_id"] == "7"], [20])

    def test_confirmed_face_identity_enriches_the_containing_person(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4)
        result = fusion.update(
            packet(),
            [face(7, [0.30, 0.12, 0.42, 0.30], "Alice")],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        self.assertEqual(result.entities[0]["name"], "Alice")
        self.assertEqual(result.entities[0]["person_track_id"], 12)
        self.assertEqual(result.entities[0]["face_track_id"], "7")
        self.assertEqual(result.face_links["7"]["person_track_id"], 12)

    def test_two_people_are_associated_one_to_one(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4)
        result = fusion.update(
            packet(),
            [
                face(1, [0.12, 0.10, 0.22, 0.25], "A"),
                face(2, [0.72, 0.10, 0.82, 0.25], "B"),
            ],
            [person(10, [0.02, 0.03, 0.40, 0.98]), person(20, [0.60, 0.03, 0.98, 0.98])],
        )
        self.assertEqual({item["name"] for item in result.entities}, {"A", "B"})
        self.assertEqual(len(result.face_links), 2)

    def test_unconfirmed_face_never_invents_a_name(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4)
        result = fusion.update(
            packet(),
            [face(7, [0.30, 0.12, 0.42, 0.30])],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        self.assertIsNone(result.entities[0]["name"])
        self.assertEqual(result.entities[0]["identity_state"], "unknown")

    def test_identity_memory_is_explicitly_held_and_expires(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4, identity_hold_frames=2)
        fusion.update(packet(1), [face(7, [0.30, 0.12, 0.42, 0.30], "Alice")], [person(12, [0.18, 0.05, 0.56, 0.95])])
        held = fusion.update(packet(2), [], [person(12, [0.18, 0.05, 0.56, 0.95])])
        expired = fusion.update(packet(4), [], [person(12, [0.18, 0.05, 0.56, 0.95])])
        self.assertEqual(held.entities[0]["identity_state"], "held")
        self.assertEqual(held.entities[0]["name"], "Alice")
        self.assertEqual(expired.entities[0]["identity_state"], "unknown")
        self.assertIsNone(expired.entities[0]["name"])

    def test_entity_identity_survives_person_tracker_id_change(self) -> None:
        fusion = PersonFaceFusion(
            minimum_score=0.4,
            identity_hold_frames=5,
            entity_rebind_iou=0.3,
        )
        first = fusion.update(
            packet(1),
            [face(7, [0.30, 0.12, 0.42, 0.30], "Alice")],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        rebound = fusion.update(
            packet(2),
            [],
            [person(99, [0.19, 0.05, 0.57, 0.95])],
        )
        self.assertEqual(rebound.entities[0]["entity_id"], first.entities[0]["entity_id"])
        self.assertEqual(rebound.entities[0]["person_track_id"], 99)
        self.assertEqual(rebound.entities[0]["name"], "Alice")
        self.assertEqual(rebound.entities[0]["identity_state"], "held")

    def test_default_identity_hold_uses_time_not_source_frame_rate(self) -> None:
        fusion = PersonFaceFusion(minimum_score=0.4, identity_hold_ms=1000)
        first_packet = FramePacket(
            "reb_vision", 1, 10_000, np.zeros((480, 640, 3), np.uint8)
        )
        fusion.update(
            first_packet,
            [face(7, [0.30, 0.12, 0.42, 0.30], "Alice")],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        held = fusion.update(
            FramePacket(
                "reb_vision", 300, 10_999, np.zeros((480, 640, 3), np.uint8)
            ),
            [],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        expired = fusion.update(
            FramePacket(
                "reb_vision", 301, 11_001, np.zeros((480, 640, 3), np.uint8)
            ),
            [],
            [person(12, [0.18, 0.05, 0.56, 0.95])],
        )
        self.assertEqual(held.entities[0]["identity_state"], "held")
        self.assertEqual(expired.entities[0]["identity_state"], "unknown")


if __name__ == "__main__":
    unittest.main()
