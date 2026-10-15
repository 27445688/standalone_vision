"""An accepted task retains its actor across dialogue and body track changes."""
from __future__ import annotations

import unittest

from unified_runtime.interaction_context import InteractionContext
from unified_runtime.test_held_reference import gesture


class TaskActorTests(unittest.TestCase):
    def setUp(self):
        self.context = InteractionContext()
        self.observe()
        decision = self.context.prepare_command({"action": "track_object", "target": "object",
            "reference": "held_by_hand", "speaker_entity_id": "A"}, at_ms=1110)
        self.assertTrue(self.context.commit_command(decision))

    def observe(self, actor_person_id=10, *, actor_visible=True):
        entities = [{"entity_id": "B", "person_track_id": 20, "face_track_id": 2}]
        people = [{"track_id": 20, "label": "person", "bbox_norm": [.55, 0, 1, 1]}]
        faces = [{"track_id": 2, "state": "tracked"}]
        if actor_visible:
            entities.append({"entity_id": "A", "person_track_id": actor_person_id, "face_track_id": 1})
            people.append({"track_id": actor_person_id, "label": "person", "bbox_norm": [0, 0, .45, 1]})
            faces.append({"track_id": 1, "state": "tracked"})
        self.context.observe(entities=entities, face_tracks=faces, person_tracks=people, at_ms=1100)

    def allowed_hands(self):
        observed = gesture([[.1, .45, .2, .55], [.8, .45, .9, .55]], 1)
        return [hand.hand_track_id for hand in self.context.filter_gesture(observed, at_ms=1120).hands]

    def test_other_speaker_cannot_replace_active_task_actor(self):
        self.context.note_asr({"text": "你好", "speaker_entity_id": "B"}, at_ms=1120)
        self.assertEqual(self.context.active_task.command["actor_person_track_id"], 10)
        self.assertEqual(self.allowed_hands(), [1])

    def test_task_entity_rebinds_body_even_after_face_attention_is_cleared(self):
        # A scoped face clear leaves the Object task alive but clears dialogue fallback.
        self.context.commit_command(self.context.prepare_command(
            {"action": "clear_tracking", "target": "face"}, at_ms=1115))
        self.assertIsNone(self.context.dialogue_partner)
        self.observe(actor_person_id=99)
        self.assertEqual(self.context.active_task.command["actor_person_track_id"], 10)
        self.assertEqual(self.allowed_hands(), [1])

    def test_each_category_filters_the_same_observation_by_its_own_actor(self):
        decision = self.context.prepare_command({"action": "track_face", "target": "face",
            "reference": "pointing", "speaker_entity_id": "B"}, at_ms=1115)
        self.assertTrue(self.context.commit_command(decision))
        self.observe(actor_person_id=99)
        observed = gesture([[.1, .45, .2, .55], [.8, .45, .9, .55]], 1)
        object_hands = self.context.filter_gesture(observed, at_ms=1120, kind="object").hands
        face_hands = self.context.filter_gesture(observed, at_ms=1120, kind="face").hands
        default_hands = self.context.filter_gesture(observed, at_ms=1120).hands
        self.assertEqual([hand.hand_track_id for hand in object_hands], [1])
        self.assertEqual([hand.hand_track_id for hand in face_hands], [2])
        self.assertEqual([hand.hand_track_id for hand in default_hands], [2])
        self.assertEqual([hand.hand_track_id for hand in observed.hands], [1, 2])
        self.assertEqual(self.context.task_for("object").command["actor_person_track_id"], 10)

    def test_missing_task_actor_does_not_assign_remaining_bystander_hands(self):
        self.observe(actor_visible=False)
        observed = gesture([[.8, .45, .9, .55]], 1)
        self.assertEqual([hand.hand_track_id for hand in
            self.context.filter_gesture(observed, at_ms=1120).hands], [])


if __name__ == "__main__":
    unittest.main()
