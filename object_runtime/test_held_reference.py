from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from object_runtime.detector import OpenVocabularyTargetManager
from object_runtime.identification import resolve_reference_candidate


class HeldRelationTests(unittest.TestCase):
    def test_single_hand_roi_does_not_claim_contact_with_a_far_track(self):
        result = resolve_reference_candidate("held_by_hand",
            [{"track_id": 1, "class": "cup", "bbox_norm": [.75, .45, .85, .55]}],
            hand_bbox=[.05, .45, .15, .55], minimum_held_score=.15)
        self.assertEqual(result.reason, "held_hand_roi")
        self.assertIsNone(result.candidate["track_id"])
        self.assertNotIn("held_reference_score", result.candidate)

    def test_one_object_supported_by_two_hands_is_one_candidate(self):
        result = resolve_reference_candidate("held_by_hand",
            [{"track_id": 1, "class": "cup", "bbox_norm": [.45, .45, .55, .55]}],
            hand_references=[(10, [.4, .45, .5, .55]), (20, [.5, .45, .6, .55])],
            minimum_held_score=.15)
        self.assertEqual(result.reason, "held_candidate_unique")
        self.assertEqual(result.candidate["track_id"], 1)
        self.assertIn(result.candidate["held_reference_hand_track_id"], {10, 20})


class OpenVocabularyHeldTests(unittest.TestCase):
    def manager(self, bbox):
        manager = OpenVocabularyTargetManager(
            {"enabled": True, "candidate_confirm_frames": 1}, (100, 100))
        manager.set_query("cup")
        # Only model inference is replaced; localization/filter/tracking run as shipped.
        manager.model = SimpleNamespace(predict=lambda *args, **kwargs: [SimpleNamespace(
            names={0: "cup"}, masks=None,
            boxes=[SimpleNamespace(conf=np.array([.99]), cls=np.array([0]),
                                   xyxy=np.array([bbox]))])])
        manager.applied_prompts = ("cup",)
        manager.tracker_factory = None
        return manager

    def test_yoloe_scores_separate_hands_without_middle_box(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        refs = [(1, [.05, .45, .15, .55]), (2, [.85, .45, .95, .55])]
        manager = self.manager([45, 45, 55, 55])
        self.assertIsNone(manager.update(frame, 1, hand_references=refs,
                                          held_reference_required=True))
        manager = self.manager([85, 45, 95, 55])
        result = manager.update(frame, 1, hand_references=refs, held_reference_required=True)
        self.assertEqual(result["bbox"], (85, 45, 95, 55))
        self.assertEqual(result["held_reference_hand_track_id"], 2)

    def test_tracker_cannot_publish_after_hand_contact_is_lost(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        manager = self.manager([5, 45, 15, 55])
        result = manager.update(frame, 1, held_reference_bbox_norm=[.05, .45, .15, .55],
                                held_reference_required=True)
        self.assertIsNotNone(result)
        manager.tracker = SimpleNamespace(update=lambda frame: (True, (5, 45, 10, 10)))
        self.assertIsNone(manager.update(frame, 2,
            held_reference_bbox_norm=[.85, .45, .95, .55], held_reference_required=True))


if __name__ == "__main__":
    unittest.main()
