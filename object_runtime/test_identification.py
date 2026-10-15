from __future__ import annotations

import unittest
import time

from .identification import (
    AsyncObjectIdentifier,
    IdentificationRequest,
    candidate_roi_norm,
    resolve_reference_candidate,
)


class ReferenceResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hand = [0.35, 0.3, 0.65, 0.8]

    def test_held_reference_requires_one_candidate(self) -> None:
        candidate = {"track_id": 3, "class": "cup", "bbox_norm": [0.45, 0.4, 0.58, 0.56]}
        result = resolve_reference_candidate("held_by_hand", [candidate], hand_bbox=self.hand)
        self.assertEqual(result.state, "resolved")
        self.assertEqual(result.candidate["track_id"], 3)

    def test_held_reference_does_not_guess_between_candidates(self) -> None:
        candidates = [
            {"track_id": 3, "class": "cup", "bbox_norm": [0.42, 0.4, 0.55, 0.56]},
            {"track_id": 4, "class": "bottle", "bbox_norm": [0.48, 0.43, 0.62, 0.6]},
        ]
        result = resolve_reference_candidate("held_by_hand", candidates, hand_bbox=self.hand)
        self.assertEqual(result.state, "ambiguous")
        self.assertEqual(result.reason, "held_candidates_multiple")
        self.assertIsNone(result.candidate)

    def test_current_reference_requires_existing_track_id(self) -> None:
        candidate = {"track_id": 3, "class": "cup", "bbox_norm": [0.1, 0.1, 0.2, 0.2]}
        result = resolve_reference_candidate("current", [candidate])
        self.assertEqual(result.state, "ambiguous")
        result = resolve_reference_candidate("current", [candidate], current_track_id=3)
        self.assertEqual(result.state, "resolved")

    def test_held_reference_builds_hand_roi_when_detector_has_no_candidate(self) -> None:
        result = resolve_reference_candidate("held_by_hand", [], hand_bbox=self.hand)
        self.assertEqual(result.state, "resolved")
        self.assertEqual(result.reason, "held_hand_roi")
        self.assertIsNone(result.candidate["track_id"])
        self.assertEqual(result.candidate["reference_roi_norm"], [0.22999999999999998, 0.18, 0.77, 0.92])

    def test_reference_roi_takes_precedence_over_detector_bbox(self) -> None:
        candidate = {
            "track_id": None,
            "bbox": [80, 80, 90, 90],
            "bbox_norm": [0.8, 0.8, 0.9, 0.9],
            "reference_roi_norm": [0.2, 0.25, 0.7, 0.85],
        }
        self.assertEqual(
            candidate_roi_norm(candidate, (100, 100)),
            (0.2, 0.25, 0.7, 0.85),
        )

    def test_far_open_vocab_candidate_is_not_a_held_reference(self) -> None:
        hand = [0.35, 0.3, 0.65, 0.8]
        far = {
            "track_id": 900001,
            "class": "query object",
            "bbox_norm": [0.8, 0.05, 0.95, 0.2],
        }
        result = resolve_reference_candidate(
            "held_by_hand",
            [far],
            hand_bbox=hand,
        )
        self.assertEqual(result.reason, "held_hand_roi")
        self.assertIsNone(result.candidate["track_id"])
        self.assertNotEqual(result.candidate["class"], far["class"])

    def test_held_reference_score_floor_excludes_weak_candidate(self) -> None:
        weak = {
            "track_id": 900002,
            "class": "query object",
            "bbox_norm": [0.68, 0.50, 0.74, 0.56],
        }
        result = resolve_reference_candidate(
            "held_by_hand",
            [weak],
            hand_bbox=self.hand,
            minimum_held_score=0.15,
        )
        self.assertEqual(result.reason, "held_hand_roi")
        self.assertIsNone(result.candidate["track_id"])


class AsyncIdentifierTests(unittest.TestCase):
    class _Backend:
        def identify(self, image, *, query=""):
            return {"label": "wireless earbud", "confidence": 0.92}

    def test_unconfigured_backend_is_explicitly_unknown(self) -> None:
        request = IdentificationRequest("req", 12, 3, "object:3", 7, 2_000, image=None)
        identifier = AsyncObjectIdentifier()
        result = identifier.submit(request)
        self.assertIsNotNone(result)
        self.assertEqual(result.state, "unknown")
        self.assertEqual(result.reason, "identifier_unavailable")
        identifier.close()

    def test_result_token_validation_rejects_old_epoch(self) -> None:
        request = IdentificationRequest("req", 12, 3, "object:3", 7, 2_000, image=None)
        identifier = AsyncObjectIdentifier()
        result = identifier.submit(request)
        assert result is not None
        self.assertFalse(identifier.accept_result(result, current_epoch=8, current_request_id="req", current_track_id=3, now_ms=1_000))
        self.assertTrue(identifier.accept_result(result, current_epoch=7, current_request_id="req", current_track_id=3, now_ms=1_000))
        identifier.close()

    def test_async_frames_accumulate_consensus_without_overwriting_future(self) -> None:
        identifier = AsyncObjectIdentifier(
            self._Backend(),
            consensus_frames=3,
            consensus_margin=0.08,
        )
        try:
            results = []
            base_ms = int(time.time() * 1000)
            for frame_id in (1, 2, 3):
                request = IdentificationRequest(
                    "req-consensus",
                    frame_id,
                    3,
                    "object:3",
                    7,
                    base_ms + 10_000,
                    image=frame_id,
                )
                result = None
                for _ in range(100):
                    result = identifier.submit(request)
                    if result is None:
                        result = identifier.poll(now_ms=base_ms + frame_id)
                    if result is not None:
                        break
                    time.sleep(0.001)
                self.assertIsNotNone(result)
                results.append(result)
            self.assertEqual(results[0].state, "unknown")
            self.assertEqual(results[1].state, "unknown")
            self.assertEqual(results[2].state, "identified")
            self.assertEqual(results[2].label, "wireless earbud")
        finally:
            identifier.close()


if __name__ == "__main__":
    unittest.main()
