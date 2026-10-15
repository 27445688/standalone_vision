"""Largest live source-pixel face wins; only exact area ties keep focus."""
from __future__ import annotations

import copy
import unittest

from unified_runtime.face_attention import FaceAttentionSelector
from unified_runtime.object_attention import CameraMotionEstimate
from unified_runtime.output_projection import compact_face


def face(track_id, box=(0, 0, 10, 10), **fields):
    return {"track_id": track_id, "name": None, "state": "tracked", "fresh": True,
            "bbox": dict(zip(("x1", "y1", "x2", "y2"), box)), **fields}


def perception(tracks, *, captured_at_ms=1000, **fields):
    return {"frame_id": captured_at_ms, "tracks": tracks,
            "frame_size": [2000, 2000],
            "captured_at_ms": captured_at_ms, "expires_at_ms": captured_at_ms + 500,
            **fields}


class FaceAttentionSelectorTests(unittest.TestCase):
    def selector(self):
        # Disable old waiting solely so other regressions exercise their branch.
        return FaceAttentionSelector({"stable_ms": 0, "stable_frames": 1})

    def test_first_frame_needs_no_stability_wait(self):
        selector = FaceAttentionSelector({"stable_ms": 90000, "stable_frames": 100})
        decision = selector.select(perception([face(1)]), at_ms=1000)
        self.assertIsNotNone(decision.track)
        self.assertEqual(decision.track["track_id"], 1)

    def test_larger_box_beats_name_confidence_and_cached_area_ratio(self):
        small = face(1, name="Known", confidence=.99, detection_confidence=.99, area_ratio=.99)
        large = face(2, (100, 100, 120, 120), confidence=.1, detection_confidence=.1, area_ratio=.001)
        decision = self.selector().select(perception([small, large]), at_ms=1000)
        self.assertEqual(decision.track["track_id"], 2)

    def test_larger_face_switches_on_next_frame_without_confirmation(self):
        selector = self.selector()
        selector.select(perception([face(1), face(2, (20, 0, 29, 10))]), at_ms=1000)
        decision = selector.select(perception([face(1), face(2, (20, 0, 31, 10))],
                                              captured_at_ms=1010), at_ms=1010)
        self.assertEqual(decision.track["track_id"], 2)

    def test_equal_area_keeps_current_despite_input_order_and_new_position(self):
        selector = self.selector()
        selector.select(perception([face(2)]), at_ms=1000)
        decision = selector.select(perception([face(1), face(2, (30, 0, 40, 10))],
                                              captured_at_ms=1010), at_ms=1010)
        self.assertEqual(decision.track["track_id"], 2)
        self.assertEqual(decision.track["bbox"]["x1"], 30)

    def test_initial_equal_area_choice_is_deterministic(self):
        a, b = face(1), face(2, (20, 0, 30, 10))
        first = self.selector().select(perception([a, b]), at_ms=1000)
        reversed_order = self.selector().select(perception([b, a]), at_ms=1000)
        self.assertEqual(first.track["track_id"], reversed_order.track["track_id"])

    def test_lost_current_immediately_selects_remaining_face(self):
        selector = self.selector()
        selector.select(perception([face(1, (0, 0, 20, 20)), face(2)]), at_ms=1000)
        decision = selector.select(perception([face(2)], captured_at_ms=1010), at_ms=1010)
        self.assertIsNotNone(decision.track)
        self.assertEqual(decision.track["track_id"], 2)

    def test_area_uses_same_rounded_integer_bbox_as_wire_output(self):
        selector = self.selector()
        selector.select(perception([face(2)]), at_ms=1000)
        # Float area is larger for face 1, but both wire boxes have area 100.
        a, b = face(1, (.1, .1, 10.49, 10.49)), face(2)
        decision = selector.select(perception([a, b], captured_at_ms=1010), at_ms=1010)
        self.assertEqual(decision.track["track_id"], 2)
        box = compact_face(perception([a, b]), decision.track)["tracks"][0]["bbox"]
        self.assertEqual((box["x2"] - box["x1"]) * (box["y2"] - box["y1"]), 100)

    def test_names_ids_pointing_and_runtime_target_cannot_override_largest(self):
        for reference in ("scene", "speaker", "current", "pointing"):
            with self.subTest(reference=reference):
                selector = self.selector()
                small, large = face(1, name="Known"), face(2, (100, 0, 120, 20))
                selector.apply_command({"action": "track_face", "target": "face", "name": "Known",
                    "track_id": 1, "reference": reference, "issued_at_ms": 1000}, at_ms=1000)
                selected = selector.select(perception([small, large], target=small), at_ms=1000)
                self.assertEqual(selected.track["track_id"], 2)

    def test_asr_motion_and_elapsed_scan_time_cannot_override_largest(self):
        selector = self.selector()
        selector.select(perception([face(1)]), at_ms=1000)
        selector.note_asr({"text": "hello", "speaker_confirmed": True}, at_ms=1010)
        for now in (1100, 1500, 20000):
            with self.subTest(at_ms=now):
                small = face(1, motion_offset_norm=10., detection_confidence=.99)
                large = face(2, (0, 0, 20, 20), detection_confidence=.1)
                decision = selector.select(perception([small, large], captured_at_ms=now),
                    camera_motion=CameraMotionEstimate.translation(1., 1., source="test"), at_ms=now)
                self.assertEqual(decision.track["track_id"], 2)

    def test_prepare_command_does_not_bind_name_or_current_face(self):
        selector = self.selector()
        selector.select(perception([face(1)]), at_ms=1000)
        command = {"action": "track_face", "intent": "identify_face", "reference": "current"}
        prepared = selector.prepare_command(command)
        self.assertEqual(prepared, command)
        self.assertIsNot(prepared, command)

    def test_invalid_stale_or_untracked_boxes_cannot_win(self):
        invalid = [face(9, (0, 0, 1000, 1000), fresh=False),
                   face(8, (0, 0, 1000, 1000), state="lost"),
                   face(7, (0, 0, 1000, 1000), state="tentative"),
                   face(6, (0, 0, float("inf"), 100)),
                   face(5, (0, 0, float("nan"), 100)),
                   face(4, (10, 0, 0, 100)), face(3, (0, 0, .4, 100)),
                   {"track_id": 2, "bbox": {"x1": 0}}, None]
        decision = self.selector().select(perception(invalid + [face(0)]), at_ms=1000)
        self.assertEqual(decision.track["track_id"], 0)

    def test_out_of_source_large_box_cannot_hide_valid_small_face(self):
        for invalid_box in ((0, 0, 101, 90), (0, 0, 90, 101)):
            with self.subTest(box=invalid_box):
                frame = perception([face(1, invalid_box), face(2)], frame_size=[100, 100])
                decision = self.selector().select(frame, at_ms=1000)
                self.assertEqual(decision.track["track_id"], 2)
                self.assertEqual(len(compact_face(frame, decision.track)["tracks"]), 1)

    def test_explicit_source_width_height_take_precedence_over_frame_size(self):
        frame = perception([face(1, (0, 0, 80, 80)), face(2)],
                           frame_width=50, frame_height=50)
        self.assertEqual(self.selector().select(frame, at_ms=1000).track["track_id"], 2)

    def test_invalid_explicit_source_dimensions_reject_observation(self):
        for dimensions in ({"frame_size": None}, {"frame_size": [100]},
                           {"frame_size": [100.5, 100]}, {"frame_size": [True, 100]},
                           {"frame_width": 100}):
            with self.subTest(dimensions=dimensions):
                frame = perception([face(1)], **dimensions)
                self.assertIsNone(self.selector().select(frame, at_ms=1000).track)

    def test_missing_dimensions_remain_compatible_and_rounded_boundary_is_valid(self):
        selector = self.selector()
        legacy = {"tracks": [face(1)], "expires_at_ms": 1500}
        self.assertEqual(selector.select(legacy, at_ms=1000).track["track_id"], 1)
        boundary = perception([face(2, (0, 0, 100.49, 100.49)), face(1)], frame_size=[100, 100])
        selected = selector.select(boundary, at_ms=1000)
        self.assertEqual(selected.track["track_id"], 2)
        self.assertEqual(compact_face(boundary, selected.track)["tracks"][0]["area_ratio"], 1.0)

    def test_expired_frame_is_not_selected_even_when_track_says_fresh(self):
        selector = self.selector()
        decision = selector.select(perception([face(1)], expires_at_ms=1000), at_ms=1000)
        self.assertIsNone(decision.track)
        self.assertIsNone(selector.current_track_id)

    def test_capture_time_and_ttl_reject_stale_or_future_observations(self):
        for captured, now in ((1000, 1500), (1100, 1000)):
            with self.subTest(captured=captured, now=now):
                frame = {"tracks": [face(1)], "captured_at_ms": captured, "ttl_ms": 500}
                self.assertIsNone(self.selector().select(frame, at_ms=now).track)

    def test_empty_frame_revokes_old_coordinates(self):
        selector = self.selector()
        selector.select(perception([face(1)]), at_ms=1000)
        empty = selector.select(perception([], captured_at_ms=1010), at_ms=1010)
        self.assertIsNone(empty.track)
        self.assertIsNone(selector.current_track_id)

    def test_pause_survives_asr_and_rejected_command_then_finish_restores(self):
        selector = self.selector()
        selector.select(perception([face(1)]), at_ms=1000)
        selector.apply_command({"action": "clear_tracking", "target": "face"}, at_ms=1010)
        selector.note_asr({"text": "hello"}, at_ms=1020)
        selector.apply_command({"action": "track_face", "target": "face"}, accepted=False, at_ms=1030)
        self.assertIsNone(selector.select(perception([face(1)]), at_ms=1040).track)
        selector.finish_task()
        self.assertEqual(selector.select(perception([face(1)]), at_ms=1050).track["track_id"], 1)

    def test_accepted_face_command_resumes_and_disabled_still_blocks(self):
        selector = self.selector()
        selector.apply_command({"action": "clear_tracking", "target": "all"})
        selector.apply_command({"action": "track_face", "target": "face"})
        resumed = selector.select(perception([face(1)]), at_ms=1000)
        self.assertIsNotNone(resumed.track)
        self.assertEqual(resumed.track["track_id"], 1)
        disabled = FaceAttentionSelector({"enabled": False})
        disabled.apply_command({"action": "track_face", "target": "face"})
        self.assertIsNone(disabled.select(perception([face(1)]), at_ms=1000).track)

    def test_selection_does_not_mutate_perception_and_reports_current_decision(self):
        selector = self.selector()
        frame = perception([face(1)])
        before = copy.deepcopy(frame)
        decision = selector.select(frame, at_ms=1000)
        self.assertEqual(frame, before)
        self.assertIs(selector.last_decision, decision)
        self.assertEqual(selector.current_track_id, 1)


if __name__ == "__main__":
    unittest.main()
