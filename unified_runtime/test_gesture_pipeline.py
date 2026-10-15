from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from common.frame_packet import FramePacket
from unified_runtime.gesture_pipeline import SharedGesturePipeline


class SharedGesturePipelineTests(unittest.TestCase):
    @staticmethod
    def _single_index_landmarks(x_offset: float = 0.0) -> list[dict[str, float]]:
        landmarks = [
            {"x": 0.5 + x_offset, "y": 0.65, "z": 0.0}
            for _ in range(21)
        ]
        landmarks[0].update(x=0.5 + x_offset, y=0.8)
        landmarks[9].update(x=0.5 + x_offset, y=0.6)
        for index, y in zip((5, 6, 7, 8), (0.55, 0.4, 0.25, 0.1)):
            landmarks[index].update(x=0.5 + x_offset, y=y)
        landmarks[4].update(x=0.42 + x_offset, y=0.65)
        for joints in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            for index, (x, y) in zip(
                joints,
                ((0.5, 0.6), (0.55, 0.55), (0.57, 0.6), (0.55, 0.65)),
            ):
                landmarks[index].update(x=x + x_offset, y=y)
        return landmarks

    def test_disabled_pipeline_still_produces_neutral_shared_state(self) -> None:
        pipeline = SharedGesturePipeline(
            {"enabled": False, "single_finger_command": {"enabled": True}},
            model_root=Path("."),
        )
        frame = pipeline.process(
            FramePacket("reb_vision", 1, 1000, np.zeros((32, 48, 3), np.uint8)),
            pointing_required=False,
        )
        self.assertFalse(pipeline.enabled)
        self.assertFalse(frame.pointing_pose_valid)
        self.assertIsNone(frame.pointing_ray)
        pipeline.close()

    def test_two_hands_have_independent_detectors_and_output_tracks(self) -> None:
        class FakeGestureEngine:
            def infer(self, _frame: np.ndarray) -> dict[str, object]:
                hands = [
                    {
                        "hand_track_id": 1,
                        "name": "Open_Palm",
                        "score": 0.95,
                        "handedness": "left",
                        "handedness_score": 0.99,
                        "landmarks": [
                            {"x": 0.3, "y": 0.5, "z": 0.0}
                            for _ in range(21)
                        ],
                        "fingertips": [],
                    },
                    {
                        "hand_track_id": 2,
                        "name": "Pointing_Up",
                        "score": 0.93,
                        "handedness": "right",
                        "handedness_score": 0.98,
                        "landmarks": SharedGesturePipelineTests._single_index_landmarks(0.2),
                        "fingertips": [],
                    },
                ]
                return {**hands[0], "primary_hand_track_id": 1, "hands": hands}

            def close(self) -> None:
                return None

        pipeline = SharedGesturePipeline(
            {
                "enabled": False,
                "single_finger_command": {
                    "enabled": True,
                    "command": "CROSS_EYES",
                    "allowed_fingers": ["index"],
                    "height_margin_ratio": 0.45,
                    "minimum_straightness": 0.82,
                    "fold_tolerance_ratio": 0.18,
                    "score_threshold": 0.75,
                    "window_size": 1,
                    "confirm_frames": 1,
                    "release_frames": 1,
                    "max_upward_deviation_deg": 30.0,
                    "minimum_hold_s": 0.0,
                    "neutral_rearm_s": 0.0,
                    "heartbeat_interval_s": 0.5,
                },
            },
            model_root=Path("."),
        )
        pipeline.engine = FakeGestureEngine()  # type: ignore[assignment]
        packet = FramePacket(
            "reb_vision",
            1,
            1000,
            np.zeros((100, 200, 3), np.uint8),
        )
        frame = pipeline.process(
            packet,
            pointing_required=False,
            run_inference=True,
        )
        self.assertEqual([hand.hand_track_id for hand in frame.hands], [1, 2])
        self.assertFalse(frame.hands[0].lifecycle.actionable)
        self.assertTrue(frame.hands[1].lifecycle.actionable)
        self.assertFalse(frame.hands[0].pointing_pose_valid)
        self.assertTrue(frame.hands[1].pointing_pose_valid)
        self.assertEqual(frame.raw["hand_track_id"], 2)

        perception = pipeline.perception(packet, frame)
        self.assertIsNotNone(perception)
        assert perception is not None
        self.assertEqual(len(perception["tracks"]), 2)
        self.assertEqual(len(perception["hands"]), 2)
        self.assertEqual(
            {item["hand_track_id"] for item in perception["tracks"]},
            {1, 2},
        )
        pipeline.close()


if __name__ == "__main__":
    unittest.main()
