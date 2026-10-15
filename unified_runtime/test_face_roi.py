from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from common.frame_packet import FramePacket
from unified_runtime.face_engine import FaceEngine


class _Backend:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def detect(self, frame):
        self.shapes.append((frame.shape[1], frame.shape[0]))
        return [
            SimpleNamespace(
                bbox=np.asarray([20, 30, 120, 150], dtype=np.float32),
                kps=None,
                det_score=0.9,
                normed_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
            )
        ]


class _MissThenFaceBackend(_Backend):
    def detect(self, frame):
        self.shapes.append((frame.shape[1], frame.shape[0]))
        if len(self.shapes) == 1:
            return []
        return [
            SimpleNamespace(
                bbox=np.asarray([20, 30, 120, 150], dtype=np.float32),
                kps=None,
                det_score=0.9,
                normed_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
            )
        ]


class FaceROITests(unittest.TestCase):
    def test_successful_roi_does_not_trigger_periodic_full_search(self):
        engine = FaceEngine.__new__(FaceEngine)
        engine.backend = _Backend()
        engine.roi_config = {
            "enabled": True,
            "fallback_full_analysis": True,
        }
        frame = np.zeros((400, 600, 3), np.uint8)
        person = {"track_id": 1, "label": "person", "bbox_norm": [.1, .1, .5, .9]}
        engine._detect_observations(FramePacket("test", 1, 1000, frame), [person], None)
        self.assertEqual(len(engine.backend.shapes), 1)
        _, source = engine._detect_observations(FramePacket("test", 2, 2100, frame), [person], None)
        self.assertEqual(len(engine.backend.shapes), 2)
        self.assertNotEqual(engine.backend.shapes[-1], (600, 400))
        self.assertEqual(source, "person_roi_source")

    def test_person_roi_uses_source_resolution_and_global_coordinates(self) -> None:
        engine = object.__new__(FaceEngine)
        engine.backend = _Backend()
        engine.roi_config = {
            "enabled": True,
            "upper_body_ratio": 0.5,
            "expand_x_ratio": 0.0,
            "expand_top_ratio": 0.0,
            "max_people": 4,
            "fallback_full_analysis": True,
        }
        source = FramePacket(
            "reb_vision",
            1,
            1,
            np.zeros((1440, 2560, 3), dtype=np.uint8),
        )
        analysis = FramePacket(
            "reb_vision",
            1,
            1,
            np.zeros((720, 1280, 3), dtype=np.uint8),
        )
        observations, inference_source = engine._detect_observations(
            source,
            [
                {
                    "track_id": 8,
                    "label": "person",
                    "fresh": True,
                    "bbox_norm": [0.25, 0.1, 0.75, 0.9],
                    "area_ratio": 0.4,
                }
            ],
            analysis,
        )
        self.assertEqual(inference_source, "person_roi_source")
        self.assertEqual(engine.backend.shapes, [(1280, 576)])
        self.assertEqual(observations[0].bbox, (660.0, 174.0, 760.0, 294.0))

    def test_person_roi_miss_defers_full_frame_detection_to_next_cycle(self) -> None:
        engine = object.__new__(FaceEngine)
        engine.backend = _MissThenFaceBackend()
        engine.roi_config = {
            "enabled": True,
            "upper_body_ratio": 0.5,
            "expand_x_ratio": 0.0,
            "expand_top_ratio": 0.0,
            "max_people": 1,
            "fallback_full_analysis": True,
            "defer_full_analysis_fallback": True,
        }
        source = FramePacket(
            "reb_vision", 1, 1, np.zeros((1440, 2560, 3), dtype=np.uint8)
        )
        analysis = FramePacket(
            "reb_vision", 1, 1, np.zeros((720, 1280, 3), dtype=np.uint8)
        )
        person = {
            "track_id": 8,
            "label": "person",
            "fresh": True,
            "bbox_norm": [0.25, 0.1, 0.75, 0.9],
            "area_ratio": 0.4,
        }

        observations, source_name = engine._detect_observations(
            source, [person], analysis
        )
        self.assertEqual(observations, [])
        self.assertEqual(source_name, "person_roi_miss")
        self.assertEqual(engine.backend.shapes, [(1280, 576)])

        observations, source_name = engine._detect_observations(
            source, [person], analysis
        )
        self.assertEqual(source_name, "deferred_analysis_fallback")
        self.assertEqual(engine.backend.shapes, [(1280, 576), (1280, 720)])
        self.assertEqual(len(observations), 1)

    def test_reload_face_command_resets_cached_track_identity(self) -> None:
        class _Library:
            index_revision = 1

            def refresh_index(self, *, force=False):
                self.index_revision += 1
                return {
                    "reloaded": True,
                    "available": True,
                    "revision": self.index_revision,
                    "people": 2,
                    "samples": 18,
                }

        track = SimpleNamespace(
            identity_name="旧姓名",
            identity_candidate="旧姓名",
            identity_score=0.9,
            identity_margin=0.2,
            identity_votes=6,
            identity_history=[("旧姓名", 0.9)],
            last_recognition_frame=99,
        )
        engine = object.__new__(FaceEngine)
        engine.library = _Library()
        engine._library_revision = 1
        engine.tracker = SimpleNamespace(tracks={1: track})

        events = engine.apply_command(
            {"action": "reload_face", "request_id": "reload_1"}
        )
        self.assertEqual(events[0]["state"], "completed")
        self.assertEqual(events[0]["identity_tracks_reset"], 1)
        self.assertIsNone(track.identity_name)
        self.assertEqual(track.identity_history, [])
        self.assertEqual(track.last_recognition_frame, -1)


if __name__ == "__main__":
    unittest.main()
