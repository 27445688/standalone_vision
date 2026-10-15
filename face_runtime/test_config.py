from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .face_library import FaceLibrary
from .main import (
    FaceObservation,
    FaceTrack,
    FaceTrackManager,
    InsightFaceBackend,
    OpenCVSFaceBackend,
    build_face_backend,
    default_gesture_config,
    default_avoidance_config,
    gesture_request_id_for_action,
    resolve_current_face_reference,
    resolve_gesture_model_path,
)


class RuntimeConfigTests(unittest.TestCase):
    @staticmethod
    def _face(track_id: int, name: str | None) -> FaceTrack:
        track = FaceTrack(
            track_id,
            (10.0 * track_id, 10.0, 10.0 * track_id + 20.0, 40.0),
            0.9,
            None,
            1,
            1,
            10.0,
        )
        track.identity_name = name
        return track

    def test_face_shared_and_gesture_configs_have_distinct_ownership(self) -> None:
        face_config = json.loads(
            (Path(__file__).with_name("config.json")).read_text(encoding="utf-8")
        )
        shared = default_avoidance_config()
        gesture = default_gesture_config()
        self.assertIn(face_config["model_backend"], {"insightface", "opencv_sface"})
        self.assertEqual(face_config["preview"]["enabled"], True)
        self.assertIn("face", shared)
        self.assertIn("enabled", shared["face"])
        self.assertNotIn("model_backend", shared["face"])
        self.assertNotIn("preview", shared)
        self.assertNotIn("gesture", shared)
        self.assertIn("single_finger_command", gesture)
        self.assertNotIn("execution", gesture)

    def test_face_backend_selector_is_required_and_strict(self) -> None:
        config = {
            "model_backend": "insightface",
            "model": {"name": "buffalo_l"},
            "opencv_sface": {},
        }
        self.assertIsInstance(
            build_face_backend(config),
            InsightFaceBackend,
        )
        opencv_config = dict(config)
        opencv_config["model_backend"] = "opencv_sface"
        self.assertIsInstance(
            build_face_backend(opencv_config),
            OpenCVSFaceBackend,
        )
        missing = dict(config)
        del missing["model_backend"]
        with self.assertRaises(ValueError):
            build_face_backend(missing)
        for invalid in ("", "SFACE", "legacy", None, 1):
            with self.subTest(invalid=invalid):
                invalid_config = dict(config)
                invalid_config["model_backend"] = invalid
                with self.assertRaises(ValueError):
                    build_face_backend(invalid_config)

    def test_opencv_sface_adapts_yunet_box_and_normalizes_embedding(self) -> None:
        class FakeDetector:
            input_size = None

            def setInputSize(self, value):
                self.input_size = value

            def detect(self, frame):
                row = np.asarray(
                    [
                        10,
                        20,
                        30,
                        40,
                        14,
                        28,
                        34,
                        28,
                        24,
                        38,
                        16,
                        50,
                        32,
                        50,
                        0.9,
                    ],
                    dtype=np.float32,
                )
                return 1, row.reshape(1, -1)

        class FakeRecognizer:
            def alignCrop(self, frame, face):
                return np.ones((112, 112, 3), dtype=np.uint8)

            def feature(self, image):
                return np.asarray([3.0, 4.0], dtype=np.float32)

        backend = OpenCVSFaceBackend({})
        backend.detector = FakeDetector()
        backend.recognizer = FakeRecognizer()
        detections = backend.detect(np.zeros((80, 100, 3), dtype=np.uint8))

        self.assertEqual(backend.detector.input_size, (100, 80))
        self.assertEqual(len(detections), 1)
        np.testing.assert_allclose(detections[0].bbox, [10, 20, 40, 60])
        np.testing.assert_allclose(detections[0].normed_embedding, [0.6, 0.8])
        self.assertAlmostEqual(detections[0].det_score, 0.9, places=5)

    def test_bundled_opencv_sface_model_files_exist(self) -> None:
        backend = build_face_backend(
            {
                "model_backend": "opencv_sface",
                "opencv_sface": {
                    "detector_model": (
                        "model/opencv/face_detection_yunet_2023mar.onnx"
                    ),
                    "recognizer_model": (
                        "model/opencv/face_recognition_sface_2021dec.onnx"
                    ),
                },
            }
        )
        self.assertTrue(backend.detector_path.is_file())
        self.assertTrue(backend.recognizer_path.is_file())

    def test_face_library_keeps_arcface_and_sface_indexes_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arcface = FaceLibrary(root, embedding_model="arcface")
            sface = FaceLibrary(root, embedding_model="sface")
            self.assertNotEqual(arcface.index_path, sface.index_path)
            self.assertEqual(arcface.index_path.name, "arcface_index.npz")
            self.assertEqual(sface.index_path.name, "sface_index.npz")

            np.savez_compressed(
                sface.index_path,
                embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
                labels=np.asarray([1], dtype=np.int32),
                centroids=np.asarray([[1.0, 0.0]], dtype=np.float32),
                centroid_labels=np.asarray([1], dtype=np.int32),
                embedding_model=np.asarray("arcface"),
            )
            self.assertIsNone(sface.load_index(force=True))

    def test_face_library_hot_reloads_an_externally_replaced_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = FaceLibrary(root, embedding_model="sface")

            def replace_index(label_id: int, name: str) -> None:
                next_index = root / f"next_{label_id}.npz"
                np.savez_compressed(
                    next_index,
                    embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
                    labels=np.asarray([label_id], dtype=np.int32),
                    centroids=np.asarray([[1.0, 0.0]], dtype=np.float32),
                    centroid_labels=np.asarray([label_id], dtype=np.int32),
                    embedding_model=np.asarray("sface"),
                )
                next_labels = root / f"next_{label_id}.json"
                next_labels.write_text(
                    json.dumps({str(label_id): name}),
                    encoding="utf-8",
                )
                os.replace(next_index, library.index_path)
                os.replace(next_labels, library.labels_path)

            replace_index(1, "alice")
            first = library.match([1.0, 0.0], threshold=0.1, margin=0.0)
            first_revision = library.index_revision
            self.assertTrue(first["matched"])
            self.assertEqual(first["name"], "alice")

            # Simulate register.bat completing in another process: both files
            # are atomically replaced while this library keeps running.
            replace_index(2, "bob")
            second = library.match([1.0, 0.0], threshold=0.1, margin=0.0)
            self.assertTrue(second["matched"])
            self.assertEqual(second["name"], "bob")
            self.assertGreater(library.index_revision, first_revision)

    def test_face_library_hot_reload_revokes_a_deleted_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = FaceLibrary(root, embedding_model="sface")
            np.savez_compressed(
                library.index_path,
                embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
                labels=np.asarray([1], dtype=np.int32),
                centroids=np.asarray([[1.0, 0.0]], dtype=np.float32),
                centroid_labels=np.asarray([1], dtype=np.int32),
                embedding_model=np.asarray("sface"),
            )
            library.labels_path.write_text(
                json.dumps({"1": "alice"}),
                encoding="utf-8",
            )
            self.assertTrue(
                library.match([1.0, 0.0], threshold=0.1, margin=0.0)["matched"]
            )
            revision = library.index_revision
            library.index_path.unlink()
            library.labels_path.unlink()
            missing = library.match([1.0, 0.0], threshold=0.1, margin=0.0)
            self.assertFalse(missing["matched"])
            self.assertGreater(library.index_revision, revision)

    def test_sface_match_supports_old_top_sample_and_support_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory), embedding_model="sface")
            np.savez_compressed(
                library.index_path,
                embeddings=np.asarray(
                    [
                        [1.0, 0.0],
                        [0.98, 0.02],
                        [0.0, 1.0],
                        [0.1, 0.9],
                    ],
                    dtype=np.float32,
                ),
                labels=np.asarray([1, 1, 2, 2], dtype=np.int32),
                centroids=np.empty((0, 2), dtype=np.float32),
                centroid_labels=np.empty((0,), dtype=np.int32),
                embedding_model=np.asarray("sface"),
            )
            library.labels_path.write_text(
                json.dumps({"1": "alice", "2": "bob"}),
                encoding="utf-8",
            )
            matched = library.match(
                [1.0, 0.0],
                threshold=0.45,
                margin=0.06,
                support_threshold=0.38,
                min_support=2,
                top_samples=3,
            )
            self.assertTrue(matched["matched"])
            self.assertEqual(matched["name"], "alice")
            self.assertEqual(matched["support"], 2)

            rejected = library.match(
                [1.0, 0.0],
                threshold=0.45,
                margin=0.06,
                support_threshold=0.38,
                min_support=3,
                top_samples=3,
            )
            self.assertFalse(rejected["matched"])

    def test_gesture_model_resolves_inside_gesture_runtime(self) -> None:
        model_path = resolve_gesture_model_path(default_gesture_config())
        self.assertEqual(model_path.parent.parent.name, "gesture_runtime")
        self.assertTrue(model_path.is_file())

    def test_insightface_cuda_initialization_falls_back_to_cpu_once(self) -> None:
        attempts: list[tuple[list[str], int]] = []

        class FakeFaceAnalysis:
            def __init__(self, **kwargs):
                self.providers = list(kwargs["providers"])
                self.models = {}

            def prepare(self, *, ctx_id, det_size):
                attempts.append((self.providers, ctx_id))
                if "CUDAExecutionProvider" in self.providers:
                    raise RuntimeError("CUDA DLL unavailable")

        insightface_package = types.ModuleType("insightface")
        insightface_app = types.ModuleType("insightface.app")
        insightface_app.FaceAnalysis = FakeFaceAnalysis
        insightface_package.app = insightface_app
        with patch.dict(
            sys.modules,
            {"insightface": insightface_package, "insightface.app": insightface_app},
        ):
            backend = InsightFaceBackend(
                {
                    "name": "buffalo_l",
                    "root": "model/insightface",
                    "providers": [
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                }
            )
            backend.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            backend.ctx_id = 0
            backend.load()

        self.assertEqual(
            attempts,
            [
                (["CUDAExecutionProvider", "CPUExecutionProvider"], 0),
                (["CPUExecutionProvider"], -1),
            ],
        )
        self.assertEqual(backend.accelerator, "cpu")
        self.assertIn("CUDA session initialization failed", backend.fallback_reason)

    def test_only_track_gesture_retains_the_gesture_request_id(self) -> None:
        self.assertEqual(
            gesture_request_id_for_action("track_gesture", "req_gesture"),
            "req_gesture",
        )
        self.assertIsNone(
            gesture_request_id_for_action("track_object", "req_object")
        )

    def test_face_track_reacquires_by_embedding_within_time_memory(self) -> None:
        manager = FaceTrackManager(
            {
                "max_missed_frames": 90,
                "reacquire_memory_s": 2.5,
                "min_embedding_similarity": 0.45,
            }
        )
        embedding = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        first = FaceObservation((5, 5, 25, 25), 0.9, embedding, object())
        self.assertEqual(
            manager.update([first], 1, 10.0, 100, 100)[0].track_id,
            1,
        )
        manager.update([], 2, 11.0, 100, 100)
        returning = FaceObservation((70, 70, 90, 90), 0.9, embedding, object())
        reacquired = manager.update([returning], 3, 12.4, 100, 100)
        self.assertEqual(reacquired[0].track_id, 1)
        self.assertEqual(reacquired[0].state, "tracked")

    def test_face_track_private_memory_expires_by_time(self) -> None:
        manager = FaceTrackManager(
            {"max_missed_frames": 90, "reacquire_memory_s": 2.5}
        )
        first = FaceObservation((5, 5, 25, 25), 0.9, None, object())
        manager.update([first], 1, 10.0, 100, 100)
        remaining = manager.update([], 2, 12.6, 100, 100)
        self.assertEqual(remaining, [])

    def test_crossing_faces_do_not_swap_track_identity(self) -> None:
        manager = FaceTrackManager(
            {
                "max_missed_frames": 90,
                "reacquire_memory_s": 2.5,
                "min_embedding_similarity": 0.45,
                "embedding_conflict_similarity": 0.45,
            }
        )
        identity_a = np.array([1.0, 0.0], dtype=np.float32)
        identity_b = np.array([0.0, 1.0], dtype=np.float32)
        initial = manager.update(
            [
                FaceObservation((5, 20, 25, 50), 0.9, identity_a, object()),
                FaceObservation((70, 20, 90, 50), 0.9, identity_b, object()),
            ],
            1,
            10.0,
            100,
            100,
        )
        self.assertEqual([track.track_id for track in initial], [1, 2])

        crossed = manager.update(
            [
                FaceObservation((70, 20, 90, 50), 0.9, identity_a, object()),
                FaceObservation((5, 20, 25, 50), 0.9, identity_b, object()),
            ],
            2,
            10.1,
            100,
            100,
        )
        by_id = {track.track_id: track for track in crossed}
        self.assertGreater(float(np.dot(by_id[1].embedding, identity_a)), 0.99)
        self.assertGreater(float(np.dot(by_id[2].embedding, identity_b)), 0.99)

    def test_current_face_reference_is_ambiguous_with_two_people(self) -> None:
        first = self._face(1, "alice")
        second = self._face(2, "bob")
        selected, state, reason, confirmed = resolve_current_face_reference(
            [first, second],
            first,
            pointing_candidate=None,
            implicit_pointing=False,
            pointing_status="idle",
        )
        self.assertIsNone(selected)
        self.assertEqual(state, "ambiguous")
        self.assertEqual(reason, "multiple_current_faces")
        self.assertFalse(confirmed)

    def test_current_face_reference_uses_confirmed_pointing_target(self) -> None:
        first = self._face(1, "alice")
        second = self._face(2, "bob")
        selected, state, reason, confirmed = resolve_current_face_reference(
            [first, second],
            first,
            pointing_candidate=second,
            implicit_pointing=True,
            pointing_status="confirmed",
        )
        self.assertIs(selected, second)
        self.assertEqual(state, "identified")
        self.assertEqual(reason, "pointing_reference_confirmed")
        self.assertTrue(confirmed)

        second.identity_name = None
        selected, state, reason, confirmed = resolve_current_face_reference(
            [first, second],
            first,
            pointing_candidate=second,
            implicit_pointing=True,
            pointing_status="confirmed",
        )
        self.assertIs(selected, second)
        self.assertEqual(state, "unknown")
        self.assertEqual(reason, "identity_unconfirmed")
        self.assertFalse(confirmed)


if __name__ == "__main__":
    unittest.main()
