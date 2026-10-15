from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from vision_service.config import AnalysisConfig, FaceConfig, VisionConfig
from vision_service.gallery.library import FaceLibrary, write_image
from vision_service.perception.face_stage import FaceStage
from vision_service.perception.fusion import PersonFaceFusion
from vision_service.perception.pipeline import PerceptionPipeline, fit_size
from vision_service.types import Box, Detection, Frame

ALICE = np.array([1.0, 0.0], np.float32)
STRANGER = np.array([0.0, 1.0], np.float32)


class FakeDetector:
    def __init__(self, people):
        self.people = people  # analysis-pixel boxes

    def detect(self, _image):
        return [Detection("person", Box(*box), 0.9, track_id) for track_id, box in self.people], []


class FakeFaceBackend:
    """Crops return one face near their top; the full image returns ``full_faces``."""

    recognition_overrides: dict = {}

    def __init__(self, analysis_shape, full_faces=(), crop_embedding=ALICE):
        self.analysis_shape = analysis_shape
        self.full_faces = list(full_faces)
        self.crop_embedding = crop_embedding
        self.calls = {"crop": 0, "full": 0}

    @staticmethod
    def _face(box, embedding):
        return SimpleNamespace(bbox=np.array(box, np.float32), kps=None, det_score=0.95, normed_embedding=embedding)

    def detect(self, image):
        if image.shape[:2] == self.analysis_shape:
            self.calls["full"] += 1
            return [self._face(box, embedding) for box, embedding in self.full_faces]
        self.calls["crop"] += 1
        height, width = image.shape[:2]
        return [self._face((width * 0.4, height * 0.25, width * 0.6, height * 0.5), self.crop_embedding)]

    def fallback_to_cpu(self, _exc):
        return False


def library_with_alice(directory: str) -> FaceLibrary:
    library = FaceLibrary(Path(directory))
    _, alice = library.ensure_person("Alice", face_id="alice")
    write_image(library.person_dir(alice) / "0001.jpg", np.full((100, 100, 3), 20, np.uint8))
    library.train(lambda _image: ALICE)
    return library


class PipelineTests(unittest.TestCase):
    def make(self, directory, people, *, full_faces=(), crop_embedding=ALICE, interval_ms=1000):
        config = VisionConfig(analysis=AnalysisConfig(max_width=640, max_height=360), face=FaceConfig(full_scan_interval_ms=interval_ms,
                                              recognition={"similarity_threshold": 0.5, "min_margin": 0.0,
                                                           "vote_window": 4, "min_votes": 2}))
        backend = FakeFaceBackend((360, 640), full_faces, crop_embedding)
        stage = FaceStage(config.face, backend, library_with_alice(directory))
        pipeline = PerceptionPipeline(config, FakeDetector(people), stage, PersonFaceFusion(), cv2)
        return pipeline, backend

    def frame(self, frame_id, timestamp_ms):
        return Frame(frame_id, timestamp_ms, np.zeros((720, 1280, 3), np.uint8))

    def test_fit_size(self) -> None:
        self.assertEqual(fit_size(1920, 1080, 1280, 720), (1280, 720))
        self.assertEqual(fit_size(640, 480, 1280, 720), (640, 480))

    def test_same_frame_faces_attach_to_people_and_get_identified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pipeline, _backend = self.make(directory, [(1, (100, 50, 400, 340))])
            states = []
            for index in range(4):
                result = pipeline.process(self.frame(index, 1000 + index * 50))
                (person,) = result.people
                states.append(person.identity_state)
            self.assertEqual(person.subject_id, "person_1")
            self.assertEqual(person.name, "Alice")
            self.assertEqual(states[0], "pending")
            self.assertEqual(states[-1], "identified")
            self.assertIsNotNone(person.face)
            self.assertTrue(person.body.x1 <= person.face.box.x1 and person.face.box.x2 <= person.body.x2)

    def test_stranger_becomes_unknown_and_lone_faces_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pipeline, _backend = self.make(directory, [], full_faces=[((10, 10, 60, 70), STRANGER)])
            for index in range(4):
                result = pipeline.process(self.frame(index, 1000 + index * 50))
            (person,) = result.people
            self.assertTrue(person.subject_id.startswith("face_"))
            self.assertIsNone(person.body)
            self.assertEqual((person.name, person.identity_state), (None, "unknown"))

    def test_full_scan_runs_on_interval_when_rois_hit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pipeline, backend = self.make(directory, [(1, (100, 50, 400, 340))], interval_ms=1000)
            for index in range(10):
                pipeline.process(self.frame(index, 1000 + index * 100))
            self.assertEqual(backend.calls["crop"], 10)
            self.assertEqual(backend.calls["full"], 1)
            pipeline.process(self.frame(10, 2000))
            self.assertEqual(backend.calls["full"], 2)


if __name__ == "__main__":
    unittest.main()
