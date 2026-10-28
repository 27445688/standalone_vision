"""End-to-end with the real models on a synthetic two-person video.

Skipped unless Ultralytics, the model files and the public sample photos
(matplotlib, scikit-image, scikit-learn) are available.  Room output goes to
an unreachable local address, so nothing is published anywhere.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vision_service.config import project_path

ROOT = Path(__file__).resolve().parents[1]
NEEDED_MODULES = ("ultralytics", "matplotlib", "skimage", "sklearn", "mediapipe")
NEEDED_FILES = ("models/yolo26s.pt", "models/face/face_detection_yunet_2023mar.onnx",
                "models/face/face_recognition_sface_2021dec.onnx", "models/gesture_recognizer.task",
                "models/emotieff/enet_b2_7.onnx")
AVAILABLE = (all(importlib.util.find_spec(name) for name in NEEDED_MODULES)
             and all(project_path(name).is_file() for name in NEEDED_FILES))


def two_person_frame() -> np.ndarray:
    from matplotlib import cbook
    from skimage import data as skdata
    from sklearn.datasets import load_sample_image

    image = cv2.resize(cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2BGR), (1920, 1080))
    image[380:942, 260:740] = cv2.resize(cv2.imread(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)), (480, 562))
    image[520:940, 1240:1660] = cv2.resize(cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR), (420, 420))
    return image


@unittest.skipUnless(AVAILABLE, "real models or sample images not available")
class RealModelTests(unittest.TestCase):
    def test_build_and_run_on_a_video(self) -> None:
        from vision_service.app import build
        from vision_service.config import load_deployment, load_vision

        with tempfile.TemporaryDirectory() as directory:
            video = str(Path(directory) / "two_people.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (1920, 1080))
            base = two_person_frame()
            for _ in range(12):
                writer.write(base)
            writer.release()

            deployment = json.loads((ROOT / "config" / "deployment.json").read_text(encoding="utf-8"))
            deployment["room_server"]["url"] = "ws://127.0.0.1:9/robot"
            deployment["robots"]["A"]["http_port"] = 0
            deployment_path = Path(directory) / "deployment.json"
            deployment_path.write_text(json.dumps(deployment), encoding="utf-8")
            vision = json.loads((ROOT / "config" / "vision.json").read_text(encoding="utf-8"))
            vision["description"]["enabled"] = False
            vision["preview"]["enabled"] = False
            vision["runtime"]["state_dir"] = str(Path(directory) / "state")
            vision_path = Path(directory) / "vision.json"
            vision_path.write_text(json.dumps(vision), encoding="utf-8")

            app = build(load_deployment(deployment_path), load_vision(vision_path), source="file", file=video,
                        headless=True)
            if (os.cpu_count() or 1) > 1:  # loading YOLO must not leave the face models single-threaded
                self.assertGreater(cv2.getNumThreads(), 1)
            seen: set[str] = set()
            process = app.parts.pipeline.process

            def recording(frame):
                result = process(frame)
                seen.update(person.subject_id for person in result.people if person.face is not None)
                return result

            app.parts.pipeline.process = recording
            try:
                app.run(max_frames=8)
                state = app.state()
                people = state["people"]
                self.assertEqual(len(seen), 2, seen)
                self.assertGreaterEqual(len(people), 1, people)
                self.assertTrue(all(person["face_bbox"] for person in people), people)
                self.assertTrue(all(person["subject_id"].startswith("person_") for person in people))
                self.assertEqual(state["gaze"]["mode"], "default")
                self.assertTrue(app.health()["ready"])
                status, reply = app.parts.gaze.look_at({"subject_id": people[0]["subject_id"]})
                self.assertEqual((status, reply["state"]), (200, "tracking"))
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()
