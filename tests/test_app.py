from __future__ import annotations

import queue
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.helpers import frame, people_frame, person
from vision_service.app import Components, VisionApp
from vision_service.config import DescriptionConfig, OutputConfig, RegistrationConfig, VisionConfig, load_deployment
from vision_service.description.service import DescriptionService
from vision_service.gallery.library import FaceLibrary
from vision_service.gallery.management import FaceManagementService
from vision_service.gallery.registration import RegistrationManager
from vision_service.gaze.controller import GazeController


class FakeSource:
    def __init__(self, frames):
        self.frames = list(frames)

    def read(self, _timeout):
        return self.frames.pop(0) if self.frames else None

    def metrics(self):
        return {"source_fps": 30.0}


class FakePipeline:
    def __init__(self, scenes):
        self.scenes = scenes  # frame_id -> list[Person]

    def process(self, current):
        result = people_frame(self.scenes.get(current.frame_id, []), timestamp_ms=current.timestamp_ms,
                              frame_id=current.frame_id)
        result.timings_ms = {"detect": 5.0}
        return result


class Recorder:
    def __init__(self):
        self.messages: list[tuple[str, dict]] = []

    def publish(self, key, payload, *, expires_at_ms=None):
        self.messages.append((key, payload))

    def snapshot(self):
        return {"connected": True}

    def last(self, key):
        return next(payload for name, payload in reversed(self.messages) if name == key)


class FakePreview:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []
        self.keep_open = True

    def show(self, *_args):
        self.calls.append(("show", None))
        return True

    def idle(self, lines):
        self.calls.append(("idle", lines))
        return self.keep_open

    def close(self):
        pass


ZHANG = person(1, (0, 0, 300, 900), (100, 100, 160, 170), name="张三")
BIG = person(2, (700, 0, 1100, 900), (800, 100, 950, 280))


class AppTests(unittest.TestCase):
    def make(self, frames, scenes, *, grace_ms=3000):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        library = FaceLibrary(Path(directory.name))
        management_queue: queue.Queue = queue.Queue()
        management = FaceManagementService(management_queue, face_library=library)
        backend = SimpleNamespace(embed_crop=lambda image: None, aligned_crop=lambda image, raw: image)
        registration = RegistrationManager(library, backend, RegistrationConfig(),
                                           index_backend_factory=lambda: backend, on_library_changed=dict,
                                           cancel_requested=management.is_cancel_requested)
        perception, description_out = Recorder(), Recorder()
        description = DescriptionService(DescriptionConfig(enabled=False), None,
                                         lambda message: description_out.publish("visualllm", message),
                                         camera_id="camera-a")
        parts = Components(FakeSource(frames), FakePipeline(scenes), GazeController(), perception, description_out,
                           description, management, management_queue, registration, library)
        config = VisionConfig(output=OutputConfig(stream_loss_grace_ms=grace_ms))
        app = VisionApp(load_deployment(), config, parts)
        self.addCleanup(app.close)
        return app, perception, description_out

    def test_each_frame_publishes_people_and_the_gaze_face(self) -> None:
        app, perception, description = self.make([frame(1, timestamp_ms=int(time.time() * 1000))], {1: [ZHANG, BIG]})
        self.assertTrue(app.step())
        people = perception.last("people")
        self.assertEqual([p["subject_id"] for p in people["people"]], ["person_1", "person_2"])
        self.assertEqual(people["gaze"]["subject_id"], "person_2")
        face = perception.last("face")
        self.assertEqual(face["tracks"][0]["bbox"], {"x1": 800, "y1": 100, "x2": 950, "y2": 280})
        self.assertEqual(description.last("visualllm")["source"], "perception")
        self.assertTrue(app.health()["ready"])
        self.assertEqual(app.state()["people"][0]["name"], "张三")

    def test_look_at_switches_the_face_output(self) -> None:
        app, perception, _ = self.make([frame(1), frame(2)], {1: [ZHANG, BIG], 2: [ZHANG, BIG]})
        app.step()
        status, _reply = app.parts.gaze.look_at({"name": "张三"}, known_names=["张三"])
        self.assertEqual(status, 200)
        app.step()
        self.assertEqual(perception.last("face")["tracks"][0]["name"], "张三")
        self.assertEqual(perception.last("people")["gaze"]["mode"], "locked")

    def test_stream_loss_revokes_once_after_grace(self) -> None:
        app, perception, _ = self.make([frame(1, timestamp_ms=1)], {1: [BIG]}, grace_ms=1)
        app.step()
        count = len(perception.messages)
        app.step()  # no frame, grace elapsed (frame time 1 ms since epoch)
        app.step()
        revoked = perception.messages[count:]
        self.assertEqual([key for key, _ in revoked], ["people", "face"])
        self.assertEqual(perception.last("face")["tracks"], [])
        self.assertFalse(app.health()["ready"])

    def test_preview_waits_for_video_then_renders_it(self) -> None:
        app, _perception, _ = self.make([], {1: [ZHANG]})
        preview = app.parts.preview = FakePreview()
        app.parts.source.metrics = lambda: {"kind": "livekit", "connected": True, "frames": 0,
                                            "detail": "robot-test/camera-a"}
        self.assertTrue(app.step())
        kind, lines = preview.calls[-1]
        self.assertEqual(kind, "idle")
        text = "\n".join(lines)
        self.assertIn("camera-a", text)
        self.assertIn("自动显示", text)
        app.parts.source.frames.append(frame(1, timestamp_ms=int(time.time() * 1000)))
        self.assertTrue(app.step())
        self.assertEqual(preview.calls[-1], ("show", None))
        self.assertTrue(app.step())  # a short gap keeps the last frame on screen
        self.assertEqual(preview.calls[-1], ("idle", None))
        preview.keep_open = False  # q / Esc on the waiting screen
        self.assertFalse(app.step())

    def test_preview_reports_a_lost_stream(self) -> None:
        app, _perception, _ = self.make([frame(1, timestamp_ms=1)], {1: [ZHANG]}, grace_ms=1)
        preview = app.parts.preview = FakePreview()
        app.parts.source.metrics = lambda: {"kind": "livekit", "connected": True, "frames": 1,
                                            "detail": "robot-test/camera-a"}
        app.step()
        app.step()
        kind, lines = preview.calls[-1]
        self.assertEqual(kind, "idle")
        self.assertIn("画面中断", lines[0])

    def test_expression_is_held_briefly_for_the_same_gaze_target(self) -> None:
        app, _perception, _ = self.make([frame(1)], {1: []})
        self.assertEqual(app._held_expression("person_1", "高兴", 1000), "高兴")
        self.assertEqual(app._held_expression("person_1", None, 2000), "高兴")   # between expression-model runs
        self.assertIsNone(app._held_expression("person_2", None, 2100))         # another person: never borrowed
        self.assertIsNone(app._held_expression("person_1", None, 2600))         # older than the hold window

    def test_outbox_lists_both_room_channels(self) -> None:
        app, _perception, _ = self.make([frame(1)], {1: []})
        outbox = app.outbox()
        self.assertIn("source", outbox)
        channels = outbox["channels"]
        self.assertEqual(set(channels), {"reb_visualdata", "reb_visualllm"})
        self.assertTrue(channels["reb_visualdata"]["url"].endswith("/roomv2/reb_visualdata"))

    def test_management_commands_reach_registration(self) -> None:
        app, _perception, _ = self.make([frame(1)], {1: []})
        status, _ = app.parts.management.enqueue({"face_id": "alice", "name": "Alice"})
        self.assertEqual(status, 202)
        with self.assertLogs("vision_service.app", "INFO") as logs:
            app.step()
        self.assertTrue(any("face register_face started name=Alice face_id=alice" in line for line in logs.output))
        self.assertTrue(app.parts.registration.active)
        self.assertEqual(app.parts.management.get_status("alice", action="register_face")["state"], "started")
        self.assertEqual(app.state()["registration"]["name"], "Alice")
        self.assertEqual(app.state()["registration"]["state"], "capturing")


if __name__ == "__main__":
    unittest.main()
