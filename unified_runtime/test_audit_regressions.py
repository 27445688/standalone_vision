"""Behavioral coverage for A01-A09 at the audited integration boundaries."""

from __future__ import annotations

import concurrent.futures
import copy
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from common.frame_packet import FramePacket
from common.room_command_subscriber import RoomCommandSubscriber
from common.room_event_publisher import RoomEventPublisher
from common.vision_protocol import make_perception_event
from face_runtime.face_library import FaceLibrary, RegistrationSession, write_image
from face_runtime.main import OpenCVSFaceBackend, OpenCVSFaceDetection
from unified_runtime.face_engine import FaceEngine, FaceEngineResult
from unified_runtime.face_expression import FaceExpressionRuntime, _ExpressionResult
from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.object_engine import ObjectEngineResult
from unified_runtime.person_face_fusion import PersonFaceFusion
from unified_runtime import main as entrypoint


class EntrypointRegressionTests(unittest.TestCase):
    def test_actual_entrypoint_routes_room_commands_and_carries_coordinate_deadline(self):
        now = int(time.time() * 1000)
        observed_at = now - 2_000
        frame = np.zeros((100, 100, 3), np.uint8)
        face_engine, object_engine = MagicMock(), MagicMock()
        face_engine.apply_command.return_value = []
        object_engine.apply_command.return_value = []
        face_engine.pointing_required = object_engine.pointing_required = False
        face_engine.registration = None
        face_engine.process.return_value = FaceEngineResult(
            make_perception_event("face", tracks=[], captured_at_ms=observed_at,
                                  expires_at_ms=observed_at + 500), [], None, [], [],
        )
        track = dict(track_id=9, label="cup", fresh=True, state="tracking", confidence=0.9,
                     bbox=dict(x1=10, y1=10, x2=30, y2=30), bbox_norm=[.1, .1, .3, .3])
        object_engine.process.return_value = ObjectEngineResult(
            make_perception_event("object", frame_id=1, tracks=[track], target=track,
                                  captured_at_ms=observed_at, expires_at_ms=observed_at + 500),
            [track], track, [], [],
        )
        capture = MagicMock(last_frame_sequence=1, last_frame_received_at_ms=observed_at)
        capture.read.return_value = (True, frame)
        capture.metrics_snapshot.return_value = {"source_fps": 15}
        publisher = RoomEventPublisher("ws://offline.invalid", "vision.perception", "unified",
                                       exact_payloads=True)
        publisher.start = lambda: None
        commands = [
            dict(type="vision.command", action="track_face", target="face"),
            dict(type="vision.command", action="clear_tracking", target="visual"),
            dict(type="vision.command", action="register_face", target="face", name="Audit"),
            dict(type="asr", text="看着杯子"),
        ]
        subscribers = []

        def subscriber_factory(*args, **kwargs):
            subscriber = RoomCommandSubscriber(*args, **kwargs)
            subscribers.append(subscriber)

            def inject():
                for index, message in enumerate(commands):
                    message = dict(message, request_id=f"audit_{index}")
                    parsed = subscriber._parse_command(json.dumps(message, ensure_ascii=False))
                    if parsed is not None:
                        subscriber._enqueue(parsed)

            subscriber.start = inject
            return subscriber

        expression = MagicMock()
        expression.observe.side_effect = lambda **kwargs: kwargs["selected_track"]
        gesture = SharedGesturePipeline({}, model_root=Path("."), disabled=True)
        with (
            patch.object(entrypoint, "FaceEngine", return_value=face_engine),
            patch.object(entrypoint, "ObjectEngine", return_value=object_engine),
            patch.object(entrypoint, "SharedGesturePipeline", return_value=gesture),
            patch.object(entrypoint, "FaceExpressionRuntime", return_value=expression),
            patch.object(entrypoint, "FaceRegistrationHttpApi"),
            patch.object(entrypoint, "RoomCommandSubscriber", side_effect=subscriber_factory),
            patch.object(entrypoint, "RoomEventPublisher", return_value=publisher),
            patch.object(entrypoint, "LiveKitVideoSource", return_value=capture),
            patch.object(entrypoint.signal, "signal"),
        ):
            entrypoint.main(["--headless", "--max-frames", "1"])
        self.assertEqual(subscribers[0].target_type, "visual")
        self.assertEqual(subscribers[0].source, "unified")
        actions = [call.args[0]["action"] for call in face_engine.apply_command.call_args_list]
        self.assertEqual([action for action in actions if action != "register_face"],
                         ["track_face", "clear_tracking"])
        self.assertEqual(actions.count("register_face"), 1)
        self.assertEqual(object_engine.apply_command.call_args.args[0]["query"], "杯子")
        self.assertEqual(object_engine.process.call_count, 1)
        self.assertEqual(publisher._coordinates["object"].expires_at_ms, observed_at + 500)
        self.assertTrue(publisher._coordinates["object"].payload["tracks"])
        # Exercise the real send-side projection of the stale result from main.
        while (pending := publisher._peek_coordinates(now)) is not None:
            kind, update, wire = pending
            self.assertEqual(wire["tracks"], [])
            self.assertEqual(set(wire), {"type", "kind", "tracks"})
            publisher._ack_coordinates(kind, update, wire)


class GeometryRegressionTests(unittest.TestCase):
    def test_sface_alignment_uses_transformed_bbox_and_landmarks(self):
        kps = np.array([[12, 13], [25, 13], [19, 18], [14, 25], [24, 25]], np.float32)
        detection = OpenCVSFaceDetection(np.array([10, 10, 30, 30], np.float32),
                                         .99, None, np.zeros(15, np.float32), kps)
        backend = OpenCVSFaceBackend({})
        rows = []

        def align(_frame, row):
            rows.append(np.asarray(row).reshape(-1))
            return np.full((112, 112, 3), 120, np.uint8)

        backend.recognizer = SimpleNamespace(alignCrop=align)
        frame = np.zeros((300, 400, 3), np.uint8)
        for sx, sy, ox, oy in [(1, 1, 50, 60), (2, 3, 0, 0)]:
            with self.subTest(scale=(sx, sy), offset=(ox, oy)):
                translated = FaceEngine._translate_detection(
                    detection, scale_x=sx, scale_y=sy, offset_x=ox, offset_y=oy,
                )
                crop = backend.aligned_crop(frame, translated)
                self.assertEqual(crop.shape, (112, 112, 3))
                np.testing.assert_allclose(rows[-1][:4], [10*sx+ox, 10*sy+oy, 20*sx, 20*sy])
                np.testing.assert_allclose(rows[-1][4:14].reshape(5, 2), kps * [sx, sy] + [ox, oy])

    def test_sface_missing_landmarks_falls_back_to_global_crop(self):
        detection = OpenCVSFaceDetection(np.array([10, 10, 30, 30], np.float32),
                                         .99, None, np.zeros(15, np.float32))
        translated = FaceEngine._translate_detection(
            detection, scale_x=1, scale_y=1, offset_x=50, offset_y=50,
        )
        backend = OpenCVSFaceBackend({})
        backend.recognizer = MagicMock()
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[60:80, 60:80] = 210
        crop = backend.aligned_crop(frame, translated)
        self.assertTrue(np.all(crop == 210))
        backend.recognizer.alignCrop.assert_not_called()

    def test_pixel_rebase_is_pure_and_scales_aliases_once(self):
        point = {"x": 10, "y": 20}
        ray = {"tip_px": point, "hit_px": point, "origin": {"x": .1, "y": .2}}
        bbox = {"x1": 10, "y1": 20, "x2": 30, "y2": 40}
        payload = {"gesture": {"ray": ray}, "pointing": {"ray": ray, "rays": [{"ray": ray}]},
                   "tracks": [{"bbox": bbox}], "target": {"bbox": bbox}}
        before = copy.deepcopy(payload)
        scaled = entrypoint._scale_pixel_payload(payload, 2, 3)
        self.assertEqual(payload, before)
        self.assertEqual(scaled["gesture"]["ray"]["tip_px"], {"x": 20, "y": 60})
        self.assertEqual(scaled["target"]["bbox"], {"x1": 20, "y1": 60, "x2": 60, "y2": 120})
        self.assertEqual(scaled["gesture"]["ray"]["origin"], {"x": .1, "y": .2})
        self.assertIs(scaled["pointing"]["ray"], scaled["gesture"]["ray"])

    def test_live_person_retains_identity_for_every_input_order(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        existing = dict(track_id=12, label="person", bbox_norm=[.2, .05, .6, .95], fresh=True)
        new = dict(existing, track_id=99, bbox_norm=[.21, .05, .61, .95])
        face = dict(track_id=7, name="AuditAlice", bbox_norm=[.33, .12, .45, .30])
        for people in ([new, existing], [existing, new]):
            with self.subTest(order=[p["track_id"] for p in people]):
                fusion = PersonFaceFusion()
                original = fusion.update(FramePacket("audit", 1, 1000, frame), [face], [existing])
                result = fusion.update(FramePacket("audit", 2, 1100, frame), [], people)
                by_id = {p["person_track_id"]: p for p in result.entities}
                self.assertEqual(by_id[12]["name"], "AuditAlice")
                self.assertEqual(by_id[12]["entity_id"], original.entities[0]["entity_id"])
                self.assertIsNone(by_id[99]["name"])
                self.assertNotEqual(by_id[12]["entity_id"], by_id[99]["entity_id"])


class RegistrationRegressionTests(unittest.TestCase):
    def test_gapped_samples_and_concurrent_writes_are_never_overwritten_or_cancelled(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory), embedding_model="sface")
            _, person = library.ensure_person("Audit")
            folder = library.person_dir(person)
            image = np.full((16, 16, 3), 25, np.uint8)
            for n in (1, 3):
                self.assertTrue(write_image(folder / f"{n:04d}.jpg", image))
            original = {p: p.read_bytes() for p in folder.glob("*.jpg")}
            sessions = [RegistrationSession(library, "Audit", min_face_width=1,
                                            min_blur=0, sample_gap_s=0) for _ in range(2)]
            for session in sessions:
                self.assertTrue(session.try_capture(image + 100, 16, 100, 1)[0])
            self.assertEqual(len(list(folder.glob("*.jpg"))), 2)
            self.assertTrue(all(len(session.created_files) == 1 for session in sessions))
            self.assertTrue(all(path.parent != folder for session in sessions for path in session.created_files))
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)
            other_files = set(sessions[1].created_files)
            sessions[0].cancel()
            self.assertTrue(all(p.exists() for p in other_files))
            self.assertEqual(len(list(folder.glob("*.jpg"))), 2)
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)

    def test_cancellation_finishes_original_http_registration(self):
        api = FaceRegistrationHttpApi({}, queue.Queue())
        api.record_events([dict(action="register_face", state="progress", request_id="original", saved=3)])
        engine = object.__new__(FaceEngine)
        engine.registration = SimpleNamespace(name="Audit", cancel=lambda: {"removed_samples": 3})
        engine.registration_request_id = "original"
        events = engine.apply_command(dict(action="cancel_register_face", request_id="cancel"))
        api.record_events(events)
        self.assertEqual(api.get_status("original", action="register_face")["state"], "cancelled")
        self.assertEqual(api.get_status("original", action="register_face")["cancelled_by"], "cancel")
        self.assertIsNone(engine.registration)
        self.assertTrue(any(e["request_id"] == "cancel" and e["state"] == "completed" for e in events))
        self.assertEqual(api.enqueue(dict(name="Next", request_id="next"))[0], 202)

    def test_concurrent_different_requests_have_one_winner(self):
        pending = queue.Queue()
        api = FaceRegistrationHttpApi({}, pending)
        barrier = threading.Barrier(8)

        def enqueue(index):
            barrier.wait(timeout=3)
            return api.enqueue(dict(name=f"Audit{index}", request_id=f"r{index}"))[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            codes = list(pool.map(enqueue, range(8)))
        self.assertEqual(codes.count(202), 1)
        self.assertEqual(codes.count(409), 7)
        self.assertEqual(pending.qsize(), 1)

    def test_concurrent_retries_enqueue_once(self):
        pending = queue.Queue()
        api = FaceRegistrationHttpApi({}, pending)
        barrier = threading.Barrier(4)

        def enqueue(_):
            barrier.wait(timeout=3)
            return api.enqueue(dict(name="Audit", request_id="same"))[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            codes = list(pool.map(enqueue, range(4)))
        self.assertEqual(sorted(codes), [200, 200, 200, 202])
        self.assertEqual(pending.qsize(), 1)

    def test_fast_consumer_and_late_events_cannot_regress_http_status(self):
        class ImmediateConsumer(queue.Queue):
            def put_nowait(self, command):
                super().put_nowait(command)
                api.record_events([dict(action="register_face", request_id=command["request_id"],
                                        state="completed", saved=18)])

        api = FaceRegistrationHttpApi({}, ImmediateConsumer())
        self.assertEqual(api.enqueue(dict(name="Audit", request_id="fast"))[0], 202)
        self.assertEqual(api.get_status("fast")["state"], "completed")
        api.record_events([dict(action="register_face", request_id="fast", state="started", saved=0)])
        self.assertEqual(api.get_status("fast")["state"], "completed")
        self.assertEqual(api.get_status("fast")["saved"], 18)

    def test_queue_full_rolls_back_reservation_and_allows_retry(self):
        pending = queue.Queue(maxsize=1)
        pending.put_nowait({})
        api = FaceRegistrationHttpApi({}, pending)
        payload = dict(name="Audit", request_id="retry")
        self.assertEqual(api.enqueue(payload)[0], 503)
        self.assertIsNone(api.get_status("retry"))
        pending.get_nowait()
        self.assertEqual(api.enqueue(payload)[0], 202)


class ExpressionFreshnessTests(unittest.TestCase):
    def runtime(self):
        return FaceExpressionRuntime({"enabled": False, "ema_alpha": 1.0}, project_root=Path("."))

    def submit(self, runtime, frame_id, captured_at, now, confidence=1.0):
        values = np.full(7, (1-confidence)/6, np.float32)
        values[3] = confidence
        runtime._result_queue.put_nowait(_ExpressionResult(7, frame_id, captured_at, values, 5.0))
        runtime._drain_results(now)

    def test_stale_and_future_results_do_not_update_expression(self):
        for captured in (1000, 10001):
            runtime = self.runtime()
            self.submit(runtime, 1, captured, 10000)
            self.assertIsNone(runtime.snapshot(7, at_ms=10000).expression)

    def test_valid_result_keeps_observation_time_and_expires_from_it(self):
        runtime = self.runtime()
        self.submit(runtime, 1, 1000, 1100)
        self.assertEqual(runtime.snapshot(7, at_ms=1100).expression, "高兴")
        self.assertEqual(runtime.snapshot(7, at_ms=1100).updated_at_ms, 1000)
        self.assertIsNone(runtime.snapshot(7, at_ms=2500).expression)

    def test_duplicate_or_out_of_order_frames_cannot_confirm_or_refresh(self):
        runtime = self.runtime()
        self.submit(runtime, 2, 1000, 1050, .55)
        self.submit(runtime, 2, 1100, 1150, .55)
        self.submit(runtime, 1, 1200, 1250, .55)
        self.assertIsNone(runtime.snapshot(7, at_ms=1250).expression)
        self.submit(runtime, 3, 1300, 1350, .55)
        self.assertEqual(runtime.snapshot(7, at_ms=1350).expression, "高兴")
        self.submit(runtime, 4, 1250, 1400)
        self.assertEqual(runtime.snapshot(7, at_ms=1400).updated_at_ms, 1300)

    def test_confirmation_does_not_bridge_a_stale_evidence_gap(self):
        runtime = self.runtime()
        self.submit(runtime, 1, 1000, 1050, .55)
        self.submit(runtime, 2, 3000, 3050, .55)
        self.assertIsNone(runtime.snapshot(7, at_ms=3050).expression)

    def test_observe_uses_current_wall_clock_not_old_source_timestamp(self):
        runtime = self.runtime()
        self.submit(runtime, 1, 1000, 1000)
        with patch("unified_runtime.face_expression.time.time", return_value=10):
            result = runtime.observe(frame=np.zeros((20, 20, 3), np.uint8), raw_tracks=[],
                                     selected_track={"track_id": 7}, frame_id=2, captured_at_ms=1001)
        self.assertIsNone(result["expression"])
        self.assertTrue(runtime._task_queue.empty())


if __name__ == "__main__":
    unittest.main()
