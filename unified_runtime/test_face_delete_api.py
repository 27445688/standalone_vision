"""Deletion HTTP round trips and owner-thread execution, using temporary data."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from common.vision_protocol import make_perception_event
from face_runtime.face_library import FaceLibrary, write_image
from unified_runtime.face_engine import FaceEngine, FaceEngineResult
from unified_runtime.face_registration_api import DELETE_PATH, FaceRegistrationHttpApi
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.object_engine import ObjectEngineResult
from unified_runtime import main as entrypoint


def request_json(url, payload=None):
    request = Request(url, data=None if payload is None else json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
    try:
        response = urlopen(request, timeout=2)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, json.loads(response.read().decode("utf-8"))


def temporary_engine(root):
    library = FaceLibrary(root, embedding_model="sface")
    for name, color in (("Alice", 40), ("Bob", 180)):
        _, person = library.ensure_person(name)
        assert write_image(library.person_dir(person) / "0001.jpg", np.full((16, 16, 3), color, np.uint8))
    embed = lambda _crop: np.array([1.0, 0.0], np.float32)
    library.train(embed)
    engine = object.__new__(FaceEngine)
    engine.library = library
    engine.backend = SimpleNamespace(embed_crop=embed)
    engine.registration = None
    engine.tracker = SimpleNamespace(tracks={})
    engine._library_revision = library.index_revision
    return engine


class FaceDeleteHttpTests(unittest.TestCase):
    def api(self, *, live=False, capacity=8, max_entries=100):
        pending = queue.Queue(maxsize=capacity)
        api = FaceRegistrationHttpApi({"enabled": live, "port": 0, "max_status_entries": max_entries}, pending)
        self.addCleanup(api.close)
        if live:
            api.start()
        return api, pending

    def test_http_delete_mutates_only_when_consumed_and_returns_final_result(self):
        api, pending = self.api(live=True)
        with tempfile.TemporaryDirectory() as directory:
            engine = temporary_engine(Path(directory))
            payload = {"name": "Alice", "request_id": "delete_alice"}
            code, submitted = request_json(api.delete_url, payload)
            self.assertEqual(code, 202)
            self.assertEqual(submitted["state"], "queued")
            self.assertEqual(submitted["status_url"], DELETE_PATH + "/delete_alice")
            self.assertIn("Alice", engine.library.person_names())
            command = pending.get_nowait()
            self.assertEqual(command["action"], "delete_face")
            self.assertEqual(command["source"], "http")
            self.assertNotIn("samples", command)
            api.record_events(engine.apply_command(command))
            code, result = request_json(api.delete_url + "/delete_alice")
            self.assertEqual(code, 200)
            self.assertEqual(result["state"], "completed")
            self.assertTrue(result["deleted"])
            self.assertEqual(result["removed_samples"], 1)
            self.assertEqual(result["remaining_samples"], 1)
            self.assertEqual(engine.library.person_names(), ["Bob"])
            self.assertNotIn("saved", result)
            retry_code, retried = request_json(api.delete_url, payload)
            self.assertEqual(retry_code, 200)
            self.assertTrue(retried["idempotent"])
            self.assertEqual(retried["state"], "completed")
            self.assertTrue(pending.empty())
            self.assertEqual(request_json(api.url + "/delete_alice")[0], 404)
            self.assertEqual(request_json(api.url)[1]["registrations"], [])
            self.assertEqual(len(request_json(api.delete_url)[1]["deletions"]), 1)
            self.assertIsNone(api.display_status())

    def test_not_found_is_a_queryable_terminal_result(self):
        api, pending = self.api(live=True)
        with tempfile.TemporaryDirectory() as directory:
            engine = temporary_engine(Path(directory))
            self.assertEqual(request_json(api.delete_url, {"name": "Missing", "request_id": "missing"})[0], 202)
            api.record_events(engine.apply_command(pending.get_nowait()))
            code, result = request_json(api.delete_url + "/missing")
            self.assertEqual(code, 200)
            self.assertEqual(result["state"], "not_found")
            self.assertFalse(result["deleted"])
            self.assertEqual(request_json(api.delete_url + "/unknown_request")[0], 404)
            self.assertEqual(api.enqueue_delete({"name": "Alice", "request_id": "next"})[0], 202)

    def test_invalid_names_and_request_id_conflicts_do_not_enqueue(self):
        api, pending = self.api()
        for payload in ([], {}, {"name": 123}, {"name": "../Alice"}, {"name": ""}):
            self.assertEqual(api.enqueue_delete(payload)[0], 400)
        self.assertTrue(pending.empty())
        self.assertEqual(api.enqueue_delete({"name": "Alice", "request_id": "same"})[0], 202)
        code, body = api.enqueue_delete({"name": "Bob", "request_id": "same"})
        self.assertEqual((code, body["error"]), (400, "face_id_conflict"))
        self.assertEqual(api.enqueue({"name": "Alice", "request_id": "same"})[0], 409)
        self.assertEqual(pending.qsize(), 1)

    def test_register_and_delete_share_the_same_face_identity(self):
        api, _ = self.api()
        api.enqueue({"name": "Alice", "request_id": "alice"})
        code, body = api.enqueue_delete({"request_id": "alice"})
        self.assertEqual((code, body["error"]), (409, "registration_in_progress"))
        api.record_events([{"action": "register_face", "request_id": "alice", "state": "completed"}])
        self.assertEqual(api.enqueue_delete({"request_id": "alice"})[0], 202)
        code, body = api.enqueue({"name": "Alice", "request_id": "alice"})
        self.assertEqual((code, body["error"]), (409, "deletion_in_progress"))

    def test_concurrent_register_and_delete_only_admit_one(self):
        api, pending = self.api()
        barrier = threading.Barrier(2)

        def submit(index):
            barrier.wait(timeout=3)
            method = api.enqueue if index else api.enqueue_delete
            return method({"name": "Alice", "request_id": "alice"})[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(submit, (0, 1)))
        self.assertEqual(sorted(codes), [202, 409])
        self.assertEqual(pending.qsize(), 1)

    def test_full_queue_rolls_back_delete_reservation(self):
        api, pending = self.api(capacity=1)
        pending.put_nowait({})
        payload = {"name": "Alice", "request_id": "retry"}
        self.assertEqual(api.enqueue_delete(payload)[0], 503)
        self.assertIsNone(api.get_status("retry"))
        pending.get_nowait()
        self.assertEqual(api.enqueue_delete(payload)[0], 202)

    def test_delete_errors_become_failed_results_without_claiming_rollback(self):
        api, pending = self.api()
        engine = object.__new__(FaceEngine)
        engine.registration = None
        engine.backend = SimpleNamespace(embed_crop=lambda _image: None)
        engine.library = MagicMock()
        engine.library.resolve_face_id.return_value = None
        engine.library.delete_face_id.side_effect = OSError("disk error")
        api.enqueue_delete({"name": "Alice", "request_id": "failed"})
        api.record_events(engine.apply_command(pending.get_nowait()))
        status = api.get_status("failed")
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["error"], "disk error")
        self.assertNotIn("deleted", status)
        self.assertEqual(api.enqueue_delete({"name": "Bob", "request_id": "next"})[0], 202)

    def test_engine_blocks_delete_if_room_registration_started_after_http_admission(self):
        engine = object.__new__(FaceEngine)
        engine.registration = SimpleNamespace(name="Alice")
        engine.library = MagicMock()
        event = engine.apply_command({"action": "delete_face", "name": "Alice", "request_id": "late"})[0]
        self.assertEqual(event["error"], "registration_in_progress")
        self.assertFalse(event["deleted"])
        engine.library.delete_person.assert_not_called()

    def test_expired_queued_delete_fails_and_cannot_execute_later(self):
        api, pending = self.api()
        with patch("unified_runtime.face_registration_api.time.time", return_value=1):
            api.enqueue_delete({"name": "Alice", "request_id": "expired"})
        command = pending.get_nowait()
        with patch("unified_runtime.face_registration_api.time.time", return_value=122):
            self.assertEqual(api.get_status("expired")["error"], "command_expired")
            engine = object.__new__(FaceEngine)
            engine.library = MagicMock()
            event = engine.apply_command(command)[0]
            self.assertEqual(event["error"], "command_expired")
            engine.library.delete_person.assert_not_called()

    def test_completed_history_does_not_evict_an_active_reservation(self):
        api, _ = self.api(max_entries=10)
        api.enqueue_delete({"name": "Alice", "request_id": "active"})
        for index in range(20):
            api.record_events([{"action": "delete_face", "request_id": f"old{index}", "state": "not_found"}])
        self.assertIsNotNone(api.get_status("active"))
        self.assertEqual(len(api.list_statuses()), 10)
        self.assertEqual(api.enqueue_delete({"name": "Bob", "request_id": "other"})[0], 202)

    def test_actual_main_records_started_before_deleting_on_owner_thread(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = temporary_engine(Path(directory))
            engine.pointing_mode = engine.current_identification_reference = False
            now = int(time.time() * 1000)
            face_perception = make_perception_event("face", tracks=[], captured_at_ms=now, expires_at_ms=now+500)
            engine.process = MagicMock(return_value=FaceEngineResult(face_perception, [], None, [], []))
            object_engine = MagicMock(pointing_required=False)
            object_engine.process.return_value = ObjectEngineResult(
                make_perception_event("object", tracks=[], captured_at_ms=now, expires_at_ms=now+500), [], None, [], [],
            )
            frame = np.zeros((100, 100, 3), np.uint8)
            capture = MagicMock(last_frame_sequence=1, last_frame_received_at_ms=now)
            capture.read.return_value = (True, frame)
            capture.metrics_snapshot.return_value = {"source_fps": 15}
            expression = MagicMock()
            expression.observe.return_value = None
            apis = []
            owner_thread = threading.get_ident()
            delete_person = engine.library.delete_person

            def check_delete(*args, **kwargs):
                self.assertEqual(threading.get_ident(), owner_thread)
                self.assertEqual(apis[0].get_status("main_delete")["state"], "started")
                return delete_person(*args, **kwargs)

            engine.library.delete_person = check_delete

            def api_factory(config, pending, **kwargs):
                api = FaceRegistrationHttpApi({"enabled": False}, pending)
                api.start = lambda: api.enqueue_delete({"name": "Alice", "request_id": "main_delete"})
                apis.append(api)
                return api

            with (patch.object(entrypoint, "FaceEngine", return_value=engine),
                  patch.object(entrypoint, "ObjectEngine", return_value=object_engine),
                  patch.object(entrypoint, "SharedGesturePipeline", return_value=SharedGesturePipeline({}, model_root=Path("."), disabled=True)),
                  patch.object(entrypoint, "FaceExpressionRuntime", return_value=expression),
                  patch.object(entrypoint, "FaceRegistrationHttpApi", side_effect=api_factory),
                  patch.object(entrypoint, "RoomCommandSubscriber"),
                  patch.object(entrypoint, "RoomEventPublisher"),
                  patch.object(entrypoint, "LiveKitVideoSource", return_value=capture),
                  patch.object(entrypoint.signal, "signal")):
                entrypoint.main(["--headless", "--max-frames", "1"])
            self.assertEqual(apis[0].get_status("main_delete")["state"], "completed")
            self.assertEqual(engine.library.person_names(), ["Bob"])


if __name__ == "__main__":
    unittest.main()
