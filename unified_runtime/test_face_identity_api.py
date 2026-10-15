"""One stable face ID across registration, deletion, retries and restarts."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from common.frame_packet import FramePacket
from face_runtime.face_library import FaceLibrary, write_image
from unified_runtime.face_engine import FaceEngine
from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from unified_runtime.test_face_delete_api import request_json
from unified_runtime.test_object_preview import gesture


class _Backend:
    embedding_model = "sface"
    recognition_overrides = {}

    def load(self):
        return self

    def detect(self, _frame):
        return [SimpleNamespace(bbox=np.array([10, 10, 90, 90], np.float32), kps=None,
                                normed_embedding=np.array([1., 0.], np.float32), det_score=.99)]

    def aligned_crop(self, *_args):
        return np.random.default_rng(4).integers(0, 255, (112, 112, 3), dtype=np.uint8)

    def embed_crop(self, _crop):
        return np.array([1., 0.], np.float32)


def engine_at(root):
    config = {"library": {"root": str(root)},
              "registration": {"samples": 2, "sample_gap_s": 0, "min_face_width": 1, "min_blur": 0}}
    with patch("unified_runtime.face_engine.build_face_backend", return_value=_Backend()):
        return FaceEngine(config, runtime_root=root, avoidance_config={}, index_backend_factory=_Backend)


class StableFaceIdentityTests(unittest.TestCase):
    def process_registration(self, engine, api, *, first_frame=1):
        for frame_id in (first_frame, first_frame+1):
            packet = FramePacket("audit", frame_id, int(time.time()*1000), np.zeros((100, 100, 3), np.uint8))
            result = engine.process(packet, gesture())
            api.record_events(result.management)
        worker = engine._index_worker
        self.assertIsNotNone(worker)
        worker.thread.join(3)
        self.assertFalse(worker.thread.is_alive())
        api.record_events(engine.poll_background())

    def test_http_full_lifecycle_reuses_the_same_id_for_both_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = engine_at(root / "gallery")
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({"port": 0}, pending, face_library=engine.library,
                                           state_path=root / "operations.sqlite3")
            api.start()
            try:
                face_id = "zhangzengzeng_001"
                registration = {"request_id": face_id, "name": "张增增", "samples": 2}
                old_delete = None
                for cycle in range(2):
                    code, body = request_json(api.url, registration)
                    self.assertEqual(code, 202)
                    self.assertEqual((body["face_id"], body["request_id"]), (face_id, face_id))
                    self.assertFalse(any(key.startswith("_") for key in body))
                    command = pending.get_nowait()
                    api.record_events(engine.apply_command(command))
                    self.assertEqual(request_json(api.url, registration)[0], 200)
                    self.assertTrue(pending.empty())
                    code, blocked = request_json(api.delete_url, {"request_id": face_id})
                    self.assertEqual((code, blocked["error"]), (409, "registration_in_progress"))
                    self.process_registration(engine, api, first_frame=cycle*10+1)
                    reg_status = request_json(api.url + "/" + face_id)[1]
                    self.assertEqual(reg_status["state"], "completed")
                    self.assertEqual(reg_status["saved"], 2)
                    self.assertTrue(reg_status["registered"])
                    if old_delete is not None:
                        api.record_events([{**old_delete, "state": "completed", "deleted": True}])
                        self.assertTrue(api.get_status(face_id, action="register_face")["registered"])
                    self.assertEqual(engine.library.load_db()["people"][0]["face_id"], face_id)
                    self.assertEqual(request_json(api.url, registration)[0], 200)
                    self.assertTrue(pending.empty())
                    code, body = request_json(api.delete_url, {"request_id": face_id})
                    self.assertEqual(code, 202)
                    self.assertEqual(body["status_url"], "/api/face/delete/" + face_id)
                    old_delete = pending.get_nowait()
                    api.record_events(engine.apply_command(old_delete))
                    deletion = request_json(api.delete_url + "/" + face_id)[1]
                    self.assertEqual(deletion["state"], "completed")
                    self.assertTrue(deletion["deleted"])
                    self.assertFalse(deletion["registered"])
                    self.assertEqual(request_json(api.url + "/" + face_id)[1]["state"], "completed")
                    code, repeated = request_json(api.delete_url, {"face_id": face_id})
                    self.assertEqual(code, 200)
                    self.assertTrue(repeated["idempotent"])
                    self.assertTrue(pending.empty())
                    self.assertEqual(engine.library.load_db()["people"], [])
            finally:
                api.close()

    def test_delete_b_during_registration_a_does_not_cancel_or_resurrect_b(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = engine_at(root)
            _, bob = engine.library.ensure_person("Bob", face_id="bob")
            write_image(engine.library.person_dir(bob) / "0001.jpg", np.full((16, 16, 3), 80, np.uint8))
            engine.library.train(engine.backend.embed_crop)
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({"enabled": False}, pending, face_library=engine.library)
            try:
                self.assertEqual(api.enqueue({"face_id": "alice", "name": "Alice", "samples": 2})[0], 202)
                api.record_events(engine.apply_command(pending.get_nowait()))
                self.assertEqual(api.enqueue_delete({"face_id": "alice"})[0], 409)
                self.assertEqual(api.enqueue_delete({"face_id": "bob"})[0], 202)
                api.record_events(engine.apply_command(pending.get_nowait()))
                self.assertEqual(api.get_status("bob", action="delete_face")["state"], "completed")
                self.assertEqual(engine.registration.name, "Alice")
                self.process_registration(engine, api)
                self.assertEqual(api.get_status("alice", action="register_face")["state"], "completed")
                self.assertEqual([p["name"] for p in engine.library.load_db()["people"]], ["Alice"])
            finally:
                api.close()

    def test_identity_binding_and_results_survive_api_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = engine_at(root / "gallery")
            path = root / "operations.sqlite3"
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({"enabled": False}, pending, face_library=engine.library, state_path=path)
            try:
                api.enqueue({"face_id": "alice", "name": "Alice", "samples": 2})
                api.record_events(engine.apply_command(pending.get_nowait()))
                self.process_registration(engine, api)
                api.close()
                api = FaceRegistrationHttpApi({"enabled": False}, pending, face_library=engine.library, state_path=path)
                self.assertEqual(api.get_status("alice", action="register_face")["state"], "completed")
                self.assertEqual(api.enqueue({"face_id": "alice"})[0], 200)
                self.assertEqual(api.enqueue_delete({"face_id": "alice"})[0], 202)
                api.record_events(engine.apply_command(pending.get_nowait()))
                api.close()
                api = FaceRegistrationHttpApi({"enabled": False}, pending, face_library=engine.library, state_path=path)
                self.assertEqual(api.get_status("alice", action="delete_face")["state"], "completed")
                self.assertEqual(api.enqueue_delete({"face_id": "alice"})[0], 200)
                self.assertEqual(api.enqueue({"face_id": "alice", "samples": 2})[0], 202)
                self.assertEqual(pending.get_nowait()["name"], "Alice")
            finally:
                api.close()

    def test_interrupted_operation_can_retry_but_old_completion_cannot_finish_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "operations.sqlite3"
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({"enabled": False}, pending, state_path=path)
            api.enqueue({"face_id": "alice", "name": "Alice"})
            old_command = pending.get_nowait()
            api.close()
            api = FaceRegistrationHttpApi({"enabled": False}, pending, state_path=path)
            try:
                self.assertEqual(api.get_status("alice")["error"], "runtime_restarted")
                self.assertEqual(api.enqueue({"face_id": "alice"})[0], 202)
                new_command = pending.get_nowait()
                self.assertNotEqual(old_command["_face_operation_id"], new_command["_face_operation_id"])
                api.record_events([{**old_command, "state": "completed", "saved": 18}])
                self.assertEqual(api.get_status("alice")["state"], "queued")
                api.record_events([{**new_command, "state": "completed", "saved": 18}])
                self.assertEqual(api.get_status("alice")["state"], "completed")
            finally:
                api.close()

    def test_failed_delete_retries_with_the_same_face_id(self):
        pending = queue.Queue()
        api = FaceRegistrationHttpApi({"enabled": False}, pending)
        try:
            api.enqueue_delete({"face_id": "alice", "name": "Alice"})
            first = pending.get_nowait()
            api.record_events([{**first, "state": "failed", "error": "disk error"}])
            self.assertEqual(api.enqueue_delete({"face_id": "alice"})[0], 202)
            second = pending.get_nowait()
            api.record_events([{**first, "state": "completed", "deleted": True}])
            self.assertEqual(api.get_status("alice", action="delete_face")["state"], "queued")
            api.record_events([{**second, "state": "not_found", "deleted": False}])
            self.assertEqual(api.get_status("alice", action="delete_face")["state"], "not_found")
        finally:
            api.close()

    def test_id_only_unknown_delete_returns_not_found_without_touching_another_person(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = engine_at(Path(directory))
            engine.library.ensure_person("Alice", face_id="alice")
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({"enabled": False}, pending, face_library=engine.library)
            try:
                self.assertEqual(api.enqueue_delete({"face_id": "missing"})[0], 202)
                api.record_events(engine.apply_command(pending.get_nowait()))
                self.assertEqual(api.get_status("missing")["state"], "not_found")
                self.assertIsNotNone(engine.library.resolve_face_id("alice"))
            finally:
                api.close()

    def test_existing_legacy_gallery_can_bind_the_clients_face_id_without_resampling(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = engine_at(Path(directory))
            _, person = engine.library.ensure_person("Alice")
            folder = engine.library.person_dir(person)
            write_image(folder / "0001.jpg", np.full((16, 16, 3), 80, np.uint8))
            engine.library.train(engine.backend.embed_crop)
            command = {"action": "register_face", "face_id": "client_alice", "request_id": "client_alice",
                       "source": "http", "name": "Alice", "samples": 18}
            event = engine.apply_command(command)[0]
            self.assertEqual(event["state"], "completed")
            self.assertTrue(event["already_registered"])
            self.assertIsNone(engine.registration)
            self.assertEqual(len(list(folder.glob("*.jpg"))), 1)
            self.assertEqual(engine.library.load_db()["people"][0]["face_id"], "client_alice")

    def test_bound_face_id_cannot_be_reassigned_to_another_person(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory), embedding_model="sface")
            library.ensure_person("Alice", face_id="a")
            with self.assertRaises(ValueError):
                library.ensure_person("Bob", face_id="a")
            with self.assertRaises(ValueError):
                library.delete_face_id("a", lambda _: None, name_hint="Bob")
            self.assertEqual(library.load_db()["people"][0]["name"], "Alice")

    def test_missing_id_reuses_the_existing_identity_for_the_same_name(self):
        pending = queue.Queue()
        api = FaceRegistrationHttpApi({"enabled": False}, pending)
        try:
            _, first = api.enqueue({"name": "Alice"})
            _, retry = api.enqueue({"name": "Alice"})
            self.assertEqual(first["face_id"], retry["face_id"])
            self.assertEqual(pending.qsize(), 1)
            self.assertEqual(api.enqueue_delete({"name": "Alice"})[0], 409)
        finally:
            api.close()

    def test_face_id_and_legacy_alias_must_agree(self):
        api = FaceRegistrationHttpApi({"enabled": False}, queue.Queue())
        try:
            self.assertEqual(api.enqueue({"face_id": "a", "request_id": "b", "name": "Alice"})[0], 400)
            code, response = api.enqueue({"face_id": 0, "request_id": "0", "name": "Alice"})
            self.assertEqual(code, 202)
            self.assertEqual(response["face_id"], "0")
        finally:
            api.close()

    def test_legacy_room_result_updates_existing_face_instead_of_creating_an_alias_person(self):
        pending = queue.Queue()
        api = FaceRegistrationHttpApi({"enabled": False}, pending)
        try:
            api.enqueue({"face_id": "alice", "name": "Alice"})
            command = pending.get_nowait()
            api.record_events([{**command, "state": "completed"}])
            for state in ("started", "completed"):
                api.record_events([{"action": "delete_face", "request_id": "legacy_delete_request",
                                    "name": "Alice", "state": state, "deleted": state == "completed"}])
            status = api.get_status("alice", action="delete_face")
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["face_id"], "alice")
            self.assertFalse(status["registered"])
            self.assertEqual(set(api._records), {"alice"})
            self.assertEqual(api.enqueue({"face_id": "alice", "name": "Alice"})[0], 202)
        finally:
            api.close()


if __name__ == "__main__":
    unittest.main()
