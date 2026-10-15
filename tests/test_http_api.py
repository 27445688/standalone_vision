from __future__ import annotations

import json
import queue
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tests.helpers import people_frame, person
from vision_service.api.http_server import VisionApi, load_or_create_token
from vision_service.gallery.management import FaceManagementService
from vision_service.gaze.controller import GazeController

TOKEN = "t" * 32
AUTH = f"Bearer {TOKEN}"


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue: queue.Queue = queue.Queue()
        self.management = FaceManagementService(self.queue)
        self.addCleanup(self.management.close)
        self.gaze = GazeController()
        self.health = {"ok": True, "ready": True}
        self.api = VisionApi(gaze=self.gaze, management=self.management, known_names=lambda: ["张三"],
                             gallery_people=lambda: [{"face_id": "7", "name": "张三"}],
                             state=lambda: {"people": []}, health=lambda: dict(self.health), token=TOKEN)

    def test_health_is_public_and_reflects_readiness(self) -> None:
        self.assertEqual(self.api.handle("GET", "/health")[0], 200)
        self.health = {"ok": False, "ready": False}
        self.assertEqual(self.api.handle("GET", "/health")[0], 503)

    def test_everything_else_requires_the_token(self) -> None:
        for method, path in (("GET", "/api/vision/state"), ("POST", "/api/vision/look_at"), ("GET", "/api/face/people")):
            with self.subTest(path=path):
                self.assertEqual(self.api.handle(method, path, {}, "Bearer wrong")[0], 401)
        self.assertEqual(self.api.handle("GET", "/api/vision/state", None, AUTH)[0], 200)

    def test_look_at_and_release(self) -> None:
        self.gaze.update(people_frame([person(1, (0, 0, 300, 900), (100, 100, 160, 170), name="张三")]))
        status, reply = self.api.handle("POST", "/api/vision/look_at",
                                        {"request_id": "g1", "target": {"name": "张三"}}, AUTH)
        self.assertEqual((status, reply["state"], reply["subject_id"]), (200, "tracking", "person_1"))
        self.assertEqual(self.api.handle("POST", "/api/vision/look_at", {"target": {"name": "李四"}}, AUTH)[0], 404)
        self.assertEqual(self.api.handle("POST", "/api/vision/look_at", {"request_id": 5, "target": {}}, AUTH)[0], 400)
        status, reply = self.api.handle("POST", "/api/vision/release_gaze", {"request_id": "g2"}, AUTH)
        self.assertEqual((status, reply["released"]), (200, True))

    def test_face_registration_round_trip(self) -> None:
        status, reply = self.api.handle("POST", "/api/face/register", {"face_id": "alice", "name": "Alice"}, AUTH)
        self.assertEqual((status, reply["state"]), (202, "queued"))
        command = self.queue.get_nowait()
        self.assertEqual((command["action"], command["name"]), ("register_face", "Alice"))
        self.management.record_events([{**command, "state": "started"}])
        status, reply = self.api.handle("GET", "/api/face/register/alice", None, AUTH)
        self.assertEqual((status, reply["state"]), (200, "started"))
        self.assertEqual(self.api.handle("GET", "/api/face/delete/alice", None, AUTH)[0], 404)
        self.assertEqual(self.api.handle("GET", "/api/face/people", None, AUTH)[1]["people"][0]["name"], "张三")

    def test_real_socket_round_trip(self) -> None:
        self.api.start("127.0.0.1", 0)
        self.addCleanup(self.api.close)
        base = f"http://127.0.0.1:{self.api.port}"
        with urlopen(base + "/health", timeout=3) as response:
            self.assertEqual(json.loads(response.read())["ready"], True)
        request = Request(base + "/api/vision/look_at", data=b"not json", method="POST",
                          headers={"Authorization": AUTH, "Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=3)
        self.assertEqual(caught.exception.code, 400)
        request = Request(base + "/api/vision/release_gaze", data=b"{}", method="POST",
                          headers={"Authorization": AUTH, "Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:
            self.assertTrue(json.loads(response.read())["ok"])


class TokenTests(unittest.TestCase):
    def test_env_token_wins_else_file_is_created_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state" / "api.token"
            self.assertEqual(load_or_create_token(TOKEN, path), TOKEN)
            created = load_or_create_token("", path)
            self.assertEqual(load_or_create_token("", path), created)
            with self.assertRaises(ValueError):
                load_or_create_token("short", path)


if __name__ == "__main__":
    unittest.main()
