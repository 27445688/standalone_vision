from __future__ import annotations

import json
import queue
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tests.helpers import people_frame, person
from vision_service.api.http_server import VisionApi
from vision_service.gallery.management import FaceManagementService
from vision_service.gaze.controller import GazeController


class PortTests(unittest.TestCase):
    def test_a_second_server_cannot_share_the_port(self) -> None:
        import socket

        from vision_service.api.http_server import ExclusiveHTTPServer, port_available
        from http.server import BaseHTTPRequestHandler

        first = ExclusiveHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.addCleanup(first.server_close)
        port = first.server_address[1]
        self.assertFalse(port_available("127.0.0.1", port))
        with self.assertRaises(OSError):
            ExclusiveHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler).server_close()
        first.server_close()
        self.assertTrue(port_available("127.0.0.1", port))
        self.assertIsInstance(socket.SOL_SOCKET, int)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue: queue.Queue = queue.Queue()
        self.management = FaceManagementService(self.queue)
        self.addCleanup(self.management.close)
        self.gaze = GazeController()
        self.health = {"ok": True, "ready": True}
        self.api = VisionApi(gaze=self.gaze, management=self.management, known_names=lambda: ["张三"],
                             gallery_people=lambda: [{"face_id": "7", "name": "张三"}],
                             state=lambda: {"people": []}, health=lambda: dict(self.health),
                             outbox=lambda: {"robot": "A", "channels": {}})

    def test_health_is_public_and_reflects_readiness(self) -> None:
        self.assertEqual(self.api.handle("GET", "/health")[0], 200)
        self.health = {"ok": False, "ready": False}
        self.assertEqual(self.api.handle("GET", "/health")[0], 503)

    def test_no_authentication_is_required(self) -> None:
        self.assertEqual(self.api.handle("GET", "/api/vision/state")[0], 200)
        self.assertEqual(self.api.handle("GET", "/api/face/people")[0], 200)

    def test_intent_requests_go_to_the_intent_handler(self) -> None:
        calls = []

        def ask(body):
            calls.append(body)
            return 200, {"ok": True, "status": "ok", "description": "左边是白墙。"}

        api = VisionApi(gaze=self.gaze, management=self.management, known_names=list, gallery_people=list,
                        state=dict, health=dict, intent=ask)
        status, reply = api.handle("POST", "/api/vision/intent", {"question": "你看到了什么"})
        self.assertEqual((status, reply["description"]), (200, "左边是白墙。"))
        self.assertEqual(calls, [{"question": "你看到了什么"}])
        status, reply = self.api.handle("POST", "/api/vision/intent", {"question": "你看到了什么"})
        self.assertEqual((status, reply["error"]), (503, "intent_disabled"))

    def test_outbox(self) -> None:
        status, reply = self.api.handle("GET", "/api/vision/outbox")
        self.assertEqual((status, reply["robot"]), (200, "A"))

    def test_look_at_and_release(self) -> None:
        self.gaze.update(people_frame([person(1, (0, 0, 300, 900), (100, 100, 160, 170), name="张三")]))
        status, reply = self.api.handle("POST", "/api/vision/look_at",
                                        {"request_id": "g1", "target": {"name": "张三"}})
        self.assertEqual((status, reply["state"], reply["subject_id"]), (200, "tracking", "person_1"))
        self.assertEqual(self.api.handle("POST", "/api/vision/look_at", {"target": {"name": "李四"}})[0], 404)
        self.assertEqual(self.api.handle("POST", "/api/vision/look_at", {"request_id": 5, "target": {}})[0], 400)
        status, reply = self.api.handle("POST", "/api/vision/release_gaze", {"request_id": "g2"})
        self.assertEqual((status, reply["released"]), (200, True))

    def test_face_registration_round_trip(self) -> None:
        status, reply = self.api.handle("POST", "/api/face/register", {"face_id": "alice", "name": "Alice"})
        self.assertEqual((status, reply["state"]), (202, "queued"))
        command = self.queue.get_nowait()
        self.assertEqual((command["action"], command["name"]), ("register_face", "Alice"))
        self.management.record_events([{**command, "state": "started"}])
        status, reply = self.api.handle("GET", "/api/face/register/alice", None)
        self.assertEqual((status, reply["state"]), (200, "started"))
        self.assertEqual(self.api.handle("GET", "/api/face/delete/alice", None)[0], 404)
        self.assertEqual(self.api.handle("GET", "/api/face/people", None)[1]["people"][0]["name"], "张三")

    def test_real_socket_round_trip(self) -> None:
        self.api.start("127.0.0.1", 0)
        self.addCleanup(self.api.close)
        base = f"http://127.0.0.1:{self.api.port}"
        with urlopen(base + "/health", timeout=3) as response:
            self.assertEqual(json.loads(response.read())["ready"], True)
        with urlopen(base + "/", timeout=3) as response:
            self.assertIn("text/html", response.headers["Content-Type"])
            self.assertIn("/api/vision/outbox", response.read().decode("utf-8"))
        request = Request(base + "/api/vision/look_at", data=b"not json", method="POST",
                          headers={"Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=3)
        self.assertEqual(caught.exception.code, 400)
        request = Request(base + "/api/vision/release_gaze", data=b"{}", method="POST",
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:
            self.assertTrue(json.loads(response.read())["ok"])


if __name__ == "__main__":
    unittest.main()
