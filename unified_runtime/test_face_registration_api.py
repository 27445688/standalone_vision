from __future__ import annotations

import json
import queue
import unittest
from http import HTTPStatus
from urllib.request import Request, urlopen

from unified_runtime.face_registration_api import FaceRegistrationHttpApi


class FaceRegistrationHttpApiTests(unittest.TestCase):
    def test_enqueue_builds_internal_unified_command(self) -> None:
        commands: queue.Queue[dict] = queue.Queue(maxsize=2)
        api = FaceRegistrationHttpApi(
            {"enabled": True, "host": "127.0.0.1", "port": 0},
            commands,
            default_samples=18,
        )
        status, response = api.enqueue(
            {
                "name": "张三",
                "samples": 12,
                "track_id": 7,
                "request_id": "register_zhangsan",
            }
        )
        self.assertEqual(status, HTTPStatus.ACCEPTED)
        self.assertTrue(response["ok"])
        self.assertEqual(response["state"], "queued")
        command = commands.get_nowait()
        self.assertEqual(command["action"], "register_face")
        self.assertEqual(command["target"], "face")
        self.assertEqual(command["name"], "张三")
        self.assertEqual(command["samples"], 12)
        self.assertEqual(command["track_id"], 7)
        self.assertEqual(command["source"], "http")

    def test_validation_queue_full_idempotency_and_single_active_session(self) -> None:
        full: queue.Queue[dict] = queue.Queue(maxsize=1)
        full.put_nowait({"occupied": True})
        api = FaceRegistrationHttpApi({}, full)
        status, response = api.enqueue({"name": "张三"})
        self.assertEqual(status, HTTPStatus.SERVICE_UNAVAILABLE)
        self.assertEqual(response["error"], "command_queue_full")

        commands: queue.Queue[dict] = queue.Queue(maxsize=3)
        api = FaceRegistrationHttpApi({}, commands)
        first_status, first = api.enqueue(
            {"name": "张三", "request_id": "same_request"}
        )
        self.assertEqual(first_status, HTTPStatus.ACCEPTED)
        retry_status, retry = api.enqueue(
            {"name": "张三", "request_id": "same_request"}
        )
        self.assertEqual(retry_status, HTTPStatus.OK)
        self.assertTrue(retry["idempotent"])
        conflict_status, conflict = api.enqueue(
            {"name": "李四", "request_id": "other_request"}
        )
        self.assertEqual(conflict_status, HTTPStatus.CONFLICT)
        self.assertEqual(conflict["error"], "registration_in_progress")
        self.assertEqual(commands.qsize(), 1)

        for payload in (
            {},
            {"name": "../bad"},
            {"name": "张三", "samples": 0},
            {"name": "张三", "samples": 101},
            {"name": "张三", "track_id": "bad"},
        ):
            with self.subTest(payload=payload):
                status, _response = FaceRegistrationHttpApi(
                    {}, queue.Queue()
                ).enqueue(payload)
                self.assertEqual(status, HTTPStatus.BAD_REQUEST)

    def test_progress_events_update_pollable_status(self) -> None:
        api = FaceRegistrationHttpApi({}, queue.Queue())
        api.enqueue({"name": "张三", "request_id": "req_progress"})
        api.record_events(
            [
                {
                    "action": "register_face",
                    "state": "progress",
                    "request_id": "req_progress",
                    "name": "张三",
                    "saved": 6,
                    "target_samples": 18,
                }
            ]
        )
        progress = api.get_status("req_progress")
        self.assertEqual(progress["state"], "progress")
        self.assertEqual(progress["saved"], 6)
        api.record_events(
            [
                {
                    "action": "register_face",
                    "state": "completed",
                    "request_id": "req_progress",
                    "name": "张三",
                    "samples": 108,
                    "people": 6,
                }
            ]
        )
        completed = api.get_status("req_progress")
        self.assertEqual(completed["state"], "completed")
        self.assertEqual(completed["saved"], 6)
        self.assertEqual(
            api.display_status(at_ms=completed["updated_at_ms"])["state"],
            "completed",
        )
        self.assertIsNone(
            api.display_status(
                at_ms=completed["updated_at_ms"] + api.terminal_display_ms + 1
            )
        )

    def test_real_http_post_and_get_status(self) -> None:
        commands: queue.Queue[dict] = queue.Queue()
        api = FaceRegistrationHttpApi(
            {"enabled": True, "host": "127.0.0.1", "port": 0},
            commands,
        )
        api.start()
        try:
            request = Request(
                api.url,
                data=json.dumps(
                    {
                        "name": "测试用户",
                        "samples": 5,
                        "request_id": "http_live_test",
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=2) as response:
                self.assertEqual(response.status, HTTPStatus.ACCEPTED)
                submitted = json.loads(response.read().decode("utf-8"))
            self.assertEqual(submitted["state"], "queued")
            with urlopen(
                f"{api.url}/{submitted['request_id']}",
                timeout=2,
            ) as response:
                polled = json.loads(response.read().decode("utf-8"))
            self.assertTrue(polled["ok"])
            self.assertEqual(polled["name"], "测试用户")
            self.assertEqual(polled["target_samples"], 5)
        finally:
            api.close()


if __name__ == "__main__":
    unittest.main()
