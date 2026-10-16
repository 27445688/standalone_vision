from __future__ import annotations

import threading
import time
import unittest

from tests.helpers import people_frame, person
from vision_service.config import DescriptionConfig
from vision_service.description.facts import validate_facts
from vision_service.description.service import DescriptionService
from vision_service.description.vlm_client import LMStudioClient, clean_text


class Clock:
    def __init__(self, now: int = 1_000_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


class FakeClient:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.prompts: list[str] = []
        self.lock = threading.Lock()

    def ask(self, prompt, image, *, max_edge, max_tokens=128, max_chars=240):
        with self.lock:
            self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("LM Studio offline")
        if prompt == "SCENE":
            return "两人站在房间里。", {}
        return f"动作{image.shape[1]}", {}


def config(**overrides) -> DescriptionConfig:
    values = dict(interval_ms=1000, publish_interval_ms=1000, stale_after_ms=3000, max_people=4,
                  scene_prompt="SCENE", person_prompt="PERSON")
    values.update(overrides)
    return DescriptionConfig(**values)


def wait_idle(service: DescriptionService) -> None:
    deadline = time.monotonic() + 3
    while service._busy and time.monotonic() < deadline:
        time.sleep(0.01)


class DescriptionServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sent: list[dict] = []

    def make(self, client, clock, **overrides) -> DescriptionService:
        service = DescriptionService(config(**overrides), client, self.sent.append, camera_id="camera-a", clock=clock)
        self.addCleanup(service.close)
        return service

    def test_actions_are_bound_to_the_snapshot_people(self) -> None:
        clock = Clock()
        client = FakeClient()
        service = self.make(client, clock)
        frame = people_frame([person(3, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                              person(7, (1500, 300, 1700, 700))], timestamp_ms=clock.now)
        service.offer(frame)
        wait_idle(service)
        message = service.tick()
        self.assertEqual((message["type"], message["schema_version"], message["source"]), ("visualllm", 2, "vlm"))
        self.assertEqual(message["description"], "两人站在房间里。")
        self.assertEqual(message["timestamp"], frame.frame.timestamp_ms)
        actions = {item["id"]: item.get("action") for item in message["facts"]["subjects"]}
        self.assertEqual(actions, {"person_3": "动作400", "person_7": "动作200"})  # crop widths prove binding
        self.assertTrue(validate_facts(message["facts"]))
        self.assertEqual([p["subject_id"] for p in message["people"]], ["person_3", "person_7"])
        self.assertEqual(client.prompts.count("PERSON"), 2)

    def test_scene_answer_gets_the_recognised_names(self) -> None:
        clock = Clock()

        class NumberingClient(FakeClient):
            def ask(self, prompt, image, *, max_edge, max_tokens=128, max_chars=240):
                if prompt.startswith("场景"):
                    with self.lock:
                        self.prompts.append(prompt)
                    return "1号坐着看手机，2号拿着白色水杯。", {}
                return super().ask(prompt, image, max_edge=max_edge, max_tokens=max_tokens, max_chars=max_chars)

        client = NumberingClient()
        service = self.make(client, clock, scene_prompt="场景：{who}")
        frame = people_frame([person(3, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                              person(7, (1500, 300, 1700, 700))], timestamp_ms=clock.now)
        service.offer(frame)
        wait_idle(service)
        self.assertEqual(client.prompts[0], "场景：图里有2个人，用黄色框分别标为1号、2号")
        self.assertEqual(service.tick()["description"], "张三坐着看手机，一位朋友拿着白色水杯。")

    def test_vlm_failure_falls_back_to_perception_facts(self) -> None:
        clock = Clock()
        service = self.make(FakeClient(fail=True), clock)
        service.offer(people_frame([person(1, (0, 0, 300, 900))], timestamp_ms=clock.now))
        wait_idle(service)
        message = service.tick()
        self.assertEqual(message["source"], "perception")
        self.assertEqual(message["description"], "我看到1个人。")
        self.assertEqual(service.status()["failures"], 1)

    def test_stale_vlm_result_is_not_republished(self) -> None:
        clock = Clock()
        service = self.make(FakeClient(), clock)
        service.offer(people_frame([person(1, (0, 0, 300, 900))], timestamp_ms=clock.now))
        wait_idle(service)
        self.assertEqual(service.tick()["source"], "vlm")
        clock.now += 4000
        service._busy = True  # keep a new run from starting
        service.offer(people_frame([], timestamp_ms=clock.now))
        self.assertEqual(service.tick()["source"], "perception")

    def test_publish_cadence_and_disabled_mode(self) -> None:
        clock = Clock()
        service = self.make(None, clock, enabled=False)
        service.offer(people_frame([], timestamp_ms=clock.now))
        self.assertIsNotNone(service.tick())
        self.assertIsNone(service.tick())
        clock.now += 1000
        self.assertEqual(service.tick()["source"], "perception")
        self.assertEqual(len(self.sent), 2)

    def test_client_accepts_the_chat_endpoint_or_a_bare_host(self) -> None:
        for url in ("http://192.168.1.47:1234/api/v1/chat", "http://192.168.1.47:1234/", "http://192.168.1.47:1234"):
            client = LMStudioClient(None, url, "minicpm-v-4.6@f16")
            self.assertEqual(client.chat_url, "http://192.168.1.47:1234/api/v1/chat")
            self.assertEqual(client.models_url, "http://192.168.1.47:1234/api/v1/models")

    def test_clean_text(self) -> None:
        self.assertEqual(clean_text("<think>x</think>画面：一人 站 在 门口", 240), "一人站在门口")
        self.assertEqual(clean_text("很长" * 10, 5), "很长很长很")


if __name__ == "__main__":
    unittest.main()
