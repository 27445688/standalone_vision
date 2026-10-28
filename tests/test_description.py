from __future__ import annotations

import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from tests.helpers import people_frame, person
from vision_service.config import DescriptionConfig
from vision_service.description.facts import validate_facts
from vision_service.description.service import DescriptionService
from vision_service.description.vlm_client import LMStudioClient, VLMError, clean_text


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
            return "办公室，桌上有电脑。", {}
        if image.shape[1] == 400:  # person_3's crop
            return "在做：坐着看手机 拿着：水杯，白色", {}
        return "在做：站着 拿着：无", {}


def config(**overrides) -> DescriptionConfig:
    values = dict(interval_ms=1000, publish_interval_ms=1000, stale_after_ms=3000, max_people=4,
                  environment_prompt="SCENE", person_prompt="PERSON")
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
        service.offer(frame, looking_at="person_3", expressions={"person_3": "高兴"})
        wait_idle(service)
        message = service.tick()
        self.assertEqual((message["type"], message["schema_version"], message["source"]), ("visualllm", 2, "vlm"))
        self.assertEqual(message["description"],
                         "张三在左边，离我比较近，看手机，手里拿着白色的水杯。一位朋友在右边，站着。周围是办公室，桌上有电脑。")
        self.assertEqual(message["timestamp"], frame.frame.timestamp_ms)
        actions = {item["id"]: item.get("action") for item in message["facts"]["subjects"]}
        # answers come from each person's own crop, so they cannot swap between people
        self.assertEqual(actions, {"person_3": "看手机，手里拿着白色的水杯", "person_7": "站着"})
        observations = message["observations"]
        self.assertEqual((observations["version"], observations["people_count"], observations["looking_at"]),
                         (1, 2, "person_3"))
        zhang, friend = observations["people"]
        self.assertEqual((zhang["subject_id"], zhang["label"], zhang["known"], zhang["holding"], zhang["expression"],
                          zhang["is_gaze_target"], zhang["position"]["side"]),
                         ("person_3", "张三", True, "白色的水杯", "高兴", True, "left"))
        self.assertEqual((zhang["action"], zhang["action_detail"]), ("看手机", "坐着看手机"))
        self.assertEqual((friend["label"], friend["name"], friend["holding"], friend["position"]["side"]),
                         ("一位朋友", None, None, "right"))
        self.assertEqual(observations["environment"], "办公室，桌上有电脑")
        self.assertTrue(validate_facts(message["facts"]))
        self.assertEqual([p["subject_id"] for p in message["people"]], ["person_3", "person_7"])
        self.assertEqual(client.prompts.count("PERSON"), 2)

    def test_actions_change_only_when_two_rounds_agree(self) -> None:
        clock = Clock()
        replies = iter(["在做：专注看屏幕", "在做：学习电脑", "在做：低头看手机", "在做：专注看电脑",
                        "在做：看手机", "在做：拿着手机看"])

        class Sequence(FakeClient):
            def ask(self, prompt, image, *, max_edge, max_tokens=128, max_chars=240):
                return ("办公室", {}) if prompt == "SCENE" else (next(replies), {})

        service = self.make(Sequence(), clock)
        labels = []
        for _round in range(6):
            clock.now += 1000
            service.offer(people_frame([person(3, (100, 100, 500, 1000))], timestamp_ms=clock.now))
            wait_idle(service)
            message = service.tick()
            labels.append(message["observations"]["people"][0]["action"])
        # one stray "看手机" does not flip it; two in a row do
        self.assertEqual(labels, ["看电脑", "看电脑", "看电脑", "看电脑", "看电脑", "看手机"])

    def test_clothing_is_reported_and_only_a_new_colour_needs_two_rounds(self) -> None:
        clock = Clock()
        replies = iter(["在做：站着 穿着：黑色外套", "在做：站着 穿着：黑色上衣", "在做：站着 穿着：白色T恤",
                        "在做：站着 穿着：黑色外套"])

        class Sequence(FakeClient):
            def ask(self, prompt, image, *, max_edge, max_tokens=128, max_chars=240):
                return ("办公室", {}) if prompt == "SCENE" else (next(replies), {})

        service = self.make(Sequence(), clock)
        worn = []
        for _round in range(4):
            clock.now += 1000
            service.offer(people_frame([person(3, (100, 100, 500, 1000))], timestamp_ms=clock.now))
            wait_idle(service)
            worn.append(service.tick()["observations"]["people"][0]["clothing"])
        # the same colour in other words is the same clothes; one stray colour does not flip it
        self.assertEqual(worn, ["黑色外套", "黑色上衣", "黑色上衣", "黑色外套"])

    def test_people_must_stay_two_rounds_to_appear_or_leave(self) -> None:
        clock = Clock()
        service = self.make(None, clock, enabled=False)
        a, b = person(1, (0, 0, 300, 900)), person(2, (1500, 0, 1800, 900))
        changes, sentences = [], []
        for people in ([a], [a, b], [a], [a, b], [a, b], [a], [a]):
            service.offer(people_frame(people, timestamp_ms=clock.now))
            message = service.tick()
            changes.append([(item["type"], item["subject_id"]) for item in message["observations"]["changes"]])
            sentences.append("刚出现" in message["description"])
            clock.now += 1000
        self.assertEqual(changes, [[], [], [], [], [("appeared", "person_2")], [], [("left", "person_2")]])
        self.assertEqual(sentences, [False, False, False, False, True, False, False])

    def test_vlm_failure_falls_back_to_perception_facts(self) -> None:
        clock = Clock()
        service = self.make(FakeClient(fail=True), clock)
        service.offer(people_frame([person(1, (0, 0, 300, 900))], timestamp_ms=clock.now))
        wait_idle(service)
        message = service.tick()
        self.assertEqual(message["source"], "perception")
        self.assertEqual(message["description"], "一位朋友在左边，离我比较近。")
        self.assertEqual(message["observations"]["people"][0]["action"], None)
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

    def test_a_call_can_carry_a_shorter_timeout_than_the_client(self) -> None:
        class SlowHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                time.sleep(1.5)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = LMStudioClient(cv2, f"http://127.0.0.1:{server.server_address[1]}", "m", timeout_s=8.0)
        started = time.monotonic()
        with self.assertRaises(VLMError):
            client.ask("P", np.zeros((8, 8, 3), np.uint8), max_edge=64, timeout_s=0.3)
        self.assertLess(time.monotonic() - started, 1.2)

    def test_clean_text(self) -> None:
        self.assertEqual(clean_text("<think>x</think>画面：一人 站 在 门口", 240), "一人站在门口")
        self.assertEqual(clean_text("很长" * 10, 5), "很长很长很")


if __name__ == "__main__":
    unittest.main()
