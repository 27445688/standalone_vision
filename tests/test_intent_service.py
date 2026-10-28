from __future__ import annotations

import json
import time
import unittest

import cv2

from tests.helpers import people_frame, person
from vision_service.config import IntentConfig
from vision_service.description.cloud_client import CloudError
from vision_service.description.vlm_client import VLMError
from vision_service.intent.protocol import InvalidIntent
from vision_service.intent.service import IntentService

ZHANG = person(1, (500, 100, 700, 700), (570, 130, 630, 200), name="张三")  # middle of a 1280x720 frame


def now_ms() -> int:
    return int(time.time() * 1000)


def snapshot(people, *, marker: int = 1, age_ms: int = 0):
    scene = people_frame(people, timestamp_ms=now_ms() - age_ms, width=1280, height=720)
    scene.frame.image[0, 0] = marker  # tells which frame a model was shown
    return scene


def intent(intent_id: str = "vi-1", **data) -> str:
    base = {"version": 1, "intent_id": intent_id, "conversation_id": "c-1", "route": "cloud",
            "question": "你看到了什么", "fresh_frame": False, "after_action": None, "deadline_ms": 1500,
            "source": "robot_main_brain"}
    return json.dumps({"type": "vision.intent", "ts": 1, "data": {**base, **data}}, ensure_ascii=False)


def wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class FakeCloud:
    model = "qwen-test"

    def __init__(self, chunks=(), *, configured: bool = True, error: Exception | None = None,
                 first_delay_s: float = 0.0, delay_s: float = 0.0) -> None:
        self.chunks, self.configured, self.error = list(chunks), configured, error
        self.first_delay_s, self.delay_s = first_delay_s, delay_s
        self.calls: list[dict] = []

    def stream(self, system, prompt, image, *, max_edge, max_tokens, temperature, timeout_s):
        self.calls.append({"system": system, "prompt": prompt, "image": image, "timeout_s": timeout_s})
        time.sleep(self.first_delay_s)
        if self.error is not None:
            raise self.error
        for chunk in self.chunks:
            yield chunk
            time.sleep(self.delay_s)


class FakeLocal:
    model = "minicpm-test"

    def __init__(self, answer: str = "白墙前有一张桌子。", *, error: Exception | None = None,
                 delay_s: float = 0.0) -> None:
        self.answer, self.error, self.delay_s = answer, error, delay_s
        self.calls: list[dict] = []

    def ask(self, prompt, image, *, max_edge, max_tokens=128, max_chars=240, timeout_s=None):
        self.calls.append({"prompt": prompt, "image": image, "timeout_s": timeout_s})
        time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.answer, {}


def config(**overrides) -> IntentConfig:
    values = dict(latest_frame_max_age_ms=500, fresh_frame_delay_ms=0, frame_wait_reserve_ms=100,
                  cloud_first_token_ms=300, local_fallback_min_ms=200, send_margin_ms=50,
                  system_prompt="SYSTEM", prompt="问：{question}\n{context}写画面。", marks_prompt="MARKS",
                  local_prompt="本地问：{question}\n{context}")
    values.update(overrides)
    return IntentConfig(**values)


class IntentServiceTests(unittest.TestCase):
    def make(self, cloud=None, local=None, **overrides) -> IntentService:
        self.sent: list[tuple[dict, int | None]] = []
        service = IntentService(config(**overrides), cloud=cloud, local=local,
                                publish=lambda message, expires: self.sent.append((message, expires)),
                                cv2_module=cv2)
        self.addCleanup(service.close)
        return service

    def results(self, count: int = 1, timeout: float = 3.0) -> list[dict]:
        self.assertTrue(wait_until(lambda: len(self.sent) >= count, timeout), f"expected {count} result(s)")
        return [message["data"] for message, _expires in self.sent]

    def test_the_latest_frame_is_described_by_the_cloud_with_names_bound(self) -> None:
        cloud = FakeCloud(["穿黑衣服的男子【1】", "坐在桌前。"])
        service = self.make(cloud, FakeLocal())
        scene = snapshot([ZHANG])
        untouched = int(scene.frame.image.sum())
        service.offer(scene)
        sent_at = now_ms()
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["model"], result["error"]),
                         ("ok", "cloud", "qwen-test", None))
        self.assertEqual(result["description"], "穿黑衣服的男子（张三）坐在桌前。")
        self.assertEqual((result["intent_id"], result["conversation_id"]), ("vi-1", "c-1"))
        self.assertLessEqual(result["frame_after_request_ms"], 0)
        self.assertGreaterEqual(result["latency_ms"], 0)
        message, expires = self.sent[0]
        self.assertEqual(message["type"], "vision.intent.result")
        self.assertAlmostEqual(expires, sent_at + 1500, delta=200)
        call = cloud.calls[0]
        self.assertIn("MARKS", call["prompt"])
        self.assertEqual(int(scene.frame.image.sum()), untouched)  # boxes go on a copy, never on the shared frame
        self.assertGreater(int(call["image"].sum()), untouched)

    def test_a_fresh_frame_must_be_taken_after_the_request(self) -> None:
        cloud = FakeCloud(["中间有一张桌子。"])
        service = self.make(cloud, FakeLocal())
        service.offer(snapshot([], marker=1, age_ms=50))
        service.receive(intent(fresh_frame=True))
        time.sleep(0.15)
        self.assertEqual(cloud.calls, [])
        service.offer(snapshot([], marker=2))
        (result,) = self.results()
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["frame_after_request_ms"], 0)
        self.assertEqual(int(cloud.calls[0]["image"][0, 0, 0]), 2)

    def test_without_a_qualifying_frame_the_answer_is_no_frame(self) -> None:
        for name, scene in (("no frame yet", None), ("latest frame too old", snapshot([], age_ms=2000))):
            with self.subTest(name):
                cloud = FakeCloud(["不该被调用。"])
                service = self.make(cloud, FakeLocal())
                if scene is not None:
                    service.offer(scene)
                service.receive(intent(deadline_ms=600))
                (result,) = self.results()
                self.assertEqual((result["status"], result["error"]), ("failed", "no_frame"))
                self.assertLessEqual(result["latency_ms"], 600)
                self.assertEqual(cloud.calls, [])

    def test_a_cloud_failure_falls_back_to_the_local_model_while_time_allows(self) -> None:
        local = FakeLocal("白墙前有一张桌子。")
        service = self.make(FakeCloud(error=CloudError("HTTP 500: busy")), local)
        service.offer(snapshot([ZHANG]))
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["model"]), ("ok", "local", "minicpm-test"))
        self.assertEqual(result["description"], "白墙前有一张桌子。认出的人：张三在画面中间。")
        self.assertIn("你看到了什么", local.calls[0]["prompt"])

    def test_without_a_cloud_key_the_local_model_answers(self) -> None:
        cloud = FakeCloud(["不该被调用。"], configured=False)
        service = self.make(cloud, FakeLocal())
        service.offer(snapshot([]))
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"]), ("ok", "local"))
        self.assertEqual(cloud.calls, [])

    def test_a_cloud_failure_without_time_for_the_local_model_is_reported(self) -> None:
        local = FakeLocal()
        service = self.make(FakeCloud(error=CloudError("HTTP 401: InvalidApiKey")), local,
                            local_fallback_min_ms=5000)
        service.offer(snapshot([]))
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["error"]), ("failed", "cloud", "cloud_error"))
        self.assertEqual(local.calls, [])

    def test_a_slow_cloud_answer_keeps_the_sentences_that_arrived_in_time(self) -> None:
        service = self.make(FakeCloud(["左边是白墙。", "中间有一张"], delay_s=1.2), FakeLocal())
        service.offer(snapshot([]))
        service.receive(intent(deadline_ms=700))
        (result,) = self.results()
        self.assertEqual((result["status"], result["description"]), ("ok", "左边是白墙。"))
        self.assertLessEqual(result["latency_ms"], 700)

    def test_no_first_word_in_time_is_a_cloud_timeout(self) -> None:
        service = self.make(FakeCloud(["很晚的回答。"], first_delay_s=1.0), FakeLocal(), cloud_first_token_ms=200,
                            local_fallback_min_ms=5000)
        service.offer(snapshot([]))
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual((result["status"], result["error"]), ("failed", "cloud_timeout"))
        self.assertLess(result["latency_ms"], 700)

    def test_a_local_answer_after_the_deadline_is_expired(self) -> None:
        service = self.make(FakeCloud(), FakeLocal(delay_s=1.0))
        service.offer(snapshot([]))
        service.receive(intent(route="local", deadline_ms=600))
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["error"]), ("failed", "local", "expired"))
        self.assertLessEqual(result["latency_ms"], 600)

    def test_a_local_model_error_is_reported(self) -> None:
        service = self.make(FakeCloud(), FakeLocal(error=VLMError("LM Studio offline")))
        service.offer(snapshot([]))
        service.receive(intent(route="local"))
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["error"]), ("failed", "local", "local_error"))

    def test_a_newer_intent_supersedes_the_running_one(self) -> None:
        service = self.make(FakeCloud(["左边是白墙。"], first_delay_s=0.4), FakeLocal(), cloud_first_token_ms=1000)
        service.offer(snapshot([]))
        service.receive(intent("vi-1"))
        time.sleep(0.1)
        service.receive(intent("vi-2"))
        results = {item["intent_id"]: item for item in self.results(2)}
        self.assertEqual((results["vi-1"]["status"], results["vi-1"]["error"]), ("failed", "superseded"))
        self.assertEqual(results["vi-2"]["status"], "ok")
        time.sleep(0.5)  # vi-1's call ends in the background; it must not answer again
        self.assertEqual(len(self.sent), 2)

    def test_a_repeated_intent_id_is_answered_once(self) -> None:
        service = self.make(FakeCloud(["左边是白墙。"]), FakeLocal())
        service.offer(snapshot([]))
        service.receive(intent("vi-1"))
        service.receive(intent("vi-1"))
        self.results()
        time.sleep(0.3)
        self.assertEqual(len(self.sent), 1)

    def test_an_invalid_request_is_answered_invalid_request(self) -> None:
        service = self.make(FakeCloud(), FakeLocal())
        service.receive(intent(route="both"))
        (result,) = self.results()
        self.assertEqual((result["intent_id"], result["status"], result["error"]),
                         ("vi-1", "failed", "invalid_request"))

    def test_the_local_route_asks_the_local_model_about_the_question(self) -> None:
        cloud, local = FakeCloud(["不该被调用。"]), FakeLocal("桌上有一个白色杯子。")
        service = self.make(cloud, local)
        service.offer(snapshot([]))
        service.receive(intent(route="local", question="你瞅瞅我拿的什么"))
        (result,) = self.results()
        self.assertEqual((result["status"], result["route"], result["description"]),
                         ("ok", "local", "桌上有一个白色杯子。"))
        self.assertIn("你瞅瞅我拿的什么", local.calls[0]["prompt"])
        self.assertEqual(cloud.calls, [])

    def test_names_stay_out_when_mention_names_is_off(self) -> None:
        cloud = FakeCloud(["穿黑衣服的男子【1】坐着。"])
        service = self.make(cloud, FakeLocal(), mention_names=False)
        scene = snapshot([ZHANG])
        service.offer(scene)
        service.receive(intent())
        (result,) = self.results()
        self.assertEqual(result["description"], "穿黑衣服的男子坐着。")
        self.assertIs(cloud.calls[0]["image"], scene.frame.image)
        self.assertNotIn("MARKS", cloud.calls[0]["prompt"])

    def test_a_finished_look_action_tells_the_model_which_way_the_camera_turned(self) -> None:
        for receipt, told in (("finished", True), ("dropped", False)):
            with self.subTest(receipt=receipt):
                cloud = FakeCloud(["那边是白墙。"])
                service = self.make(cloud, FakeLocal())
                service.offer(snapshot([]))
                service.receive(intent(question="你看看那边", after_action={
                    "script_id": "look_left", "receipt": receipt, "wait_ms": 900}))
                self.results()
                self.assertEqual("左边" in cloud.calls[0]["prompt"], told)

    def test_a_request_from_http_is_answered_to_the_caller_not_the_room(self) -> None:
        replies: list[dict] = []
        service = self.make(FakeCloud(["左边是白墙。"]), FakeLocal())
        service.offer(snapshot([]))
        service.submit({"question": "你看到了什么"}, lambda message, _expires: replies.append(message))
        self.assertTrue(wait_until(lambda: replies))
        self.assertEqual((replies[0]["data"]["status"], replies[0]["data"]["route"]), ("ok", "cloud"))
        self.assertEqual(self.sent, [])
        with self.assertRaises(InvalidIntent):
            service.submit({"route": "both"}, lambda *_args: None)

    def test_status_counts_answers_by_outcome(self) -> None:
        service = self.make(FakeCloud(["左边是白墙。"]), FakeLocal())
        service.receive(intent("vi-1", deadline_ms=400))
        self.results(1)
        service.offer(snapshot([]))
        service.receive(intent("vi-2"))
        self.results(2)
        status = service.status()
        self.assertEqual((status["ok"], status["failed"]), (1, {"no_frame": 1}))
        self.assertEqual(status["last"]["intent_id"], "vi-2")


if __name__ == "__main__":
    unittest.main()
