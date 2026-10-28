from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from vision_service.io.frame_source import OpenCVFrameSource, _LatestSlot, rgb24_to_bgr
from vision_service.io.room_publisher import RoomPublisher


class FakeSocket:
    def __init__(self, server: "FakeServer") -> None:
        self.server = server
        self.closed = asyncio.Event()
        self.incoming = list(server.incoming)

    async def send(self, text: str) -> None:
        if self.server.fail_next_send:
            self.server.fail_next_send = False
            self.closed.set()
            raise ConnectionError("dropped")
        self.server.received.append(json.loads(text))

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.incoming:
            return self.incoming.pop(0)
        await self.closed.wait()
        raise StopAsyncIteration


class FakeServer:
    def __init__(self, refuse: int = 0, incoming: tuple = ()) -> None:
        self.received: list[dict] = []
        self.incoming = list(incoming)
        self.refuse = refuse
        self.connections = 0
        self.fail_next_send = False

    def connect(self, _url: str):
        server = self

        class Context:
            async def __aenter__(self_inner):
                server.connections += 1
                if server.refuse > 0:
                    server.refuse -= 1
                    raise ConnectionRefusedError("refused")
                return FakeSocket(server)

            async def __aexit__(self_inner, *_exc):
                return False

        return Context()


def wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class RoomPublisherTests(unittest.TestCase):
    def make(self, server: FakeServer) -> RoomPublisher:
        publisher = RoomPublisher("ws://test", connect=server.connect, min_backoff_s=0.05, max_backoff_s=0.1)
        self.addCleanup(publisher.close)
        return publisher

    def test_newest_message_per_key_wins_before_connect(self) -> None:
        server = FakeServer()
        publisher = self.make(server)
        publisher.publish("face", {"n": 1})
        publisher.publish("face", {"n": 2})
        publisher.publish("people", {"n": 3})
        publisher.start()
        self.assertTrue(wait_until(lambda: len(server.received) == 2))
        self.assertEqual(server.received, [{"n": 2}, {"n": 3}])

    def test_outbox_keeps_recent_sent_messages_per_key(self) -> None:
        server = FakeServer()
        publisher = self.make(server)
        publisher.start()
        for n in range(25):
            publisher.publish("people", {"n": n})
            self.assertTrue(wait_until(lambda: len(server.received) == n + 1))
        publisher.publish("visualllm", {"description": "画面中有一人"})
        self.assertTrue(wait_until(lambda: len(server.received) == 26))
        outbox = publisher.outbox()
        self.assertTrue(outbox["connected"])
        people = outbox["keys"]["people"]
        self.assertEqual(people["sent"], 25)
        self.assertEqual([item["payload"]["n"] for item in people["messages"]], list(range(5, 25)))
        self.assertEqual(outbox["keys"]["visualllm"]["messages"][-1]["payload"]["description"], "画面中有一人")

    def test_publishing_does_not_cut_the_reconnect_backoff_short(self) -> None:
        server = FakeServer(refuse=1000)
        publisher = RoomPublisher("ws://test", connect=server.connect, min_backoff_s=0.3, max_backoff_s=0.3)
        self.addCleanup(publisher.close)
        publisher.start()
        self.assertTrue(wait_until(lambda: server.connections >= 1))
        for n in range(20):  # a camera keeps publishing while the Room is down
            publisher.publish("people", {"n": n})
            time.sleep(0.01)
        self.assertLessEqual(server.connections, 2)

    def test_incoming_messages_reach_the_handler(self) -> None:
        server = FakeServer(incoming=('{"type": "vision.intent"}', '{"type": "asr"}'.encode()))
        received: list[str] = []
        publisher = RoomPublisher("ws://test", connect=server.connect, min_backoff_s=0.05, max_backoff_s=0.1,
                                  on_message=received.append)
        self.addCleanup(publisher.close)
        publisher.start()
        self.assertTrue(wait_until(lambda: len(received) == 2))
        self.assertEqual(received, ['{"type": "vision.intent"}', '{"type": "asr"}'])

    def test_a_failing_handler_keeps_the_connection(self) -> None:
        server = FakeServer(incoming=("boom", "fine"))
        seen: list[str] = []

        def handler(text: str) -> None:
            seen.append(text)
            if text == "boom":
                raise ValueError("bad message")

        publisher = RoomPublisher("ws://test", connect=server.connect, min_backoff_s=0.05, max_backoff_s=0.1,
                                  on_message=handler)
        self.addCleanup(publisher.close)
        publisher.start()
        self.assertTrue(wait_until(lambda: seen == ["boom", "fine"]))
        publisher.publish("result", {"ok": True})
        self.assertTrue(wait_until(lambda: server.received == [{"ok": True}]))
        self.assertEqual(server.connections, 1)

    def test_expired_messages_are_dropped(self) -> None:
        server = FakeServer()
        publisher = self.make(server)
        publisher.publish("face", {"old": True}, expires_at_ms=int(time.time() * 1000) - 1)
        publisher.publish("people", {"fresh": True}, expires_at_ms=int(time.time() * 1000) + 60_000)
        publisher.start()
        self.assertTrue(wait_until(lambda: server.received == [{"fresh": True}]))
        self.assertEqual(publisher.dropped_expired, 1)

    def test_reconnects_and_resends_after_failures(self) -> None:
        server = FakeServer(refuse=2)
        publisher = self.make(server)
        publisher.start()
        server.fail_next_send = True
        publisher.publish("people", {"n": 1})
        self.assertTrue(wait_until(lambda: server.received == [{"n": 1}]))
        self.assertGreaterEqual(server.connections, 4)
        publisher.publish("people", {"n": 2})
        self.assertTrue(wait_until(lambda: server.received[-1] == {"n": 2}))
        self.assertTrue(publisher.snapshot()["connected"])


class FrameSourceTests(unittest.TestCase):
    def test_slot_returns_only_newer_frames_and_counts_skips(self) -> None:
        slot = _LatestSlot()
        self.assertIsNone(slot.take(0.01))
        for item in "abc":
            slot.put(item)
        self.assertEqual(slot.take(0.01)[0:2], ("c", 3))
        self.assertIsNone(slot.take(0.01))
        self.assertEqual(slot.skipped, 0)
        slot.put("d"); slot.put("e")
        self.assertEqual(slot.take(0.01)[0], "e")
        self.assertEqual(slot.skipped, 1)

    def test_take_wakes_when_a_frame_arrives(self) -> None:
        slot = _LatestSlot()
        threading.Timer(0.05, slot.put, args=("x",)).start()
        self.assertEqual(slot.take(1.0)[0], "x")

    def test_rgb_conversion(self) -> None:
        rgb = np.zeros((2, 3, 3), np.uint8)
        rgb[..., 0] = 255
        bgr = rgb24_to_bgr(3, 2, rgb.tobytes(), cv2)
        self.assertEqual(bgr[0, 0].tolist(), [0, 0, 255])
        with self.assertRaises(ValueError):
            rgb24_to_bgr(3, 3, rgb.tobytes(), cv2)

    def test_video_file_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "clip.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
            for value in range(5):
                writer.write(np.full((48, 64, 3), value * 40, np.uint8))
            writer.release()
            source = OpenCVFrameSource(cv2, path)
            self.addCleanup(source.close)
            first = source.read(2.0)
            second = source.read(2.0)
            self.assertEqual((first.width, first.height), (64, 48))
            self.assertGreater(second.frame_id, first.frame_id)

    def _directshow_camera(self, *, ignore_first_fourcc: bool) -> list[tuple]:
        calls: list[tuple] = []

        class FakeCapture:
            def __init__(self, *args) -> None:
                calls.append(("open", *args))
                self.values: dict = {}
                self.fourcc_sets = 0

            def isOpened(self) -> bool:
                return True

            def set(self, prop, value) -> bool:
                calls.append(("set", prop, value))
                if prop == 6:
                    self.fourcc_sets += 1
                    if ignore_first_fourcc and self.fourcc_sets == 1:
                        return False  # a driver that only takes MJPEG after the size is set
                self.values[prop] = value
                return True

            def get(self, prop) -> float:
                return float(self.values.get(prop, 0))

            def read(self):
                time.sleep(0.01)
                return False, None

            def release(self) -> None:
                pass

        fake = type("FakeCv2", (), {"VideoCapture": FakeCapture, "CAP_DSHOW": 700, "CAP_PROP_FOURCC": 6,
                                    "CAP_PROP_FRAME_WIDTH": 3, "CAP_PROP_FRAME_HEIGHT": 4, "CAP_PROP_FPS": 5,
                                    "VideoWriter_fourcc": staticmethod(cv2.VideoWriter_fourcc)})
        with self.assertLogs("vision_service.io.frame_source", "INFO") as logs:
            source = OpenCVFrameSource(fake, 0, width=1920, height=1080, fps=30, directshow=True)
        self.addCleanup(source.close)
        self.assertEqual(calls[0], ("open", 0, 700))
        self.assertIn("format=MJPG", logs.output[-1])
        return [call[1:] for call in calls if call[0] == "set"]

    def test_windows_camera_uses_directshow_mjpeg(self) -> None:
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        # MJPEG is requested before the resolution, or DirectShow falls back to raw YUY2.
        self.assertEqual(self._directshow_camera(ignore_first_fourcc=False),
                         [(6, mjpg), (3, 1920), (4, 1080), (5, 30)])
        # Drivers that ignore it before the size get MJPEG again, last: re-sending the fps afterwards
        # made a real camera fall back to raw YUY2 (format=YUY2, 9.5 fps at 720p).
        self.assertEqual(self._directshow_camera(ignore_first_fourcc=True),
                         [(6, mjpg), (3, 1920), (4, 1080), (5, 30), (6, mjpg)])

if __name__ == "__main__":
    unittest.main()
