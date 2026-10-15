"""Producer identity and ASR freshness at the actual subscriber boundary."""
from __future__ import annotations

import json
import queue
import unittest
from unittest.mock import patch

from common.room_command_subscriber import RoomCommandSubscriber


class CommandClockContractTests(unittest.TestCase):
    def setUp(self):
        self.now_ms = 1_000_000
        self.clock = patch("common.room_command_subscriber.time.time", return_value=self.now_ms / 1000)
        self.mock_time = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.activity = queue.Queue()
        self.subscriber = RoomCommandSubscriber(None, "visual", "test", queue.Queue(),
            asr_activity_queue=self.activity)

    def parse(self, payload, *, later_ms=0):
        self.mock_time.return_value = (self.now_ms + later_ms) / 1000
        return self.subscriber._parse_command(json.dumps(payload, ensure_ascii=False))

    @staticmethod
    def object_command(**fields):
        return {"type": "vision.command", "action": "track_object",
                "target": "object", "query": "cup", **fields}

    def test_same_unstamped_wire_retry_is_not_a_new_operation(self):
        wire = self.object_command()
        first = self.parse(wire)
        self.assertIsNotNone(first)
        self.assertIsNone(self.parse(wire, later_ms=1000))
        self.assertNotIn("issued_at_ms", wire)

    def test_new_explicit_producer_issue_time_is_a_new_operation(self):
        first = self.parse(self.object_command(issued_at_ms=self.now_ms))
        second = self.parse(self.object_command(issued_at_ms=self.now_ms + 1000), later_ms=1000)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertNotEqual(first["request_id"], second["request_id"])

    def test_manual_upgrade_of_same_target_is_not_deduped_as_brain_request(self):
        brain = self.parse(self.object_command(source="brain"))
        manual = self.parse(self.object_command(source="manual"), later_ms=1000)
        self.assertIsNotNone(manual)
        self.assertEqual((brain["priority"], manual["priority"]), (80, 90))
        self.assertNotEqual(brain["request_id"], manual["request_id"])

    def test_expired_ordinary_and_visual_asr_never_emit_activity(self):
        for text in ("你好", "看着杯子"):
            with self.subTest(text=text):
                self.assertIsNone(self.parse({"type": "asr", "text": text,
                    "issued_at_ms": self.now_ms - 20000, "expires_at_ms": self.now_ms - 10000}))
                self.assertTrue(self.activity.empty())

    def test_replayed_ordinary_asr_does_not_refresh_activity_time(self):
        wire = {"type": "asr", "text": "你好", "speaker_person_track_id": 10}
        self.assertIsNone(self.parse(wire))
        original = self.activity.get_nowait()
        self.assertEqual(original["received_at_ms"], self.now_ms)
        self.assertIsNone(self.parse(wire, later_ms=1000))
        self.assertTrue(self.activity.empty())

    def test_explicit_clock_offset_preserves_ordinary_asr_expiry(self):
        self.subscriber.source_clock_offset_ms = self.now_ms - 1000
        self.assertIsNone(self.parse({"type": "asr", "text": "你好",
            "issued_at_ms": 1000, "expires_at_ms": 1500}))
        self.assertEqual(self.activity.get_nowait()["timestamp_ms"], self.now_ms)
        self.assertIsNone(self.parse({"type": "asr", "text": "过期的一句话",
            "issued_at_ms": 1000, "expires_at_ms": 1500}, later_ms=501))
        self.assertTrue(self.activity.empty())


if __name__ == "__main__":
    unittest.main()
