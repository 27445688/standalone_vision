"""Compact coordinate output under slow inference, reconnect and concurrent IO."""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import patch

from .room_event_publisher import RoomEventPublisher


def coordinates(kind="object", x=10):
    return {"type": "vision.perception", "kind": kind,
            "tracks": [{"label" if kind == "object" else "name": "audit",
                        "bbox": {"x1": x, "y1": 10, "x2": x+10, "y2": 30}}]}


class CoordinatePublisherTests(unittest.TestCase):
    def publisher(self):
        publisher = RoomEventPublisher("ws://offline.invalid", "vision.perception", "unified",
                                       exact_payloads=True, queue_size=128)
        self.addCleanup(publisher.close)
        return publisher

    def run_sender(self, publisher, on_send, clock=None):
        sent = []
        original_sleep = asyncio.sleep

        async def yield_without_delay(_seconds):
            await original_sleep(0)

        class Connection:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def send(self, body):
                payload = json.loads(body)
                sent.append(payload)
                on_send(payload, len(sent))

        with (
            patch("websockets.legacy.client.connect", return_value=Connection()),
            patch("common.room_event_publisher.time.time", side_effect=lambda: (clock or [1000])[0] / 1000),
            patch("common.room_event_publisher.asyncio.sleep", side_effect=yield_without_delay),
        ):
            asyncio.run(asyncio.wait_for(publisher._run(), timeout=2))
        return sent

    def test_expired_coordinates_are_replaced_by_a_wire_compatible_revoke(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates(), expires_at_ms=999)
        sent = self.run_sender(publisher, lambda *_: publisher._stop.set())
        self.assertEqual(sent, [{"type": "vision.perception", "kind": "object", "tracks": []}])
        self.assertEqual(publisher.pending_count, 0)

    def test_fifo_burst_is_coalesced_per_kind_without_mutating_caller(self):
        publisher = self.publisher()
        for x in range(100):
            publisher.publish_coordinates(coordinates(x=x), expires_at_ms=1500)
        face = coordinates("face")
        publisher.publish_coordinates(face, expires_at_ms=1500)
        face["tracks"].clear()
        self.assertEqual(publisher.pending_count, 2)
        sent = self.run_sender(publisher, lambda _p, count: publisher._stop.set() if count == 2 else None)
        by_kind = {p["kind"]: p for p in sent}
        self.assertEqual(by_kind["object"]["tracks"][0]["bbox"]["x1"], 99)
        self.assertTrue(by_kind["face"]["tracks"])
        self.assertTrue(all(set(p) == {"type", "kind", "tracks"} for p in sent))

    def test_no_new_frames_still_revoke_a_delivered_target_at_its_deadline(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates(), expires_at_ms=1500)
        clock = [1000]

        def after_send(_payload, count):
            if count == 1:
                clock[0] = 1500
            else:
                publisher._stop.set()

        sent = self.run_sender(publisher, after_send, clock)
        self.assertTrue(sent[0]["tracks"])
        self.assertEqual(sent[1]["tracks"], [])
        self.assertIsNone(publisher._peek_coordinates(5000))

    def test_failed_revoke_is_retained_until_reconnect_send_succeeds(self):
        publisher = self.publisher()
        clear = {"type": "vision.perception", "kind": "object", "tracks": []}
        publisher.publish_coordinates(clear, expires_at_ms=None)

        def after_send(_payload, count):
            if count == 1:
                raise OSError("simulated disconnect")
            publisher._stop.set()

        sent = self.run_sender(publisher, after_send)
        self.assertEqual(sent, [clear, clear])
        self.assertEqual(publisher.pending_count, 0)

    def test_failed_coordinate_is_rechecked_for_expiry_after_reconnect(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates(), expires_at_ms=1500)
        clock = [1000]

        def after_send(_payload, count):
            if count == 1:
                clock[0] = 1600
                raise OSError("simulated disconnect")
            publisher._stop.set()

        sent = self.run_sender(publisher, after_send, clock)
        self.assertTrue(sent[0]["tracks"])
        self.assertEqual(sent[1]["tracks"], [])

    def test_update_during_await_send_is_not_removed_by_older_ack(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates(x=10), expires_at_ms=1500)

        def after_send(_payload, count):
            if count == 1:
                publisher.publish_coordinates(coordinates(x=50), expires_at_ms=1800)
            else:
                publisher._stop.set()

        sent = self.run_sender(publisher, after_send)
        self.assertEqual([p["tracks"][0]["bbox"]["x1"] for p in sent], [10, 50])

    def test_newer_clear_supersedes_pending_live_coordinates(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates(), expires_at_ms=1500)
        publisher.publish_coordinates({"type": "vision.perception", "kind": "object", "tracks": []},
                                      expires_at_ms=None)
        sent = self.run_sender(publisher, lambda *_: publisher._stop.set())
        self.assertEqual(sent[0]["tracks"], [])

    def test_busy_kind_does_not_starve_other_kind_during_slow_send(self):
        publisher = self.publisher()
        publisher.publish_coordinates(coordinates("face"), expires_at_ms=1500)
        publisher.publish_coordinates(coordinates("object"), expires_at_ms=1500)

        def after_send(_payload, count):
            if count == 1:
                publisher.publish_coordinates(coordinates("face", x=50), expires_at_ms=1800)
            if count == 3:
                publisher._stop.set()

        sent = self.run_sender(publisher, after_send)
        self.assertEqual([p["kind"] for p in sent], ["face", "object", "face"])

    def test_live_coordinates_require_a_deadline(self):
        publisher = self.publisher()
        with self.assertRaises(ValueError):
            publisher.publish_coordinates(coordinates(), expires_at_ms=None)


if __name__ == "__main__":
    unittest.main()
