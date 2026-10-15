from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from .durable_outbox import DurableOutbox
from .room_event_publisher import RoomEventPublisher
from .vision_protocol import make_perception_event


class DurableReliablePublisherTests(unittest.TestCase):
    def test_coordinate_latency_is_recorded_after_send_without_wire_metadata(self) -> None:
        publisher = RoomEventPublisher(
            "ws://test/reb_visualdata",
            "vision.perception",
            "unified",
            exact_payloads=True,
        )

        class WebSocket:
            def __init__(self) -> None:
                self.payload = None

            async def send(self, body: str) -> None:
                self.payload = json.loads(body)

        websocket = WebSocket()
        publisher.publish_coordinates(
            {
                "type": "vision.perception",
                "kind": "face",
                "tracks": [{"name": "audit", "bbox": {"x1": 1}}],
            },
            expires_at_ms=10_000,
            latency_started_monotonic=0.0,
        )
        _kind, _update, payload = publisher._peek_coordinates(0)  # noqa: SLF001
        with patch(
            "common.room_event_publisher.time.perf_counter", return_value=0.025
        ):
            asyncio.run(publisher._send(websocket, payload))  # noqa: SLF001
        self.assertEqual(websocket.payload["kind"], "face")
        self.assertNotIn("_latency_kind", websocket.payload)
        self.assertAlmostEqual(publisher.coordinate_latency_ms["face"], 25.0)
        publisher.close()

    def test_exact_payload_mode_does_not_add_wire_fields(self) -> None:
        publisher = RoomEventPublisher(
            "ws://test/reb_visualdata",
            "vision.perception",
            "unified",
            exact_payloads=True,
        )
        payload = {
            "type": "vision.perception",
            "kind": "gesture",
            "gesture": {
                "state": "active",
                "active_finger_length_ratio": 0.08,
            },
        }
        prepared = publisher._prepare_message(payload)
        publisher._apply_reliable_expiry(prepared)
        self.assertEqual(publisher._wire_payload(prepared), payload)
        publisher.close()

    def test_management_survives_restart_until_transport_ack(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "face.sqlite3"
            now = int(time.time() * 1000)
            publisher = RoomEventPublisher(
                "ws://test/reb_visualdata",
                "vision.perception",
                "face",
                reliable_spool_path=path,
                reliable_retention_ms=10_000,
            )
            publisher.publish_reliable(
                make_perception_event(
                    "face",
                    event_kind="management",
                    state="completed",
                    timestamp_ms=now,
                    management={
                        "action": "register_face",
                        "state": "completed",
                        "request_id": "req_register",
                    },
                )
            )
            self.assertEqual(publisher.pending_reliable_count, 1)
            publisher.close()

            reopened = DurableOutbox(path, retention_ms=10_000)
            record = reopened.peek(at_ms=now + 1)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.payload["event_kind"], "management")
            self.assertEqual(
                record.payload["management"]["request_id"],
                "req_register",
            )
            # websocket.send returning successfully is the current transport
            # acknowledgement; only then does the publisher call ack().
            reopened.ack(record.row_id)
            self.assertEqual(reopened.count(at_ms=now + 2), 0)
            reopened.close()

    def test_management_is_purged_at_configured_retention_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outbox = DurableOutbox(
                Path(directory) / "management.sqlite3",
                retention_ms=500,
            )
            row_id = outbox.enqueue(
                {
                    "type": "vision.perception",
                    "event_kind": "management",
                    "state": "completed",
                },
                created_at_ms=1_000,
            )
            self.assertIsNotNone(row_id)
            self.assertEqual(outbox.count(at_ms=1_499), 1)
            self.assertEqual(outbox.count(at_ms=1_500), 0)
            outbox.close()

    def test_expired_gesture_phase_is_removed_before_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "object.sqlite3"
            now = int(time.time() * 1000)
            publisher = RoomEventPublisher(
                "ws://test/reb_visualdata",
                "vision.perception",
                "object",
                reliable_spool_path=path,
                gesture_reliable_ttl_ms=100,
            )
            publisher.publish_perception(
                make_perception_event(
                    "gesture",
                    camera_id="reb_object",
                    timestamp_ms=now,
                    state="start",
                    gesture={
                        "command": "CROSS_EYES",
                        "state": "start",
                        "actionable": True,
                    },
                ),
                reliable=True,
            )
            outbox = publisher._reliable_outbox
            self.assertIsNotNone(outbox)
            assert outbox is not None
            record = outbox.peek(at_ms=now + 99)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.payload["ttl_ms"], 100)
            self.assertEqual(record.payload["expires_at_ms"], now + 100)
            self.assertIsNone(outbox.peek(at_ms=now + 100))

            queued = publisher._reliable_queue.get_nowait()
            self.assertTrue(
                publisher._message_is_expired(queued, now + 100)
            )
            publisher.close()


if __name__ == "__main__":
    unittest.main()
