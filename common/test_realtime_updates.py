from __future__ import annotations

import asyncio
import json
import unittest

from common.room_binary_protocol import pack_video_frame, unpack_video_frame
from common.room_event_publisher import RoomEventPublisher
from common.video_source import WebSocketImageSource


def gesture(state):
    return {"type": "vision.perception", "kind": "gesture", "gesture": {
        "state": state, "active_finger_length_ratio": .1 if state in {"start", "active"} else 0.0}}


class RealtimeUpdateTests(unittest.TestCase):
    def publisher(self):
        publisher = RoomEventPublisher("ws://offline.invalid", "vision.perception", "unified", exact_payloads=True)
        self.addCleanup(publisher.close)
        return publisher

    def test_v2_control_revocations_before_first_frame_have_complete_envelope(self):
        publisher = self.publisher()
        publisher.output_protocol_version = 2
        publisher.camera_id = "audit"
        sent = []
        class Socket:
            async def send(self, payload):
                sent.append(json.loads(payload))
        asyncio.run(publisher._send(Socket(), {"type": "vision.perception", "kind": "face", "tracks": []}))
        asyncio.run(publisher._send(Socket(), gesture("stop")))
        self.assertTrue(all(p.get("protocol_version") == 2 for p in sent))
        self.assertEqual([p["sequence"] for p in sent], [1, 2])
        self.assertEqual(sent[0]["camera_id"], "audit")
        self.assertIn("frame_size", sent[0])
        self.assertIsNone(sent[0]["frame_id"])
        self.assertIsNone(sent[0]["expires_at_ms"])

    def test_legacy_stop_supersedes_queued_active_on_real_send_path(self):
        publisher = self.publisher()
        publisher.publish(gesture("active"))
        publisher.publish_reliable(gesture("stop"))
        sent = []
        class Socket:
            closed = False
            async def send(self, payload):
                sent.append(json.loads(payload))
                publisher._stop.set()
        asyncio.run(publisher._send_pending(Socket()))
        self.assertEqual([item["gesture"]["state"] for item in sent], ["stop"])
        self.assertTrue(publisher._queue.empty())
        self.assertTrue(publisher._reliable_queue.empty())

    def test_delivered_gesture_expires_without_new_frames(self):
        publisher = self.publisher()
        publisher.publish_gesture(gesture("active"), expires_at_ms=1500, evidence_id=1)
        update = publisher._peek_gesture(1000)
        publisher._ack_gesture(update)
        self.assertIsNone(publisher._peek_gesture(1400))
        stopped = publisher._peek_gesture(1500)
        self.assertEqual(stopped.payload["gesture"]["state"], "stop")
        self.assertIs(publisher._peek_gesture(2000), stopped)

    def test_send_completion_cannot_erase_new_stop(self):
        publisher = self.publisher()
        publisher.publish_gesture(gesture("active"), expires_at_ms=1500, evidence_id=1)
        active = publisher._peek_gesture(1000)
        publisher.publish_gesture(gesture("stop"), expires_at_ms=None, evidence_id=2)
        publisher._ack_gesture(active)
        self.assertEqual(publisher._peek_gesture(1100).payload["gesture"]["state"], "stop")
        self.assertFalse(publisher.publish_gesture(gesture("active"), expires_at_ms=3000, evidence_id=1))

    def test_new_lifecycle_supersedes_pending_stop(self):
        publisher = self.publisher()
        publisher.publish_gesture(gesture("stop"), expires_at_ms=None, evidence_id=2)
        publisher.publish_gesture(gesture("start"), expires_at_ms=2000, evidence_id=3)
        self.assertEqual(publisher._peek_gesture(1500).payload["gesture"]["state"], "start")

    def test_room_control_messages_are_consumed(self):
        publisher = self.publisher()
        received = []
        class Socket:
            def __aiter__(self):
                return self.messages()
            async def messages(self):
                for message in ("WELCOME", "PRESENCE", "ACK"):
                    received.append(message)
                    yield message
        asyncio.run(publisher._drain_incoming(Socket()))
        self.assertEqual(received, ["WELCOME", "PRESENCE", "ACK"])

    def test_video_envelope_is_legacy_by_default_and_bounded(self):
        jpeg = b"jpeg"
        self.assertEqual(unpack_video_frame(pack_video_frame(jpeg)), (jpeg, None))
        metadata = {"session_id": "s", "frame_id": 1, "captured_at_ms": 1000}
        decoded, info = unpack_video_frame(pack_video_frame(jpeg, metadata))
        self.assertEqual(decoded, jpeg)
        self.assertEqual(info["frame_id"], 1)
        with self.assertRaises(ValueError):
            pack_video_frame(jpeg, {**metadata, "padding": "x" * 5000})

    def test_source_clock_must_be_explicit_before_age_enforcement(self):
        source = WebSocketImageSource.__new__(WebSocketImageSource)
        source.source_clock_offset_ms = None
        source.max_frame_age_ms = 500
        metadata = {"session_id": "s", "frame_id": 1, "captured_at_ms": 1}
        accepted = source._frame_metadata(metadata, 10000)
        self.assertFalse(accepted["clock_synchronized"])
        self.assertEqual(accepted["observed_at_ms"], 10000)
        source.source_clock_offset_ms = 0
        with self.assertRaisesRegex(ValueError, "expired"):
            source._frame_metadata({**metadata, "frame_id": 2}, 10000)
        accepted = source._frame_metadata({**metadata, "frame_id": 3, "captured_at_ms": 9900}, 10000)
        self.assertEqual(accepted["observed_at_ms"], 9900)
        self.assertTrue(accepted["clock_synchronized"])
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            source._frame_metadata({**metadata, "frame_id": 3, "captured_at_ms": 9900}, 10000)


if __name__ == "__main__":
    unittest.main()
