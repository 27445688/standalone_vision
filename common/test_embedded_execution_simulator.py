from __future__ import annotations

import queue
import unittest

from .embedded_execution_simulator import (
    EmbeddedExecutionConsumer,
    take_latest_execution,
)
from .room_message_subscriber import RoomMessageSubscriber
from .vision_protocol import make_execution_target, make_perception_event


class EmbeddedExecutionConsumerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.consumer = EmbeddedExecutionConsumer()
        self.now = 1_000_000

    def test_tracking_is_actionable_only_before_coordinate_expiry(self) -> None:
        payload = make_execution_target(
            state="tracking",
            target_kind="object",
            target_id=12,
            bbox_norm=[0.2, 0.3, 0.6, 0.7],
            timestamp_ms=self.now,
            ttl_ms=250,
        )
        decision = self.consumer.consume(payload, at_ms=self.now + 249)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.center_norm, (0.4, 0.5))
        self.assertIsNotNone(self.consumer.current(at_ms=self.now + 249))
        self.assertIsNone(self.consumer.current(at_ms=self.now + 250))

        expired = self.consumer.consume(payload, at_ms=self.now + 250)
        self.assertFalse(expired.accepted)
        self.assertEqual(expired.reason, "expired")

    def test_hold_lost_and_idle_accept_no_stale_coordinate(self) -> None:
        for index, state in enumerate(("hold", "lost", "idle"), start=1):
            with self.subTest(state=state):
                payload = make_execution_target(
                    state=state,
                    target_kind="face" if state == "hold" else None,
                    target_id=7 if state == "hold" else None,
                    timestamp_ms=self.now + index,
                    ttl_ms=250,
                )
                decision = self.consumer.consume(payload, at_ms=self.now + index)
                self.assertTrue(decision.accepted)
                self.assertEqual(decision.state, state)
                self.assertIsNone(decision.center_norm)

        stale_hold = make_execution_target(
            state="hold",
            target_kind="face",
            target_id=7,
            bbox_norm=[0.1, 0.1, 0.2, 0.2],
            timestamp_ms=self.now + 10,
            ttl_ms=250,
        )
        rejected = self.consumer.consume(stale_hold, at_ms=self.now + 10)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "lifecycle_coordinate_forbidden")

    def test_gesture_command_requires_explicit_mode_command_and_phase(self) -> None:
        payload = make_execution_target(
            state="command",
            target_kind="gesture",
            target_id="hand:reb_object:right",
            timestamp_ms=self.now,
            ttl_ms=250,
            execution_mode="gesture_command",
            command="CROSS_EYES",
            phase="start",
        )
        decision = self.consumer.consume(payload, at_ms=self.now)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.command, "CROSS_EYES")
        self.assertEqual(decision.phase, "start")

        malformed = dict(payload)
        malformed.pop("phase")
        rejected = self.consumer.consume(malformed, at_ms=self.now)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "invalid_gesture_command")

    def test_expiry_fields_must_be_self_consistent(self) -> None:
        payload = make_execution_target(
            state="idle",
            timestamp_ms=self.now,
            ttl_ms=250,
        )
        payload["expires_at_ms"] += 1
        rejected = self.consumer.consume(payload, at_ms=self.now)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "invalid_expiry_contract")

    def test_latest_invalid_execution_fails_closed_but_perception_does_not(self) -> None:
        active = make_execution_target(
            state="tracking",
            target_kind="object",
            target_id=12,
            bbox_norm=[0.2, 0.3, 0.6, 0.7],
            timestamp_ms=self.now,
            ttl_ms=500,
        )
        self.assertTrue(self.consumer.consume(active, at_ms=self.now).accepted)

        perception = make_perception_event("object", timestamp_ms=self.now + 1)
        ignored = self.consumer.consume(perception, at_ms=self.now + 1)
        self.assertFalse(ignored.accepted)
        self.assertIsNotNone(self.consumer.current(at_ms=self.now + 1))

        malformed = dict(active)
        malformed.pop("expires_at_ms")
        rejected = self.consumer.consume(malformed, at_ms=self.now + 2)
        self.assertEqual(rejected.reason, "missing_expiry_contract")
        self.assertIsNone(self.consumer.current(at_ms=self.now + 2))

    def test_latest_expired_and_unsupported_execution_fail_closed(self) -> None:
        for invalid_kind in ("expired", "unsupported"):
            with self.subTest(invalid_kind=invalid_kind):
                consumer = EmbeddedExecutionConsumer()
                active = make_execution_target(
                    state="tracking",
                    target_kind="object",
                    target_id=12,
                    bbox_norm=[0.2, 0.3, 0.6, 0.7],
                    timestamp_ms=self.now,
                    ttl_ms=500,
                )
                self.assertTrue(consumer.consume(active, at_ms=self.now).accepted)
                if invalid_kind == "expired":
                    invalid = make_execution_target(
                        state="idle",
                        timestamp_ms=self.now - 100,
                        ttl_ms=100,
                    )
                    expected_reason = "expired"
                else:
                    invalid = make_execution_target(
                        state="teleporting",
                        timestamp_ms=self.now + 1,
                        ttl_ms=250,
                    )
                    expected_reason = "unsupported_state"
                rejected = consumer.consume(invalid, at_ms=self.now + 1)
                self.assertFalse(rejected.accepted)
                self.assertEqual(rejected.reason, expected_reason)
                self.assertIsNone(consumer.current(at_ms=self.now + 1))

    def test_execution_decision_retains_tracking_metadata(self) -> None:
        payload = make_execution_target(
            state="tracking",
            target_kind="object",
            target_id=12,
            bbox_norm=[0.2, 0.3, 0.6, 0.7],
            request_id="req-12",
            camera_id="reb_object",
            attention_epoch=9,
            timestamp_ms=self.now,
            ttl_ms=250,
            track_id=12,
            observation_frame_id=77,
        )
        decision = self.consumer.consume(payload, at_ms=self.now)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.request_id, "req-12")
        self.assertEqual(decision.camera_id, "reb_object")
        self.assertEqual(decision.attention_epoch, 9)
        self.assertEqual(decision.track_id, 12)
        self.assertEqual(decision.observation_frame_id, 77)

    def test_gesture_retains_geometry_but_stop_clears_it(self) -> None:
        geometry = {
            "finger": "middle",
            "tip_norm": {"x": 0.42, "y": 0.18},
            "hand_area_ratio": 0.14,
            "hand_width_ratio": 0.28,
            "hand_height_ratio": 0.5,
            "active_finger_length_ratio": 0.19,
            "ray": {
                "origin": {"x": 0.42, "y": 0.18},
                "direction": {"x": 0.0, "y": -1.0},
                "angle_deg": -90.0,
            },
        }
        active = make_execution_target(
            state="command",
            target_kind="gesture",
            target_id="hand:reb_object:right",
            request_id="gesture-1",
            camera_id="reb_object",
            attention_epoch=3,
            timestamp_ms=self.now,
            ttl_ms=250,
            execution_mode="gesture_command",
            command="CROSS_EYES",
            phase="start",
            track_id="hand:reb_object:right",
            observation_frame_id=88,
            **geometry,
        )
        decision = self.consumer.consume(active, at_ms=self.now)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.finger, "middle")
        self.assertEqual(decision.tip_norm, (0.42, 0.18))
        self.assertEqual(decision.hand_area_ratio, 0.14)
        self.assertEqual(decision.hand_width_ratio, 0.28)
        self.assertEqual(decision.hand_height_ratio, 0.5)
        self.assertEqual(decision.active_finger_length_ratio, 0.19)
        self.assertEqual(decision.ray["angle_deg"], -90.0)

        stopped = dict(active)
        stopped["phase"] = "stop"
        stopped["timestamp_ms"] = self.now + 1
        stopped["expires_at_ms"] = self.now + 251
        stop_decision = self.consumer.consume(stopped, at_ms=self.now + 1)
        self.assertTrue(stop_decision.accepted)
        self.assertEqual(stop_decision.phase, "stop")
        self.assertIsNone(stop_decision.finger)
        self.assertIsNone(stop_decision.tip_norm)
        self.assertIsNone(stop_decision.hand_area_ratio)
        self.assertIsNone(stop_decision.hand_width_ratio)
        self.assertIsNone(stop_decision.hand_height_ratio)
        self.assertIsNone(stop_decision.active_finger_length_ratio)
        self.assertIsNone(stop_decision.ray)

    def test_room_batch_keeps_only_the_latest_execution_message(self) -> None:
        pending: queue.Queue[dict] = queue.Queue()
        start = make_execution_target(
            state="command",
            target_kind="gesture",
            target_id="hand:reb_object:right",
            timestamp_ms=self.now,
            ttl_ms=250,
            execution_mode="gesture_command",
            command="CROSS_EYES",
            phase="start",
        )
        active = dict(start)
        active["phase"] = "active"
        active["timestamp_ms"] = self.now + 1
        active["expires_at_ms"] = self.now + 251
        pending.put(start)
        pending.put(make_perception_event("object", timestamp_ms=self.now + 1))
        pending.put(active)

        latest = take_latest_execution(
            make_perception_event("face", timestamp_ms=self.now),
            pending,
        )
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest["phase"], "active")
        self.assertTrue(pending.empty())

    def test_execution_filter_runs_before_latest_only_replacement(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomMessageSubscriber(
            None,
            pending,
            latest_only=True,
            message_filter=lambda payload: payload.get("type") == "vision.execution",
        )
        first = make_execution_target(
            state="idle",
            timestamp_ms=self.now,
            ttl_ms=250,
        )
        second = make_execution_target(
            state="lost",
            timestamp_ms=self.now + 2,
            ttl_ms=250,
        )

        subscriber._put(first)
        subscriber._put(make_perception_event("object", timestamp_ms=self.now + 1))
        self.assertEqual(pending.qsize(), 1)
        self.assertEqual(pending.queue[0]["state"], "idle")

        subscriber._put(second)
        self.assertEqual(pending.qsize(), 1)
        self.assertEqual(pending.get_nowait()["state"], "lost")


if __name__ == "__main__":
    unittest.main()
