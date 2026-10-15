from __future__ import annotations

import unittest
from typing import Any

from .attention_gaze_arbiter import AttentionGazeArbiter
from .attention_policy import AttentionPolicyConfig
from .embedded_execution_simulator import EmbeddedExecutionConsumer
from .vision_protocol import (
    COMMAND_MESSAGE_TYPE,
    EXECUTION_MESSAGE_TYPE,
    PERCEPTION_MESSAGE_TYPE,
    make_perception_event,
    normalize_command,
)


class _CapturePublisher:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    def publish_execution(self, payload: dict[str, Any]) -> None:
        self.messages.append(dict(payload))


class _RoomHarness:
    """In-memory reb_main/reb_vision/reb_visualdata production boundary."""

    def __init__(self) -> None:
        self.publisher = _CapturePublisher()
        self.arbiter = AttentionGazeArbiter(
            "ws://test/reb_main",
            "ws://test/reb_visualdata",
            "ws://test/reb_visualdata",
            policy_config=AttentionPolicyConfig(
                ambient_face_enabled=False,
                lost_hold_ms=100,
                target_reacquire_memory_ms=250,
                execution_coordinate_max_age_ms=0,
            ),
        )
        self.arbiter.publisher = self.publisher
        self.consumer = EmbeddedExecutionConsumer()
        self.reb_visualdata: list[dict[str, Any]] = []

    def send_main(self, raw: dict[str, Any], *, received_at_ms: int) -> dict[str, Any]:
        command = normalize_command(raw, received_at_ms=received_at_ms)
        if command is None:
            raise AssertionError(f"reb_main command was rejected by protocol: {raw!r}")
        self.arbiter.command_queue.put_nowait(command)
        return command

    def publish_face(self, *, timestamp_ms: int, tracks: list[dict[str, Any]], target: dict[str, Any] | None = None, state: str = "tracking") -> None:
        event = make_perception_event(
            "face",
            camera_id="reb_vision",
            frame_id=timestamp_ms,
            timestamp_ms=timestamp_ms,
            tracks=tracks,
            target=target,
            state=state,
        )
        self._publish_perception("reb_visualdata", event)

    def publish_object(self, *, timestamp_ms: int, tracks: list[dict[str, Any]], target: dict[str, Any] | None = None, state: str = "tracking") -> None:
        event = make_perception_event(
            "object",
            camera_id="reb_vision",
            frame_id=timestamp_ms,
            timestamp_ms=timestamp_ms,
            tracks=tracks,
            target=target,
            state=state,
        )
        self._publish_perception("reb_visualdata", event)

    def publish_gesture(self, *, timestamp_ms: int, phase: str) -> None:
        event = make_perception_event(
            "gesture",
            camera_id="reb_vision",
            frame_id=timestamp_ms,
            timestamp_ms=timestamp_ms,
            tracks=(
                [
                    {
                        "track_id": "hand:reb_vision:right",
                        "label": "CROSS_EYES",
                        "command": "CROSS_EYES",
                        "confidence": 0.9,
                        "state": phase,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ]
                if phase != "stop"
                else []
            ),
            state=phase,
            gesture={
                "command": "CROSS_EYES",
                "state": phase,
                "actionable": phase != "stop",
            },
        )
        self._publish_perception("reb_visualdata", event)

    def _publish_perception(self, room: str, event: dict[str, Any]) -> None:
        self.assert_room_message(room, event, PERCEPTION_MESSAGE_TYPE)
        self.reb_visualdata.append(event)
        self.arbiter.perception_queue.put_nowait(event)

    @staticmethod
    def assert_room_message(room: str, event: dict[str, Any], expected_type: str) -> None:
        # Face/Object/Gesture share reb_vision as camera_id and multiplex all
        # runtime output onto reb_visualdata.
        if event.get("kind") in {"face", "object", "gesture", "person"}:
            assert event.get("camera_id") == "reb_vision"
        assert event.get("type") == expected_type

    def tick(self, at_ms: int) -> dict[str, Any]:
        execution = self.arbiter.process_once(at_ms)
        self.assert_room_message("reb_visualdata", execution, EXECUTION_MESSAGE_TYPE)
        decision = self.consumer.consume(execution, at_ms=at_ms)
        if not decision.accepted:
            raise AssertionError(f"embedded consumer rejected arbiter output: {decision}")
        return execution


class RoomLevelIntegrationTests(unittest.TestCase):
    def test_unified_runtime_lifecycle_reaches_embedded_consumer(self) -> None:
        harness = _RoomHarness()
        now = 2_000_000
        request_id = "req_object_lifecycle"
        harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "headphones",
                "request_id": request_id,
                "timestamp_ms": now,
                "ttl_ms": 4_000,
            },
            received_at_ms=now,
        )
        harness.publish_face(
            timestamp_ms=now,
            tracks=[
                {
                    "track_id": 4,
                    "identity": {"name": "unrelated"},
                    "bbox_norm": [0.05, 0.1, 0.2, 0.5],
                    "confidence": 0.99,
                }
            ],
        )
        target = {
            "track_id": 8,
            "label": "headphones",
            "query": "headphones",
            "request_id": request_id,
            "bbox_norm": [0.45, 0.3, 0.75, 0.65],
            "confidence": 0.91,
        }
        harness.publish_object(timestamp_ms=now, tracks=[target], target=target)
        tracking = harness.tick(now)
        self.assertEqual(tracking["state"], "tracking")
        self.assertEqual(tracking["target_id"], 8)

        # An authoritative empty object frame revokes the coordinate and
        # starts the arbiter's short hold window.
        harness.publish_object(timestamp_ms=now + 10, tracks=[], state="locating")
        held = harness.tick(now + 10)
        self.assertEqual(held["state"], "hold")
        self.assertIsNone(held["center_norm"])

        lost = harness.tick(now + 111)
        self.assertEqual(lost["state"], "lost")
        self.assertIsNone(lost["center_norm"])

        harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "req_clear_lifecycle",
                "timestamp_ms": now + 120,
            },
            received_at_ms=now + 120,
        )
        idle = harness.tick(now + 120)
        self.assertEqual(idle["state"], "idle")

        # A fresh validated gesture is still allowed after clear and uses the
        # same vision.execution boundary.
        harness.publish_gesture(timestamp_ms=now + 130, phase="start")
        gesture = harness.tick(now + 130)
        self.assertEqual(gesture["state"], "command")
        self.assertEqual(gesture["execution_mode"], "gesture_command")
        self.assertEqual(gesture["phase"], "start")
        self.assertIsNone(
            harness.consumer.current(at_ms=gesture["expires_at_ms"])
        )

        self.assertGreaterEqual(len(harness.reb_visualdata), 4)
        self.assertTrue(
            all(item["type"] == PERCEPTION_MESSAGE_TYPE for item in harness.reb_visualdata)
        )
        self.assertTrue(
            all(item["type"] == EXECUTION_MESSAGE_TYPE for item in harness.publisher.messages)
        )

    def test_duplicate_older_and_pre_clear_commands_cannot_reactivate_target(self) -> None:
        harness = _RoomHarness()
        now = 3_000_000
        first = {
            "type": COMMAND_MESSAGE_TYPE,
            "action": "track_object",
            "target": "object",
            "query": "cup",
            "request_id": "req_new",
            "priority": 80,
            "issued_at_ms": now + 100,
            "ttl_ms": 4_000,
        }
        command = harness.send_main(first, received_at_ms=now)
        target = {
            "track_id": 2,
            "label": "cup",
            "query": "cup",
            "request_id": command["request_id"],
            "bbox_norm": [0.3, 0.3, 0.5, 0.6],
            "confidence": 0.9,
        }
        harness.publish_object(timestamp_ms=now + 100, tracks=[target], target=target)
        self.assertEqual(harness.tick(now + 100)["state"], "tracking")
        epoch = harness.arbiter._attention_epoch

        # Same request_id is a transport retry and must not create a new
        # command/epoch.
        harness.send_main(first, received_at_ms=now + 101)
        harness.tick(now + 101)
        self.assertEqual(harness.arbiter.active_command["request_id"], "req_new")
        self.assertEqual(harness.arbiter._attention_epoch, epoch)

        # A newer request id with an older same-priority timestamp is a stale
        # replay and cannot replace the active command.
        harness.send_main(
            {
                **first,
                "request_id": "req_older",
                "issued_at_ms": now,
            },
            received_at_ms=now + 102,
        )
        harness.tick(now + 102)
        self.assertEqual(harness.arbiter.active_command["request_id"], "req_new")

        harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "req_clear",
                "issued_at_ms": now + 200,
            },
            received_at_ms=now + 200,
        )
        self.assertEqual(harness.tick(now + 200)["state"], "idle")

        # Even a higher-priority replay is blocked when its issued time is at
        # or before clear's watermark.
        replay_target = {**target, "request_id": "req_replayed"}
        harness.send_main(
            {
                **first,
                "request_id": "req_replayed",
                "priority": 100,
                "issued_at_ms": now + 150,
            },
            received_at_ms=now + 201,
        )
        harness.publish_object(
            timestamp_ms=now + 201,
            tracks=[replay_target],
            target=replay_target,
        )
        self.assertEqual(harness.tick(now + 201)["state"], "idle")
        self.assertIsNone(harness.arbiter.active_command)

        # A genuinely newer command can acquire the gate after clear.
        replacement = {
            **first,
            "request_id": "req_after_clear",
            "issued_at_ms": now + 300,
        }
        replacement_command = harness.send_main(
            replacement,
            received_at_ms=now + 300,
        )
        replacement_target = {**target, "request_id": replacement_command["request_id"]}
        harness.publish_object(
            timestamp_ms=now + 300,
            tracks=[replacement_target],
            target=replacement_target,
        )
        self.assertEqual(harness.tick(now + 300)["state"], "tracking")

    def test_identify_current_face_uses_unique_confirmed_face_target(self) -> None:
        harness = _RoomHarness()
        now = 3_500_000
        command = harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "intent": "identify_face",
                "target": "face",
                "reference": "current",
                "request_id": "req_identify_current_face",
                "timestamp_ms": now,
            },
            received_at_ms=now,
        )
        target = {
            "track_id": 31,
            "name": "李佳",
            "identity": {
                "name": "李佳",
                "votes": 4,
                "confidence": 0.91,
            },
            "bbox_norm": [0.25, 0.2, 0.5, 0.7],
            "confidence": 0.91,
            "request_id": command["request_id"],
            "identification_reference_confirmed": True,
        }
        harness.publish_face(timestamp_ms=now, tracks=[target], target=target)
        result = harness.tick(now)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_id"], 31)

    def test_identify_current_face_stays_lost_when_multiple_faces_are_visible(self) -> None:
        harness = _RoomHarness()
        now = 3_600_000
        command = harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "intent": "identify_face",
                "target": "face",
                "reference": "current",
                "request_id": "req_identify_ambiguous_face",
                "timestamp_ms": now,
            },
            received_at_ms=now,
        )
        first = {
            "track_id": 41,
            "name": "李佳",
            "identity": {"name": "李佳", "votes": 4, "confidence": 0.91},
            "bbox_norm": [0.1, 0.2, 0.35, 0.7],
            "confidence": 0.91,
            "request_id": command["request_id"],
        }
        second = {
            "track_id": 42,
            "name": "张三",
            "identity": {"name": "张三", "votes": 4, "confidence": 0.89},
            "bbox_norm": [0.6, 0.2, 0.85, 0.7],
            "confidence": 0.89,
            "request_id": command["request_id"],
        }
        harness.publish_face(timestamp_ms=now, tracks=[first, second], target=first)
        result = harness.tick(now)
        self.assertEqual(result["state"], "lost")
        self.assertIsNone(result["target_id"])

    def test_identification_unknown_cannot_execute_until_semantic_label_is_confirmed(self) -> None:
        harness = _RoomHarness()
        now = 4_000_000
        command = harness.send_main(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "intent": "identify_object",
                "target": "object",
                "reference": "held_by_hand",
                "request_id": "req_identify",
                "timestamp_ms": now,
            },
            received_at_ms=now,
        )
        unknown = {
            "track_id": 21,
            "label": "query object",
            "request_id": command["request_id"],
            "bbox_norm": [0.4, 0.3, 0.6, 0.6],
            "confidence": 0.9,
            "held_reference_confirmed": True,
            "identification": {
                "state": "unknown",
                "reason": "identifier_unavailable",
            },
        }
        harness.publish_object(timestamp_ms=now, tracks=[unknown], target=unknown)
        self.assertEqual(harness.tick(now)["state"], "lost")

        identified = {
            **unknown,
            "label": "wireless earbud",
            "identification": {
                "state": "identified",
                "label": "wireless earbud",
                "confidence": 0.91,
            },
        }
        harness.publish_object(timestamp_ms=now + 10, tracks=[identified], target=identified)
        tracking = harness.tick(now + 10)
        self.assertEqual(tracking["state"], "tracking")
        self.assertEqual(tracking["target_id"], 21)


if __name__ == "__main__":
    unittest.main()
