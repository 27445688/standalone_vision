"""Dependency-free smoke tests for the canonical vision room contract."""

from __future__ import annotations

import json
import queue
import unittest

from .attention_gaze_arbiter import AttentionGazeArbiter
from .room_command_subscriber import RoomCommandSubscriber
from .room_event_publisher import RoomEventPublisher
from .room_message_subscriber import RoomMessageSubscriber
from .vision_protocol import (
    COMMAND_MESSAGE_TYPE,
    EXECUTION_MESSAGE_TYPE,
    PERCEPTION_MESSAGE_TYPE,
    TrackingPriorityGate,
    command_is_expired,
    infer_asr_route,
    is_execution_message,
    is_perception_message,
    make_execution_target,
    make_perception_event,
    normalize_command,
)


class _CapturePublisher:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def publish_execution(self, payload: dict) -> None:
        self.messages.append(dict(payload))


class ProtocolSmokeTests(unittest.TestCase):
    def test_fused_person_perception_is_not_aliased_to_face(self) -> None:
        event = make_perception_event(
            "person",
            camera_id="reb_vision",
            frame_id=7,
            tracks=[],
        )
        self.assertEqual(event["kind"], "person")

    def test_shared_tracking_priority_gate_persists_until_clear(self) -> None:
        gate = TrackingPriorityGate()
        self.assertTrue(gate.try_acquire({"priority": 90, "request_id": "manual"})[0])
        accepted, reason = gate.try_acquire({"priority": 70, "request_id": "asr"})
        self.assertFalse(accepted)
        self.assertEqual(reason["active_request_id"], "manual")
        gate.clear()
        self.assertTrue(gate.try_acquire({"priority": 70, "request_id": "asr"})[0])

    def test_shared_gate_rejects_older_same_priority_replay(self) -> None:
        gate = TrackingPriorityGate()
        accepted, _ = gate.try_acquire(
            {"priority": 80, "request_id": "newer", "issued_at_ms": 2_000}
        )
        self.assertTrue(accepted)

        accepted, reason = gate.try_acquire(
            {"priority": 80, "request_id": "older", "issued_at_ms": 1_999}
        )
        self.assertFalse(accepted)
        self.assertEqual(reason["reason"], "older_same_priority")
        self.assertEqual(gate.request_id, "newer")

    def test_shared_gate_clear_watermark_blocks_old_tracking_replay(self) -> None:
        gate = TrackingPriorityGate()
        self.assertTrue(
            gate.try_acquire(
                {"priority": 80, "request_id": "before_clear", "issued_at_ms": 2_000}
            )[0]
        )
        gate.clear({"request_id": "clear", "issued_at_ms": 3_000})

        accepted, reason = gate.try_acquire(
            {"priority": 90, "request_id": "replayed", "issued_at_ms": 2_000}
        )
        self.assertFalse(accepted)
        self.assertEqual(reason["reason"], "at_or_before_clear_watermark")
        self.assertEqual(reason["clear_watermark_ms"], 3_000)

        # A delayed clear still stops the current command, but it must not move
        # the watermark behind the command that it just cleared.
        reordered = TrackingPriorityGate()
        self.assertTrue(
            reordered.try_acquire(
                {"priority": 80, "request_id": "active", "issued_at_ms": 5_000}
            )[0]
        )
        reordered.clear({"request_id": "delayed_clear", "issued_at_ms": 3_000})
        accepted, reason = reordered.try_acquire(
            {"priority": 90, "request_id": "middle_replay", "issued_at_ms": 4_000}
        )
        self.assertFalse(accepted)
        self.assertEqual(reason["clear_watermark_ms"], 5_000)

    def test_shared_gate_accepts_newer_higher_priority_command(self) -> None:
        gate = TrackingPriorityGate()
        gate.clear({"request_id": "clear", "issued_at_ms": 1_000})
        self.assertTrue(
            gate.try_acquire(
                {"priority": 70, "request_id": "asr", "issued_at_ms": 3_000}
            )[0]
        )
        accepted, _ = gate.try_acquire(
            {"priority": 90, "request_id": "manual", "issued_at_ms": 2_000}
        )
        self.assertTrue(accepted)
        self.assertEqual(gate.request_id, "manual")

    def test_asr_routes_pointing_and_ambiguous_queries(self) -> None:
        pointing = infer_asr_route("请指向那个杯子")
        self.assertEqual(pointing["target"], "object")
        self.assertEqual(pointing["intent"], "point_to_object")
        self.assertTrue(pointing["gesture_required"])
        self.assertEqual(pointing["query"], "杯子")

        point_face = infer_asr_route("看向手指指着的那个人脸")
        self.assertEqual(point_face["target"], "face")
        self.assertEqual(point_face["intent"], "point_to_face")
        self.assertEqual(point_face["action"], "track_face")
        self.assertTrue(point_face["gesture_required"])
        self.assertEqual(point_face["query"], "")

        pointed_cup = infer_asr_route("看向手指指着的杯子")
        self.assertEqual(pointed_cup["query"], "杯子")
        generic_object = infer_asr_route("看向手指指着的那个物体")
        self.assertEqual(generic_object["query"], "")

        ambiguous_point = infer_asr_route("请指向李佳")
        self.assertEqual(ambiguous_point["action"], "track_visual")
        self.assertEqual(ambiguous_point["target"], "visual")
        self.assertEqual(ambiguous_point["intent"], "point_to_visual")
        self.assertEqual(ambiguous_point["query"], "李佳")
        self.assertTrue(ambiguous_point["gesture_required"])

        object_restore = infer_asr_route("不用继续看杯子了")
        self.assertEqual(object_restore["action"], "clear_tracking")
        self.assertEqual(object_restore["intent"], "resume_object_tracking")
        self.assertEqual(object_restore["target"], "object")

        global_stop = infer_asr_route("停止所有追踪")
        self.assertEqual(global_stop["action"], "clear_tracking")
        self.assertEqual(global_stop["target"], "visual")

        person_or_object = infer_asr_route("请追踪李佳")
        self.assertEqual(person_or_object["action"], "track_visual")
        self.assertEqual(person_or_object["target"], "visual")
        self.assertEqual(person_or_object["query"], "李佳")
        headphones = infer_asr_route("看手里拿着的耳机")
        self.assertEqual(headphones["action"], "track_object")
        self.assertEqual(headphones["target"], "object")
        self.assertEqual(headphones["intent"], "track_object")
        self.assertEqual(headphones["query"], "耳机")
        self.assertEqual(headphones["reference"], "held_by_hand")
        english_headphones = infer_asr_route("headphones")
        self.assertEqual(english_headphones["action"], "track_object")
        self.assertEqual(english_headphones["target"], "object")
        gesture = infer_asr_route("竖手指")
        self.assertEqual(gesture["action"], "track_gesture")
        self.assertEqual(gesture["query"], "")
        spoken_gesture = infer_asr_route("看我的手势")
        self.assertEqual(spoken_gesture["target"], "gesture")
        self.assertEqual(spoken_gesture["intent"], "gesture_command")
        self.assertEqual(spoken_gesture["action"], "track_gesture")
        self.assertEqual(spoken_gesture["query"], "")
        self.assertIsNone(infer_asr_route("你好"))

        for sentence in (
            "你认识我吗",
            "你知道我是谁吗",
            "还记得我吗",
            "猜猜我是谁",
        ):
            identity = infer_asr_route(sentence)
            self.assertIsNotNone(identity, sentence)
            self.assertEqual(identity["target"], "face")
            self.assertEqual(identity["intent"], "identify_face")
            self.assertEqual(identity["reference"], "speaker")

        look_at_me = infer_asr_route("请看着我")
        self.assertEqual(look_at_me["target"], "face")
        self.assertEqual(look_at_me["reference"], "speaker")

    def test_command_expires_at_boundary(self) -> None:
        command = {"issued_at_ms": 1_000, "ttl_ms": 500}
        self.assertFalse(command_is_expired(command, at_ms=1_499))
        self.assertTrue(command_is_expired(command, at_ms=1_500))

    def test_configured_clock_offset_converts_explicit_expiry(self) -> None:
        command = normalize_command(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "request_id": "clock_skew",
                "issued_at_ms": 1_000_000,
                "ttl_ms": 4_000,
                "expires_at_ms": 1_004_000,
            },
            received_at_ms=2_000_000,
            source_clock_offset_ms=1_000_000,
        )
        self.assertEqual(command["issued_at_ms"], 2_000_000)
        self.assertEqual(command["expires_at_ms"], 2_004_000)
        self.assertFalse(command_is_expired(command, at_ms=2_000_000))

    def test_synchronized_clock_preserves_explicit_expiry(self) -> None:
        command = normalize_command(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "request_id": "synchronized_clock",
                "issued_at_ms": 2_000_000,
                "ttl_ms": 4_000,
                "expires_at_ms": 2_010_000,
            },
            received_at_ms=2_001_000,
        )
        self.assertEqual(command["issued_at_ms"], 2_000_000)
        self.assertEqual(command["expires_at_ms"], 2_010_000)

    def test_clear_replaces_a_full_tracking_queue(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomCommandSubscriber(
            "ws://test/reb_main", "object", "test", pending
        )
        pending.put_nowait({"action": "track_object", "request_id": "old"})
        clear = {
            "action": "clear_tracking",
            "source": "asr",
            "priority": 70,
            "request_id": "clear",
        }
        self.assertTrue(subscriber._enqueue(clear))
        self.assertEqual(pending.get_nowait()["request_id"], "clear")

    def test_object_restore_does_not_evict_unrelated_higher_priority_work(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomCommandSubscriber(
            "ws://test/reb_main", "visual", "test", pending
        )
        pending.put_nowait(
            {
                "action": "track_face",
                "target": "face",
                "source": "manual",
                "priority": 90,
                "request_id": "manual_face",
            }
        )
        restore = {
            "action": "clear_tracking",
            "target": "object",
            "source": "asr",
            "priority": 70,
            "request_id": "restore_object",
        }
        self.assertFalse(subscriber._enqueue(restore))
        self.assertEqual(pending.get_nowait()["request_id"], "manual_face")

    def test_unified_subscriber_forwards_plain_asr_as_internal_activity(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        activities: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomCommandSubscriber(
            "ws://test/reb_main",
            "visual",
            "unified",
            pending,
            asr_activity_queue=activities,
        )
        command = subscriber._parse_command(
            json.dumps({"type": "asr", "text": "你好，今天天气怎么样"})
        )
        self.assertIsNone(command)
        self.assertEqual(activities.get_nowait()["text"], "你好，今天天气怎么样")

    def test_full_queue_keeps_safety_and_allows_dropped_command_retry(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomCommandSubscriber(
            "ws://test/reb_main", "object", "test", pending
        )
        safety = {
            "action": "track_object",
            "source": "safety",
            "priority": 100,
            "request_id": "safety",
        }
        pending.put_nowait(safety)
        wire = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "request_id": "retryable",
            }
        )
        first = subscriber._parse_command(wire)
        self.assertIsNotNone(first)
        self.assertFalse(subscriber._enqueue(first))
        self.assertEqual(pending.get_nowait()["request_id"], "safety")
        self.assertIsNotNone(subscriber._parse_command(wire))

    def test_full_queue_does_not_evict_higher_priority_command(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomCommandSubscriber(
            "ws://test/reb_main", "object", "test", pending
        )
        pending.put_nowait(
            {
                "action": "track_object",
                "source": "manual",
                "priority": 90,
                "request_id": "manual",
            }
        )
        low = {
            "action": "track_object",
            "source": "asr",
            "priority": 70,
            "request_id": "asr",
        }
        self.assertFalse(subscriber._enqueue(low))
        self.assertEqual(pending.get_nowait()["request_id"], "manual")

    def test_attention_queue_does_not_evict_higher_priority_command(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomMessageSubscriber(
            "ws://test/reb_main",
            pending,
            protect_control_messages=True,
        )
        subscriber._put(
            {
                "action": "track_object",
                "source": "manual",
                "priority": 90,
                "request_id": "manual",
            }
        )
        subscriber._put(
            {
                "action": "track_object",
                "source": "asr",
                "priority": 70,
                "request_id": "asr",
            }
        )
        self.assertEqual(pending.get_nowait()["request_id"], "manual")

    def test_attention_command_queue_preserves_clear_from_later_traffic(self) -> None:
        pending: queue.Queue[dict] = queue.Queue(maxsize=1)
        subscriber = RoomMessageSubscriber(
            "ws://test/reb_main",
            pending,
            protect_control_messages=True,
        )
        subscriber._put(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "request_id": "clear",
            }
        )
        subscriber._put(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "request_id": "later",
            }
        )
        self.assertEqual(pending.get_nowait()["request_id"], "clear")

    def test_normalizer_rejects_old_command_types(self) -> None:
        old = {"type": "object", "action": "track_object", "target": "object"}
        self.assertIsNone(normalize_command(old, received_at_ms=1_000))

        new = normalize_command(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "timestamp_ms": 1_000,
            },
            received_at_ms=1_000,
        )
        self.assertEqual(new["type"], COMMAND_MESSAGE_TYPE)
        self.assertEqual(new["action"], "track_object")
        self.assertEqual(new["query"], "cup")

        structured_pointing = normalize_command(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "intent": "point_to_face",
                "target": "face",
                "timestamp_ms": 1_000,
            },
            received_at_ms=1_000,
        )
        self.assertTrue(structured_pointing["gesture_required"])

        structured_visual_point = normalize_command(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_visual",
                "intent": "point_to_visual",
                "target": "visual",
                "query": "李佳",
                "timestamp_ms": 1_000,
            },
            received_at_ms=1_000,
        )
        self.assertTrue(structured_visual_point["gesture_required"])

    def test_asr_retry_id_is_stable_but_later_utterance_is_new(self) -> None:
        first = {"type": "asr", "text": "追踪李佳", "timestamp": 10_000}
        retry = normalize_command(first, received_at_ms=10_010)
        same_retry = normalize_command(first, received_at_ms=10_020)
        later = normalize_command(
            {"type": "asr", "text": "追踪李佳", "timestamp": 20_000},
            received_at_ms=20_000,
        )
        self.assertEqual(retry["request_id"], same_retry["request_id"])
        self.assertNotEqual(retry["request_id"], later["request_id"])

    def test_message_type_checks_are_strict(self) -> None:
        self.assertTrue(is_perception_message({"type": PERCEPTION_MESSAGE_TYPE}))
        self.assertTrue(is_execution_message({"type": EXECUTION_MESSAGE_TYPE}))
        self.assertFalse(is_perception_message({"type": "face"}))
        self.assertFalse(is_execution_message({"type": "gaze_target"}))

    def test_execution_has_expiry_and_ordered_bbox(self) -> None:
        event = make_execution_target(
            state="tracking",
            bbox_norm=[0.8, 0.7, 0.2, 0.1],
            timestamp_ms=10_000,
            ttl_ms=250,
        )
        self.assertEqual(event["bbox_norm"], [0.2, 0.1, 0.8, 0.7])
        self.assertEqual(event["center_norm"], {"x": 0.5, "y": 0.4})
        self.assertEqual(event["expires_at_ms"], 10_250)

    def test_command_subscriber_accepts_only_new_boundary_types(self) -> None:
        subscriber = RoomCommandSubscriber("ws://test/reb_main", "object", "test", queue.Queue())
        self.assertIsNone(
            subscriber._parse_command(
                json.dumps({"type": "object", "action": "track_object", "target": "object"})
            )
        )
        parsed = subscriber._parse_command(
            json.dumps(
                {
                    "type": COMMAND_MESSAGE_TYPE,
                    "action": "track_object",
                    "target": "object",
                    "query": "cup",
                }
            )
        )
        self.assertEqual(parsed["type"], COMMAND_MESSAGE_TYPE)

    def test_all_runtimes_observe_global_tracking_priority(self) -> None:
        face = RoomCommandSubscriber("ws://test/reb_main", "face", "face", queue.Queue())
        object_runtime = RoomCommandSubscriber(
            "ws://test/reb_main", "object", "object", queue.Queue()
        )
        high_face = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "query": "李佳",
                "priority": 90,
                "request_id": "global_face_90",
            }
        )
        lower_object = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "priority": 70,
                "request_id": "global_object_70",
            }
        )
        self.assertIsNotNone(face._parse_command(high_face))
        self.assertIsNotNone(object_runtime._parse_command(high_face))
        self.assertIsNotNone(face._parse_command(lower_object))
        self.assertIsNotNone(object_runtime._parse_command(lower_object))

        face_management = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "register_face",
                "target": "face",
                "name": "张三",
                "request_id": "face_management_only",
            }
        )
        self.assertIsNotNone(face._parse_command(face_management))
        self.assertIsNone(object_runtime._parse_command(face_management))

        face_reload = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "reload_face",
                "target": "face",
                "request_id": "face_reload_only",
            }
        )
        self.assertIsNotNone(face._parse_command(face_reload))
        self.assertIsNone(object_runtime._parse_command(face_reload))

        object_only_clear = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "object",
                "request_id": "restore_object_only",
            }
        )
        self.assertIsNone(face._parse_command(object_only_clear))
        self.assertIsNotNone(object_runtime._parse_command(object_only_clear))

        global_clear = json.dumps(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "clear_all_visual",
            }
        )
        self.assertIsNotNone(face._parse_command(global_clear))
        self.assertIsNotNone(object_runtime._parse_command(global_clear))

    def test_publisher_forces_canonical_output_types(self) -> None:
        publisher = RoomEventPublisher("ws://test/reb_visualdata", "unused", "test")
        publisher.publish_perception({"kind": "face"})
        perception = publisher._queue.get_nowait()
        self.assertEqual(perception["type"], PERCEPTION_MESSAGE_TYPE)

        publisher.publish_execution({"state": "idle"})
        execution = publisher._queue.get_nowait()
        self.assertEqual(execution["type"], EXECUTION_MESSAGE_TYPE)

    def test_reliable_gesture_is_not_overwritten_by_latest_perception(self) -> None:
        publisher = RoomEventPublisher("ws://test/reb_visualdata", "unused", "test")
        publisher.publish_perception(
            {"kind": "gesture", "state": "start"},
            reliable=True,
        )
        publisher.publish_perception({"kind": "face", "state": "tracking"})

        gesture = publisher._reliable_queue.get_nowait()
        perception = publisher._queue.get_nowait()
        self.assertEqual(gesture["type"], PERCEPTION_MESSAGE_TYPE)
        self.assertEqual(gesture["kind"], "gesture")
        self.assertEqual(gesture["state"], "start")
        self.assertEqual(perception["kind"], "face")
        self.assertTrue(publisher._reliable_queue.empty())

class ArbiterSmokeTests(unittest.TestCase):
    @staticmethod
    def _arbiter(**kwargs) -> tuple[AttentionGazeArbiter, _CapturePublisher]:
        arbiter = AttentionGazeArbiter(
            "ws://test/reb_main",
            "ws://test/reb_visualdata",
            "ws://test/reb_visualdata",
            **kwargs,
        )
        capture = _CapturePublisher()
        arbiter.publisher = capture
        return arbiter, capture

    def test_named_query_uses_confirmed_face_identity(self) -> None:
        now = 1_000_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_visual",
                "intent": "resolve_visual_target",
                "target": "visual",
                "query": "李佳",
                "request_id": "req_name",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 7,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                        "detection_confidence": 0.9,
                        "identity": {"name": "李佳", "candidate": "张三"},
                    }
                ],
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_kind"], "face")
        self.assertEqual(result["target_id"], 7)
        self.assertFalse(arbiter._perception_subscriber.latest_only)

    def test_confirmed_face_wins_over_ambiguous_yoloe_result(self) -> None:
        now = 1_500_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_visual",
                "target": "visual",
                "query": "李佳",
                "request_id": "req_ambiguous_name",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 99,
                        "label": "李佳",
                        "confidence": 0.99,
                        "bbox_norm": [0.55, 0.2, 0.9, 0.8],
                    }
                ],
                target={
                    "track_id": 99,
                    "label": "李佳",
                    "confidence": 0.99,
                    "bbox_norm": [0.55, 0.2, 0.9, 0.8],
                    "request_id": "req_ambiguous_name",
                },
            )
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 7,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                        "detection_confidence": 0.55,
                        "identity": {"name": "李佳"},
                    }
                ],
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["target_kind"], "face")
        self.assertEqual(result["target_id"], 7)

    def test_pointing_command_requires_confirmed_ray_association(self) -> None:
        now = 1_800_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "intent": "point_to_object",
                "target": "object",
                "query": "杯子",
                "gesture_required": True,
                "request_id": "req_pointing",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 12,
                        "label": "cup",
                        "query": "杯子",
                        "confidence": 0.95,
                        "bbox_norm": [0.4, 0.3, 0.7, 0.8],
                    }
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "lost")

        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now + 1,
                tracks=[],
                target={
                    "track_id": 12,
                    "label": "cup",
                    "query": "杯子",
                    "request_id": "req_pointing",
                    "confidence": 0.95,
                    "pointing_confirmed": True,
                    "bbox_norm": [0.4, 0.3, 0.7, 0.8],
                },
            )
        )
        result = arbiter.process_once(now + 1)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_id"], 12)

    def test_pointing_face_requires_same_runtime_confirmation(self) -> None:
        now = 1_850_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "intent": "point_to_face",
                "target": "face",
                "gesture_required": True,
                "request_id": "req_point_face",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 5,
                        "confidence": 0.9,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                target={
                    "track_id": 5,
                    "confidence": 0.9,
                    "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    "pointing_confirmed": True,
                    "request_id": "req_point_face",
                },
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["target_kind"], "face")
        self.assertEqual(result["target_id"], 5)

    def test_asr_generic_pointing_face_does_not_require_registered_name(self) -> None:
        now = 1_875_000
        arbiter, _ = self._arbiter()
        command = normalize_command(
            {
                "type": "asr",
                "text": "看向手指指着的那个人脸",
                "timestamp_ms": now,
            },
            received_at_ms=now,
        )
        self.assertIsNotNone(command)
        assert command is not None
        self.assertEqual(command["intent"], "point_to_face")
        self.assertEqual(command.get("query", ""), "")
        arbiter.command_queue.put_nowait(command)
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                target={
                    "track_id": 5,
                    "confidence": 0.9,
                    "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    "pointing_confirmed": True,
                    "request_id": command["request_id"],
                },
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_kind"], "face")
        self.assertEqual(result["target_id"], 5)

    def test_gesture_command_has_explicit_start_and_stop_phases(self) -> None:
        now = 1_900_000
        arbiter, _ = self._arbiter()
        gesture_target = {
            "track_id": "hand:right",
            "label": "CROSS_EYES",
            "confidence": 0.9,
            "bbox_norm": [0.2, 0.2, 0.5, 0.7],
            "finger": "middle",
            "tip_norm": {"x": 0.42, "y": 0.18},
            "hand_area_ratio": 0.14,
            "hand_width_ratio": 0.28,
            "hand_height_ratio": 0.5,
            "active_finger_length_ratio": 0.19,
            "state": "active",
        }
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[gesture_target],
                target=gesture_target,
                state="active",
                gesture={"command": "CROSS_EYES", "state": "start", "actionable": True},
            )
        )
        started = arbiter.process_once(now)
        self.assertEqual(started["state"], "command")
        self.assertEqual(started["execution_mode"], "gesture_command")
        self.assertEqual(started["command"], "CROSS_EYES")
        self.assertEqual(started["phase"], "start")
        self.assertEqual(started["camera_id"], "reb_object")
        self.assertEqual(started["bbox_norm"], [0.2, 0.2, 0.5, 0.7])
        self.assertEqual(started["finger"], "middle")
        self.assertEqual(started["tip_norm"], {"x": 0.42, "y": 0.18})
        self.assertEqual(started["hand_area_ratio"], 0.14)
        self.assertEqual(started["hand_width_ratio"], 0.28)
        self.assertEqual(started["hand_height_ratio"], 0.5)
        self.assertEqual(started["active_finger_length_ratio"], 0.19)

        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now + 1,
                tracks=[],
                target=None,
                state="stop",
                gesture={"command": "CROSS_EYES", "state": "stop", "actionable": False},
            )
        )
        stopped = arbiter.process_once(now + 1)
        self.assertEqual(stopped["state"], "command")
        self.assertEqual(stopped["phase"], "stop")
        self.assertEqual(arbiter.process_once(now + 1_000)["state"], "idle")

    def test_one_camera_stop_does_not_end_same_gesture_from_other_camera(self) -> None:
        now = 1_910_000
        arbiter, _ = self._arbiter()

        for camera_id, phase, tick in (
            ("reb_face", "start", now),
            ("reb_object", "start", now + 1),
        ):
            arbiter.perception_queue.put_nowait(
                make_perception_event(
                    "gesture",
                    camera_id=camera_id,
                    timestamp_ms=tick,
                    tracks=[
                        {
                            "track_id": f"hand:{camera_id}:right",
                            "command": "CROSS_EYES",
                            "confidence": 0.9,
                            "state": phase,
                            "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                        }
                    ],
                    state=phase,
                    gesture={
                        "command": "CROSS_EYES",
                        "state": phase,
                        "actionable": True,
                    },
                )
            )
            result = arbiter.process_once(tick)

        self.assertEqual(result["phase"], "active")
        self.assertEqual(result["camera_id"], "reb_face")

        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_face",
                timestamp_ms=now + 2,
                tracks=[],
                state="stop",
                gesture={
                    "command": "CROSS_EYES",
                    "state": "stop",
                    "actionable": False,
                },
            )
        )
        still_active = arbiter.process_once(now + 2)
        self.assertEqual(still_active["state"], "command")
        self.assertEqual(still_active["phase"], "active")
        self.assertEqual(still_active["camera_id"], "reb_object")

    def test_clear_stops_gesture_and_blocks_held_active_heartbeat(self) -> None:
        now = 1_925_000
        arbiter, _ = self._arbiter()
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": "hand:right",
                        "command": "CROSS_EYES",
                        "confidence": 0.9,
                        "state": "start",
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="start",
                gesture={"command": "CROSS_EYES", "state": "start", "actionable": True},
            )
        )
        self.assertEqual(arbiter.process_once(now)["phase"], "start")

        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "clear_gesture",
                "timestamp_ms": now + 1,
            }
        )
        self.assertEqual(arbiter.process_once(now + 1)["phase"], "stop")

        # The physical finger is still held, so Object sends active rather
        # than a new start.  Clear must continue to suppress it.
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now + 2,
                tracks=[
                    {
                        "track_id": "hand:right",
                        "command": "CROSS_EYES",
                        "confidence": 0.9,
                        "state": "active",
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="active",
                gesture={"command": "CROSS_EYES", "state": "active", "actionable": True},
            )
        )
        self.assertEqual(arbiter.process_once(now + 2)["phase"], "stop")
        self.assertEqual(arbiter.process_once(now + 1_000)["state"], "idle")

    def test_clear_rejects_older_gesture_start_queued_behind_command(self) -> None:
        now = 1_935_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "clear_before_queued_gesture",
                "timestamp_ms": now - 100,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now - 50,
                tracks=[
                    {
                        "track_id": "hand:right",
                        "command": "CROSS_EYES",
                        "confidence": 0.9,
                        "state": "start",
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="start",
                gesture={
                    "command": "CROSS_EYES",
                    "state": "start",
                    "actionable": True,
                },
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "idle")
        self.assertIsNone(result.get("command"))

    def test_ordinary_coordinate_tracking_does_not_block_independent_gesture(self) -> None:
        now = 1_940_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "priority": 90,
                "request_id": "manual_object_90",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now,
                target={
                    "track_id": 5,
                    "label": "cup",
                    "request_id": "manual_object_90",
                    "confidence": 0.8,
                    "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                },
            )
        )
        self.assertEqual(arbiter.process_once(now)["target_id"], 5)

        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now + 1,
                tracks=[
                    {
                        "track_id": "hand:right",
                        "command": "CROSS_EYES",
                        "confidence": 0.99,
                        "state": "start",
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="start",
                gesture={"command": "CROSS_EYES", "state": "start", "actionable": True},
            )
        )
        result = arbiter.process_once(now + 1)
        self.assertEqual(result["state"], "command")
        self.assertEqual(result["execution_mode"], "gesture_command")
        self.assertEqual(result["command"], "CROSS_EYES")

    def test_identification_question_owns_simultaneous_index_gesture(self) -> None:
        now = 1_945_000
        arbiter, _ = self._arbiter()
        command = normalize_command(
            {"type": "asr", "text": "他是谁", "timestamp_ms": now},
            received_at_ms=now,
        )
        self.assertEqual(command["intent"], "identify_face")
        self.assertEqual(command["reference"], "current")
        arbiter.command_queue.put_nowait(command)
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "gesture",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": "hand:right",
                        "command": "CROSS_EYES",
                        "confidence": 0.99,
                        "state": "start",
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="start",
                gesture={
                    "command": "CROSS_EYES",
                    "state": "start",
                    "actionable": True,
                },
            )
        )
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "lost")
        self.assertNotEqual(result.get("execution_mode"), "gesture_command")

    def test_new_pointing_request_cannot_reuse_old_confirmation(self) -> None:
        now = 1_950_000
        arbiter, _ = self._arbiter()
        for action, request_id, tick in (
            ("track_object", "point_1", now),
            ("clear_tracking", "clear_1", now + 1),
            ("track_object", "point_2", now + 2),
        ):
            arbiter.command_queue.put_nowait(
                {
                    "type": COMMAND_MESSAGE_TYPE,
                    "action": action,
                    "target": "visual" if action == "clear_tracking" else "object",
                    "query": "杯子" if action != "clear_tracking" else "",
                    "gesture_required": action == "track_object",
                    "request_id": request_id,
                    "timestamp_ms": tick,
                }
            )
            if request_id == "point_1":
                arbiter.perception_queue.put_nowait(
                    make_perception_event(
                        "object",
                        camera_id="reb_object",
                        timestamp_ms=tick,
                        target={
                            "track_id": 12,
                            "label": "cup",
                            "query": "杯子",
                            "request_id": "point_1",
                            "pointing_confirmed": True,
                            "confidence": 0.9,
                            "bbox_norm": [0.4, 0.3, 0.7, 0.8],
                        },
                    )
                )
            result = arbiter.process_once(tick)
        self.assertEqual(result["state"], "lost")

    def test_open_vocab_envelope_does_not_confirm_resident_box(self) -> None:
        now = 1_975_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "钢铁侠手办",
                "request_id": "req_ironman",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 3,
                        "label": "cup",
                        "confidence": 0.99,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
                state="locating",
                query="钢铁侠手办",
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "lost")

    def test_confirmed_face_replaces_older_object_inside_hold_window(self) -> None:
        now = 1_990_000
        arbiter, _ = self._arbiter(target_hold_ms=1_000)
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_visual",
                "target": "visual",
                "query": "李佳",
                "request_id": "req_cross_frame_name",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 99,
                        "label": "李佳",
                        "confidence": 0.99,
                        "bbox_norm": [0.55, 0.2, 0.9, 0.8],
                    }
                ],
                target={
                    "track_id": 99,
                    "label": "李佳",
                    "confidence": 0.99,
                    "bbox_norm": [0.55, 0.2, 0.9, 0.8],
                    "request_id": "req_cross_frame_name",
                },
            )
        )
        self.assertEqual(arbiter.process_once(now)["target_kind"], "object")
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now + 100,
                tracks=[
                    {
                        "track_id": 7,
                        "detection_confidence": 0.55,
                        "identity": {"name": "李佳"},
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now + 100)["target_kind"], "face")

    def test_lost_track_is_not_promoted_to_tracking(self) -> None:
        now = 1_995_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "req_lost_face",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 7,
                        "state": "lost",
                        "confidence": 0.9,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "lost")

    def test_tracked_then_lost_immediately_revokes_old_coordinate(self) -> None:
        now = 1_997_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "req_face_disappears",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {
                        "track_id": 7,
                        "state": "tracked",
                        "confidence": 0.9,
                        "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                    }
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now + 1,
                tracks=[],
                target={
                    "track_id": 7,
                    "state": "lost",
                    "bbox_norm": [0.2, 0.2, 0.5, 0.7],
                },
                state="searching",
            )
        )
        result = arbiter.process_once(now + 1)
        self.assertEqual(result["state"], "lost")
        self.assertIsNone(result["target_id"])

    def test_old_perception_is_ignored_and_clear_stays_idle(self) -> None:
        now = 2_000_000
        arbiter, _ = self._arbiter()
        arbiter.perception_queue.put_nowait(
            {"type": "face", "track_id": 1, "bbox_norm": [0.1, 0.1, 0.4, 0.5]}
        )
        self.assertEqual(arbiter.process_once(now)["state"], "idle")

        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now + 10,
                tracks=[{"track_id": 2, "label": "cup", "confidence": 0.9, "bbox_norm": [0.4, 0.3, 0.7, 0.8]}],
            )
        )
        self.assertEqual(arbiter.process_once(now + 10)["state"], "idle")
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "request_id": "req_object",
                "timestamp_ms": now + 20,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "object",
                camera_id="reb_object",
                timestamp_ms=now + 20,
                tracks=[
                    {
                        "track_id": 2,
                        "label": "cup",
                        "confidence": 0.9,
                        "bbox_norm": [0.4, 0.3, 0.7, 0.8],
                    }
                ],
                target={
                    "track_id": 2,
                    "label": "cup",
                    "confidence": 0.9,
                    "bbox_norm": [0.4, 0.3, 0.7, 0.8],
                    "request_id": "req_object",
                },
            )
        )
        self.assertEqual(arbiter.process_once(now + 20)["state"], "tracking")
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "req_clear",
                "timestamp_ms": now + 30,
            }
        )
        self.assertEqual(arbiter.process_once(now + 30)["state"], "idle")
        # Fresh tracks remain in memory, but a clear command must not allow an
        # automatic selection on the next tick.
        self.assertEqual(arbiter.process_once(now + 40)["state"], "idle")

    def test_lower_priority_command_cannot_split_active_target(self) -> None:
        now = 2_500_000
        arbiter, _ = self._arbiter()
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "priority": 90,
                "request_id": "manual_cup",
                "timestamp_ms": now,
            }
        )
        arbiter.process_once(now)
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "bottle",
                "priority": 70,
                "request_id": "asr_bottle",
                "timestamp_ms": now + 10,
            }
        )
        arbiter.process_once(now + 10)
        self.assertEqual(arbiter.active_command["request_id"], "manual_cup")
        self.assertEqual(arbiter.active_command["query"], "cup")

    def test_target_hold_is_measured_from_selection_time(self) -> None:
        now = 3_000_000
        arbiter, _ = self._arbiter(target_hold_ms=350, switch_margin=0.0)
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "req_hold",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            make_perception_event(
                "face",
                camera_id="reb_face",
                timestamp_ms=now,
                tracks=[
                    {"track_id": 1, "confidence": 0.8, "bbox_norm": [0.1, 0.1, 0.3, 0.3]},
                    {"track_id": 2, "confidence": 0.4, "bbox_norm": [0.6, 0.1, 0.8, 0.3]},
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["target_id"], 1)

        for tick in (now + 100, now + 400):
            arbiter.perception_queue.put_nowait(
                make_perception_event(
                    "face",
                    camera_id="reb_face",
                    timestamp_ms=tick,
                    tracks=[
                        {"track_id": 1, "confidence": 0.1, "bbox_norm": [0.1, 0.1, 0.3, 0.3]},
                        {"track_id": 2, "confidence": 1.0, "bbox_norm": [0.6, 0.1, 0.8, 0.3]},
                    ],
                )
            )
            result = arbiter.process_once(tick)
            if tick == now + 100:
                self.assertEqual(result["target_id"], 1)
            else:
                self.assertEqual(result["target_id"], 2)


if __name__ == "__main__":
    unittest.main()
