from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import MagicMock, patch
from pathlib import Path
import time
import numpy as np

from common.vision_protocol import TrackingPriorityGate
from gesture_runtime.fusion import GestureCommandStep, PointingConfirmation
from unified_runtime.gesture_pipeline import GestureFrame, GestureHandFrame
from unified_runtime.interaction_context import InteractionContext
from unified_runtime.command_router import route_command
from unified_runtime.face_engine import FaceEngine
from common.frame_packet import FramePacket
from unified_runtime.main import _gesture_for_source


def face(track_id):
    return {"track_id": track_id, "state": "tracked", "fresh": True,
            "bbox": {"x1": 10, "y1": 10, "x2": 30, "y2": 30}}


class InteractionTests(unittest.TestCase):
    def context(self, multi=False):
        context = InteractionContext()
        people = [{"track_id": 10, "label": "person", "bbox_norm": [0, 0, .45, 1]}]
        entities = [{"entity_id": "A", "person_track_id": 10, "face_track_id": 1}]
        faces = [face(1)]
        if multi:
            people.append({"track_id": 20, "label": "person", "bbox_norm": [.55, 0, 1, 1]})
            entities.append({"entity_id": "B", "person_track_id": 20, "face_track_id": 2})
            faces.append(face(2))
        context.observe(entities=entities, face_tracks=faces, person_tracks=people, at_ms=1000)
        return context

    def test_object_task_preserves_largest_face_output(self):
        context = self.context(multi=True)
        context.note_asr({"text": "hello", "speaker_entity_id": "A"}, at_ms=1010)
        decision = context.prepare_command({"action": "track_object", "target": "object", "query": "cup",
                                            "speaker_entity_id": "A", "request_id": "cup"}, at_ms=1020)
        self.assertEqual(context.mode, "dialogue")
        self.assertTrue(context.commit_command(decision))
        self.assertEqual(context.mode, "object_task")
        self.assertEqual(context.select_face(face(2), face_tracks=[face(1), face(2)], at_ms=1030)["track_id"], 2)
        stop = context.prepare_command({"action": "cancel_object_tracking"}, at_ms=1040)
        context.commit_command(stop)
        self.assertEqual(context.mode, "returning_dialogue")
        self.assertEqual(context.select_face(face(2), face_tracks=[face(1), face(2)], at_ms=1050)["track_id"], 2)
        self.assertEqual(context.dialogue_partner["entity_id"], "A")

    def test_unknown_multi_person_speaker_is_not_current_face(self):
        context = self.context(multi=True)
        context.note_asr({"text": "hello"}, at_ms=1010)
        self.assertIsNone(context.dialogue_partner)
        decision = context.prepare_command({"action": "track_face", "reference": "speaker"}, at_ms=1020)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "speaker_ambiguous")

    def test_old_metadata_does_not_bind_new_command(self):
        context = self.context()
        decision = context.prepare_command({"action": "track_face", "reference": "speaker"}, at_ms=2000)
        self.assertFalse(decision.accepted)

    def test_transport_ttl_is_not_task_duration(self):
        context = self.context()
        decision = context.prepare_command({"action": "track_object", "target": "object", "ttl_ms": 100,
                                            "issued_at_ms": 1000}, at_ms=1020)
        self.assertTrue(context.commit_command(decision))
        self.assertFalse(context.tick(at_ms=10000))
        self.assertEqual(context.mode, "object_task")
        decision = context.prepare_command({"action": "track_object", "target": "object", "tracking_duration_ms": 500}, at_ms=11000)
        context.commit_command(decision)
        self.assertTrue(context.tick(at_ms=11500))
        self.assertNotEqual(context.mode, "object_task")

    def test_global_stop_does_not_resume_on_background_asr(self):
        context = self.context()
        context.commit_command(context.prepare_command({"action": "clear_tracking", "target": "all"}, at_ms=1010))
        context.note_asr({"text": "hello"}, at_ms=1020)
        self.assertEqual(context.mode, "paused")

    def test_only_actor_hand_may_resolve_pointing(self):
        context = self.context(multi=True)
        context.note_asr({"text": "hello", "speaker_entity_id": "A"}, at_ms=1010)
        step = GestureCommandStep(None, None, False, False, False)
        hands = [GestureHandFrame(index, {"landmarks": [{"x": x, "y": .5}]}, {}, step,
                                  {"ray": index}, True, True, True, 1, 1000)
                 for index, x in [(1, .2), (2, .8)]]
        gesture = GestureFrame(hands[0].raw, {}, step, hands[0].pointing_ray, True, True, hands)
        filtered = context.filter_gesture(gesture, at_ms=1020)
        self.assertEqual([hand.hand_track_id for hand in filtered.hands], [1])
        self.assertEqual(len(gesture.hands), 2)
        self.assertEqual(context.filter_gesture(gesture, at_ms=2000).hands, [])

    def test_cached_pointing_evidence_cannot_confirm_three_times(self):
        confirm = PointingConfirmation(3, .4)
        self.assertFalse(confirm.update(1, .9, evidence_token=(7, 1)))
        for _ in range(5):
            self.assertFalse(confirm.update(1, .9, evidence_token=(7, 1)))
        self.assertEqual(confirm.confirm_frames, 1)
        self.assertFalse(confirm.update(1, .9, evidence_token=(7, 2)))
        self.assertTrue(confirm.update(1, .9, evidence_token=(7, 3)))

    def test_invalid_face_does_not_reserve_priority_or_stop_objects(self):
        engine = FaceEngine.__new__(FaceEngine)
        engine.library = SimpleNamespace(person_names=lambda: ["Known"])
        engine.gate = TrackingPriorityGate()
        objects, attention, gesture, api = Mock(), Mock(), Mock(), Mock()
        objects.apply_command.return_value = []
        attention.prepare_command.side_effect = dict
        context = self.context()
        accepted = route_command({"action": "track_face", "target": "face", "name": "Missing", "priority": 90},
                                 context=context, face_engine=engine, object_engine=objects, face_attention=attention,
                                 object_attention=attention, gesture_pipeline=gesture, registration_api=api, at_ms=1100)
        self.assertFalse(accepted)
        self.assertIsNone(engine.gate.priority)
        objects.apply_command.assert_not_called()
        gesture.apply_command.assert_not_called()
        self.assertTrue(context.prepare_command({"action": "track_object", "priority": 70}, at_ms=1200).accepted)

    def test_expired_stop_cannot_clear_new_task(self):
        context = self.context()
        context.commit_command(context.prepare_command({"action": "track_object", "target": "object"}, at_ms=1000))
        decision = context.prepare_command({"action": "clear_tracking", "expires_at_ms": 1000}, at_ms=1100)
        self.assertFalse(decision.accepted)
        self.assertFalse(context.commit_command(decision))
        self.assertEqual(context.mode, "object_task")

    def test_named_face_command_is_not_overridden_by_dialogue_owner(self):
        context = self.context(multi=True)
        context.note_asr({"text": "hello", "speaker_entity_id": "A"}, at_ms=1010)
        context.commit_command(context.prepare_command({"action": "track_face", "target": "face", "name": "B",
                                                        "speaker_entity_id": "A"}, at_ms=1020))
        self.assertEqual(context.select_face(face(2), face_tracks=[face(1), face(2)], at_ms=1030)["track_id"], 2)

    def test_source_scaling_preserves_hand_observation_age(self):
        step = GestureCommandStep(None, None, False, False, False)
        ray = {"tip_px": {"x": 10, "y": 20}}
        hand = GestureHandFrame(1, {}, {}, step, ray, True, True, False, 7, 1000)
        gesture = GestureFrame({}, {}, step, ray, True, False, [hand], 7, 1000)
        small = FramePacket("test", 9, 1200, np.zeros((100, 100, 3)))
        large = FramePacket("test", 9, 1200, np.zeros((200, 200, 3)))
        scaled = _gesture_for_source(gesture, small, large)
        self.assertEqual(scaled.hands[0].evidence_token, hand.evidence_token)
        self.assertFalse(scaled.hands[0].is_fresh(1400))
        self.assertEqual(ray["tip_px"]["x"], 10)

    def test_actual_main_dialogue_and_object_keep_both_outputs(self):
        from unified_runtime import main as entrypoint
        from unified_runtime.face_engine import FaceEngineResult
        from unified_runtime.object_engine import ObjectEngineResult
        from unified_runtime.gesture_pipeline import SharedGesturePipeline
        faces, objects, publisher, capture, expression = [MagicMock() for _ in range(5)]
        faces.pointing_required = objects.pointing_required = False
        faces.registration = None
        faces.apply_command.return_value = objects.apply_command.return_value = []
        faces.poll_background.return_value = []
        a = {**face(1), "name": "A", "confidence": .99, "bbox_norm": [.1, .1, .3, .3]}
        cup = {"track_id": 7, "label": "cup", "confidence": .99, "fresh": True,
               "bbox_norm": [.6, .5, .8, .8], "bbox": {"x1": 60, "y1": 50, "x2": 80, "y2": 80}}
        body = {"track_id": 10, "label": "person", "confidence": .99, "fresh": True,
                "bbox_norm": [0, 0, .5, 1], "bbox": {"x1": 0, "y1": 0, "x2": 50, "y2": 100}}
        def face_process(packet, *_args, **_kwargs):
            return FaceEngineResult({"tracks": [dict(a)], "expires_at_ms": packet.captured_at_ms + 500}, [dict(a)], dict(a), [], [])
        def object_process(packet, *_args):
            tracks = [dict(body), dict(cup)]
            return ObjectEngineResult({"tracks": tracks, "target": dict(cup), "expires_at_ms": packet.captured_at_ms + 500}, tracks, dict(cup), [], [])
        faces.process.side_effect, objects.process.side_effect = face_process, object_process
        expression.observe.side_effect = lambda **kw: kw["selected_track"]
        queues = {}
        def subscriber_factory(*_args, **kwargs):
            queues.update(kwargs)
            return MagicMock(enabled=False)
        frame = np.zeros((100, 100, 3), np.uint8)
        def read():
            capture.last_frame_sequence += 1
            capture.last_frame_received_at_ms = int(time.time() * 1000)
            n = capture.last_frame_sequence
            if n == 1:
                queues["asr_activity_queue"].put({"text": "hello", "received_at_ms": capture.last_frame_received_at_ms})
            if n == 2:
                queues["command_queue"].put({"action": "track_object", "target": "object", "query": "cup"})
            if n == 4:
                queues["command_queue"].put({"action": "clear_tracking", "target": "object"})
            return True, frame
        capture.last_frame_sequence = 0
        capture.read.side_effect = read
        capture.metrics_snapshot.return_value = {"source_fps": 15}
        outputs = []
        publisher.enabled = False
        publisher.publish_coordinates.side_effect = lambda payload, **kw: outputs.append((capture.last_frame_sequence, payload))
        scheduler = MagicMock()
        scheduler.plan.return_value = frozenset({"face", "object", "gesture"})
        with (patch.object(entrypoint, "FaceEngine", return_value=faces),
              patch.object(entrypoint, "ObjectEngine", return_value=objects),
              patch.object(entrypoint, "SharedGesturePipeline", return_value=SharedGesturePipeline({}, model_root=Path('.'), disabled=True)),
              patch.object(entrypoint, "FaceExpressionRuntime", return_value=expression),
              patch.object(entrypoint, "FaceRegistrationHttpApi"),
              patch.object(entrypoint, "RoomCommandSubscriber", side_effect=subscriber_factory),
              patch.object(entrypoint, "RoomEventPublisher", return_value=publisher),
              patch.object(entrypoint, "LiveKitVideoSource", return_value=capture),
              patch.object(entrypoint, "GlobalInferenceScheduler", return_value=scheduler),
              patch.object(entrypoint.signal, "signal")):
            entrypoint.main(["--headless", "--max-frames", "5"])
        live = [(n, p["kind"], p["tracks"][0]) for n, p in outputs if p["tracks"]]
        self.assertTrue(any(n == 3 and kind == "object" for n, kind, _ in live))
        self.assertTrue(any(n == 3 and kind == "face" for n, kind, _ in live))
        self.assertTrue(any(n == 5 and kind == "face" and t["name"] == "A" for n, kind, t in live))


if __name__ == "__main__":
    unittest.main()
