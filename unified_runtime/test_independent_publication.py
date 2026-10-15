"""Face/Object publication stays independent in the real main loop.

Inference and capture are deterministic; RoomEventPublisher keeps its real
coordinate slots but never starts a socket or creates a disk outbox.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from common.room_event_publisher import RoomEventPublisher
from common.vision_protocol import make_perception_event
from unified_runtime import main as entrypoint
from unified_runtime.face_attention import FaceAttentionDecision
from unified_runtime.face_engine import FaceEngineResult
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.interaction_context import InteractionContext
from unified_runtime.object_attention import CameraMotionEstimate, ObjectAttentionDecision
from unified_runtime.object_engine import ObjectEngineResult


def _face():
    return {"track_id": 1, "name": "Face A", "expression": None, "fresh": True,
            "state": "tracked", "confidence": .95, "detection_confidence": .95,
            "bbox": {"x1": 10, "y1": 10, "x2": 30, "y2": 30},
            "bbox_norm": [.1, .1, .3, .3], "center_norm": {"x": .2, "y": .2},
            "area_ratio": .04}


def _object():
    return {"track_id": 9, "label": "cup", "fresh": True, "state": "tracking",
            "confidence": .95, "source": "yolo26", "bbox": {"x1": 50, "y1": 50, "x2": 80, "y2": 80},
            "bbox_norm": [.5, .5, .8, .8], "center_norm": {"x": .65, "y": .65},
            "area_ratio": .09}


class _FaceSelector:
    def __init__(self):
        self.paused = False

    def prepare_command(self, command):
        return dict(command)

    def apply_command(self, command, **_kwargs):
        if command.get("action") == "clear_tracking" and command.get("target") == "face":
            self.paused = True

    def note_asr(self, *_args, **_kwargs):
        pass

    def select(self, perception, **_kwargs):
        tracks = perception.get("tracks", [])
        return FaceAttentionDecision(None if self.paused or not tracks else tracks[0], "fixture", "selected_face")


class _ObjectSelector:
    def __init__(self, active_frames):
        self.active_frames = set(active_frames)
        self.paused = False
        self.last_camera_motion = CameraMotionEstimate.translation(0, 0)

    def prepare_command(self, command):
        return dict(command)

    def apply_command(self, command, **_kwargs):
        if (command.get("action") == "clear_tracking" and command.get("target") == "object") or command.get("action") == "clear_object_tracking":
            self.paused = True

    def select(self, perception, **_kwargs):
        tracks = perception.get("tracks", [])
        active = not self.paused and perception["frame_id"] in self.active_frames and bool(tracks)
        return ObjectAttentionDecision(tracks[0] if active else None, "fixture", "current_object" if active else "idle_object", publish=active)


class _Capture:
    def __init__(self, frames):
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.base_ms = int(time.time() * 1000) - frames * 10
        self.last_frame_sequence = 0
        self.last_frame_received_at_ms = self.base_ms
        self.last_frame_observed_at_ms = self.base_ms
        self.last_frame_metadata = {}

    def read(self):
        self.last_frame_sequence += 1
        observed = self.base_ms + self.last_frame_sequence * 10
        self.last_frame_received_at_ms = self.last_frame_observed_at_ms = observed
        self.last_frame_metadata = {"received_at_ms": observed, "source_session_id": "publication-test",
                                    "source_frame_id": self.last_frame_sequence, "source_captured_at_ms": observed,
                                    "clock_synchronized": False}
        return True, self.frame.copy()

    def metrics_snapshot(self):
        return {"source_fps": 15, "latest_frame_age_ms": 0}

    def release(self):
        pass


class _Scheduler:
    def __init__(self, face_due):
        self._face_due = iter(face_due)

    def plan(self, *_args, **_kwargs):
        stages = {"object"}
        if next(self._face_due, False):
            stages.add("face")
        return frozenset(stages)

    def mark(self, *_args, **_kwargs):
        pass


class _Preview:
    enabled = False

    def show(self, _frame):
        return -1

    def hide(self):
        pass

    def close(self):
        pass


class IndependentPublicationTests(unittest.TestCase):
    def run_main(self, *, mode="idle", frames=3, face_due=None,
                 object_active_frames=None, object_present=True, command=None):
        now = int(time.time() * 1000)
        context = InteractionContext()
        if mode.endswith("_task"):
            kind = mode.removesuffix("_task")
            active = {"type": "vision.command", "action": "track_" + kind, "target": kind,
                      "request_id": "active-" + kind, "source": "brain", "priority": 80,
                      "reference": "scene", "issued_at_ms": now, "ttl_ms": 60000, "expires_at_ms": now + 60000}
            decision = context.prepare_command(active, at_ms=now)
            self.assertTrue(decision.accepted)
            context.commit_command(decision)
        elif mode == "dialogue":
            context.observe(face_tracks=[_face()], at_ms=now)
            context.note_asr({"text": "hello", "speaker_face_track_id": 1}, at_ms=now)
        self.assertEqual(context.mode, mode)
        capture = _Capture(frames)
        faces, objects, expression, api = (MagicMock() for _ in range(4))
        faces.pointing_required = objects.pointing_required = False
        faces.registration = None
        faces.library.person_names.return_value = ["Face A"]
        faces.apply_command.return_value = objects.apply_command.return_value = []
        faces.poll_background.return_value = []
        api.is_cancel_requested.return_value = False

        def face_result(packet, *_args, **_kwargs):
            track = _face()
            perception = make_perception_event("face", camera_id=packet.camera_id, frame_id=packet.frame_id,
                tracks=[track], target=track, state="tracking", captured_at_ms=packet.captured_at_ms,
                ttl_ms=500, expires_at_ms=packet.captured_at_ms + 500)
            return FaceEngineResult(perception, [track], track, [], [])

        def object_result(packet, *_args, **_kwargs):
            tracks = [_object()] if object_present else []
            target = tracks[0] if tracks else None
            perception = make_perception_event("object", camera_id=packet.camera_id, frame_id=packet.frame_id,
                tracks=tracks, target=target, state="tracking" if target else "idle", captured_at_ms=packet.captured_at_ms,
                ttl_ms=500, expires_at_ms=packet.captured_at_ms + 500)
            return ObjectEngineResult(perception, tracks, target, [], [], tracks)

        faces.process.side_effect = face_result
        objects.process.side_effect = object_result
        expression.observe.side_effect = lambda **kwargs: kwargs["selected_track"]
        publisher = RoomEventPublisher("ws://offline.invalid", "vision.perception", "publication-test", exact_payloads=True)
        publisher.start = lambda: None
        emitted = []
        publish = publisher.publish_coordinates
        def record(payload, *, expires_at_ms):
            emitted.append({"frame_id": capture.last_frame_sequence, "payload": copy.deepcopy(payload),
                            "expires_at_ms": expires_at_ms})
            publish(payload, expires_at_ms=expires_at_ms)
        publisher.publish_coordinates = record

        def subscriber(*_args, **kwargs):
            def inject():
                if command is not None:
                    kwargs["command_queue"].put({"type": "vision.command", "source": "brain", "priority": 80,
                        "request_id": "clear-one-kind", "issued_at_ms": now, "ttl_ms": 60000,
                        "expires_at_ms": now + 60000, **command})
            return SimpleNamespace(enabled=False, connected=False, start=inject, close=lambda: None)

        scheduler = _Scheduler(
            list(face_due) if face_due is not None else [True] * frames
        )
        with (patch.object(entrypoint, "FaceEngine", return_value=faces),
              patch.object(entrypoint, "ObjectEngine", return_value=objects),
              patch.object(entrypoint, "FaceAttentionSelector", return_value=_FaceSelector()),
              patch.object(entrypoint, "ObjectAttentionSelector", return_value=_ObjectSelector(
                  range(1, frames + 1) if object_active_frames is None else object_active_frames)),
              patch.object(entrypoint, "InteractionContext", return_value=context),
              patch.object(entrypoint, "SharedGesturePipeline", return_value=SharedGesturePipeline({}, model_root=Path("."), disabled=True)),
              patch.object(entrypoint, "FaceExpressionRuntime", return_value=expression),
              patch.object(entrypoint, "FaceRegistrationHttpApi", return_value=api),
              patch.object(entrypoint, "RoomCommandSubscriber", side_effect=subscriber),
              patch.object(entrypoint, "RoomEventPublisher", return_value=publisher),
              patch.object(entrypoint, "LiveKitVideoSource", return_value=capture),
              patch.object(entrypoint, "StreamPreview", return_value=_Preview()),
              patch.object(entrypoint, "UnifiedRenderer"),
              patch.object(entrypoint, "GpuMetrics", return_value=SimpleNamespace(close=lambda: None, snapshot=lambda: {})),
              patch.object(entrypoint, "GlobalInferenceScheduler", return_value=scheduler),
              patch.object(entrypoint.signal, "signal")):
            entrypoint.main(["--headless", "--max-frames", str(frames)])
        return emitted, publisher

    @staticmethod
    def messages(emitted, kind, *, live=None):
        return [item for item in emitted if item["payload"].get("kind") == kind
                and (live is None or bool(item["payload"].get("tracks")) == live)]

    def test_object_and_gesture_tasks_do_not_suppress_selected_face(self):
        for mode in ("object_task", "gesture_task"):
            with self.subTest(mode=mode):
                emitted, publisher = self.run_main(mode=mode)
                face_messages = self.messages(emitted, "face", live=True)
                self.assertEqual([item["frame_id"] for item in face_messages], [1, 2, 3])
                self.assertTrue(publisher._coordinates["face"].payload["tracks"])

    def test_dialogue_and_face_tasks_do_not_suppress_selected_object(self):
        for mode in ("dialogue", "face_task"):
            with self.subTest(mode=mode):
                emitted, publisher = self.run_main(mode=mode)
                object_messages = self.messages(emitted, "object", live=True)
                self.assertEqual([item["frame_id"] for item in object_messages], [1, 2, 3])
                self.assertEqual(publisher._coordinates["object"].payload["tracks"][0]["label"], "cup")

    def test_object_only_cycles_do_not_revoke_the_face_channel(self):
        emitted, publisher = self.run_main(face_due=[True, False, False], object_active_frames={2, 3})
        self.assertEqual([item["frame_id"] for item in self.messages(emitted, "face", live=True)], [1])
        self.assertEqual(self.messages(emitted, "face", live=False), [])
        self.assertTrue(publisher._coordinates["face"].payload["tracks"])

    def test_each_object_cycle_publishes_current_empty_state_when_not_active(self):
        for object_present in (True, False):
            with self.subTest(static_detection_present=object_present):
                emitted, publisher = self.run_main(object_active_frames=set(), object_present=object_present)
                messages = self.messages(emitted, "object")
                self.assertEqual([item["frame_id"] for item in messages], [1, 2, 3])
                self.assertTrue(all(item["payload"]["tracks"] == [] for item in messages))
                self.assertEqual(publisher._coordinates["object"].payload["tracks"], [])

    def test_explicit_clear_only_clears_its_own_category(self):
        for cleared, other in (("face", "object"), ("object", "face")):
            with self.subTest(cleared=cleared):
                emitted, _ = self.run_main(frames=1, command={"action": "clear_tracking", "target": cleared})
                self.assertTrue(self.messages(emitted, cleared, live=False))
                self.assertEqual(self.messages(emitted, other, live=False), [])
                self.assertTrue(self.messages(emitted, other, live=True))

    def test_idle_selected_face_and_object_both_publish_each_cycle(self):
        emitted, _ = self.run_main()
        for kind in ("face", "object"):
            with self.subTest(kind=kind):
                messages = self.messages(emitted, kind, live=True)
                self.assertEqual([item["frame_id"] for item in messages], [1, 2, 3])
                self.assertTrue(all(item["expires_at_ms"] is not None for item in messages))

    def test_object_clear_alias_does_not_clear_face_channel(self):
        for action in ("clear_object_tracking", "cancel_object_tracking", "resume_object_attention"):
            with self.subTest(action=action):
                emitted, _ = self.run_main(frames=1, command={"action": action})
                self.assertTrue(self.messages(emitted, "object", live=False))
                self.assertEqual(self.messages(emitted, "face", live=False), [])
                self.assertTrue(self.messages(emitted, "face", live=True))


if __name__ == "__main__":
    unittest.main()
