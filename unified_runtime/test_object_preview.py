"""All detector boxes are visible; only a sending track is purple."""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from ultralytics.engine.results import Results
from ultralytics.trackers.track import on_predict_postprocess_end

from common.frame_packet import FramePacket
from common.vision_protocol import make_perception_event
from gesture_runtime.fusion import GestureCommandStep
from unified_runtime.face_engine import FaceEngineResult
from unified_runtime.gesture_pipeline import GestureFrame, SharedGesturePipeline
from unified_runtime.object_engine import ObjectEngine
from unified_runtime.output_projection import compact_object
from unified_runtime.renderer import UnifiedRenderer
from unified_runtime import main as entrypoint


ROOT = Path(__file__).resolve().parents[1]


class _Tracker:
    def __init__(self, model):
        self.model = model

    def update(self, _boxes, _image, **kwargs):
        if self.model.track_first and self.model.rows:
            x1, y1, x2, y2, confidence, class_id = self.model.rows[0]
            return np.array([[x1, y1, x2, y2, 7, confidence, class_id, 0]], np.float32)
        return np.empty((0, 8), np.float32)


class _Model:
    def __init__(self, *_args, **_kwargs):
        catalog = json.loads((ROOT / "object_runtime/datasets/coco80.json").read_text(encoding="utf-8"))
        self.names = {item["id"]: item["name"] for item in catalog["classes"]}
        indices = {name: index for index, name in self.names.items()}
        self.rows = [[10, 10, 30, 30, .9, indices["cup"]],
                     [50, 10, 80, 40, .18, indices["chair"]],
                     [30, 55, 45, 90, .20, indices["bottle"]]]
        self.track_first = True
        self.calls = 0
        # Start with tracking already registered: the preview hook must run
        # BEFORE this real Ultralytics callback replaces results with a subset.
        self.callbacks = {"on_predict_postprocess_end": [
            lambda predictor: on_predict_postprocess_end(predictor, persist=True),
        ]}

    def add_callback(self, event, callback):
        self.callbacks.setdefault(event, []).append(callback)

    def to(self, _device):
        return self

    def track(self, frame, **_kwargs):
        self.calls += 1
        boxes = torch.tensor(self.rows, dtype=torch.float32).reshape(-1, 6)
        predictor = SimpleNamespace(
            args=SimpleNamespace(task="detect"), dataset=SimpleNamespace(mode="image"),
            results=[Results(frame, path="offline.jpg", names=self.names, boxes=boxes)],
            trackers=[_Tracker(self)], save_dir=Path("."),
        )
        for callback in self.callbacks["on_predict_postprocess_end"]:
            callback(predictor)
        return predictor.results


def make_engine():
    config = json.loads((ROOT / "object_runtime/config.json").read_text(encoding="utf-8"))
    config["model"]["device"] = "cpu"
    config["tracking"]["target_candidate_confirm_frames"] = 1
    with patch("ultralytics.YOLO", _Model):
        engine = ObjectEngine(config, runtime_root=ROOT / "object_runtime",
                              avoidance_config={}, disable_open_vocab=True)
    engine.apply_command({"action": "track_object", "target": "object", "query": "cup",
                          "source": "manual", "priority": 90, "request_id": "preview"})
    return engine


def gesture():
    return GestureFrame({}, {}, GestureCommandStep(None, None, False, False, False), None, False, True)


class _Cv2:
    def __init__(self):
        self.rectangles = []

    def rectangle(self, frame, start, end, color, thickness):
        self.rectangles.append((start, end, color, thickness))


class ObjectPreviewTests(unittest.TestCase):
    def test_real_tracking_callback_cannot_discard_preview_detections(self):
        engine = make_engine()
        result = engine.process(FramePacket("audit", 1, 1000, np.zeros((100, 100, 3), np.uint8)), gesture())
        self.assertEqual(engine.model.calls, 1)
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(len(result.detections), 1)
        self.assertEqual(len(result.preview_tracks), 3)
        self.assertEqual({p["label"] for p in result.preview_tracks}, {"cup", "chair", "bottle"})
        self.assertEqual(sum(p["track_id"] is None for p in result.preview_tracks), 2)
        self.assertEqual(len(compact_object(result.perception)["tracks"]), 1)
        cv2 = _Cv2()
        captions = []
        with (patch("unified_runtime.renderer.draw_text", side_effect=lambda f, text, *_: captions.append(text) or f),
              patch("unified_runtime.renderer.render_hand_debug")):
            UnifiedRenderer(cv2).render(np.zeros((200, 200, 3), np.uint8), face_tracks=[],
                object_tracks=result.preview_tracks, selected_object_track_id=result.target["track_id"],
                entities=[], gesture=gesture())
        self.assertEqual([r[2] for r in cv2.rectangles], [(40, 220, 80), (40, 220, 80), (255, 0, 255)])
        self.assertEqual(cv2.rectangles[-1][:2], ((20, 20), (60, 60)))
        self.assertEqual(captions, ["chair", "bottle", "SENDING object id=7 cup"])

    def test_no_confirmed_ids_still_shows_every_detection(self):
        engine = make_engine()
        engine.model.track_first = False
        result = engine.process(FramePacket("audit", 1, 1000, np.zeros((100, 100, 3), np.uint8)), gesture())
        self.assertEqual(len(result.preview_tracks), 3)
        self.assertTrue(all(t["track_id"] is None for t in result.preview_tracks))
        self.assertEqual(result.tracks, [])
        self.assertIsNone(result.target)

    def test_empty_next_frame_clears_all_preview_boxes(self):
        engine = make_engine()
        frame = np.zeros((100, 100, 3), np.uint8)
        self.assertEqual(len(engine.process(FramePacket("audit", 1, 1000, frame), gesture()).preview_tracks), 3)
        engine.model.rows = []
        result = engine.process(FramePacket("audit", 2, 1100, frame), gesture())
        self.assertEqual(result.preview_tracks, [])
        self.assertEqual(engine.model.calls, 2)

    def test_original_ray_is_forwarded_without_nearest_object_clipping(self):
        source = {"origin": {"x": .8, "y": .5}, "direction": {"x": -1, "y": 0},
                  "tip_px": {"x": 80, "y": 50}}
        hand = SimpleNamespace(hand_track_id=1, detected=True, raw={}, pointing_ray=source)
        with (patch("unified_runtime.renderer.draw_text", side_effect=lambda f, *_: f),
              patch("unified_runtime.renderer.render_hand_debug") as draw_hand):
            UnifiedRenderer(_Cv2()).render(np.zeros((100, 100, 3), np.uint8), face_tracks=[],
                object_tracks=[{"track_id": 1, "label": "cup", "bbox_norm": [.4, .2, .6, .8]}],
                entities=[], gesture=SimpleNamespace(hands=[hand]))
        self.assertIs(draw_hand.call_args.args[3], source)
        self.assertNotIn("end_px", source)

    def test_actual_main_sends_full_preview_list_to_renderer(self):
        object_engine = make_engine()
        face_engine = MagicMock()
        face_engine.pointing_required = False
        face_engine.registration = None
        now = int(time.time() * 1000)
        face_engine.process.return_value = FaceEngineResult(
            make_perception_event("face", tracks=[], captured_at_ms=now, expires_at_ms=now+500),
            [], None, [], [],
        )
        frame = np.zeros((100, 100, 3), np.uint8)
        capture = MagicMock(last_frame_sequence=1, last_frame_received_at_ms=now)
        capture.read.return_value = (True, frame)
        capture.metrics_snapshot.return_value = {"source_fps": 15}
        publisher = MagicMock()
        renderer = MagicMock()
        renderer.render.return_value = frame
        preview = MagicMock(enabled=True)
        preview.show.return_value = -1
        expression = MagicMock()
        expression.observe.return_value = None
        subscriber = MagicMock()
        scheduler = MagicMock()
        scheduler.plan.return_value = frozenset({"face", "object", "gesture"})

        # Inject a real normalized command through the queue passed by main,
        # so ObjectAttention also enters sending mode.
        def make_subscriber(*args, **kwargs):
            subscriber.start.side_effect = lambda: kwargs["command_queue"].put_nowait({
                "action": "track_object", "target": "object", "query": "cup", "source": "manual",
                "priority": 90, "request_id": "main_preview", "received_at_ms": now,
            })
            return subscriber

        with (patch.object(entrypoint, "ObjectEngine", return_value=object_engine),
              patch.object(entrypoint, "FaceEngine", return_value=face_engine),
              patch.object(entrypoint, "SharedGesturePipeline", return_value=SharedGesturePipeline({}, model_root=ROOT, disabled=True)),
              patch.object(entrypoint, "FaceExpressionRuntime", return_value=expression),
              patch.object(entrypoint, "FaceRegistrationHttpApi"),
              patch.object(entrypoint, "RoomCommandSubscriber", side_effect=make_subscriber),
              patch.object(entrypoint, "RoomEventPublisher", return_value=publisher),
              patch.object(entrypoint, "LiveKitVideoSource", return_value=capture),
              patch.object(entrypoint, "UnifiedRenderer", return_value=renderer),
              patch.object(entrypoint, "StreamPreview", return_value=preview),
              patch.object(entrypoint, "GlobalInferenceScheduler", return_value=scheduler),
              patch.object(entrypoint.signal, "signal")):
            entrypoint.main(["--max-frames", "1"])
        displayed = renderer.render.call_args.kwargs["object_tracks"]
        self.assertEqual(len(displayed), 3)
        self.assertEqual(renderer.render.call_args.kwargs["selected_object_track_id"], 7)
        sent_objects = [c.args[0] for c in publisher.publish_coordinates.call_args_list if c.args[0]["kind"] == "object"]
        self.assertEqual(len(sent_objects), 2)
        self.assertEqual(sent_objects[0]["tracks"], [])
        self.assertEqual(len(sent_objects[-1]["tracks"]), 1)


if __name__ == "__main__":
    unittest.main()
