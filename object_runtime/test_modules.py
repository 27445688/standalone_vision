from __future__ import annotations

import math
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np


STANDALONE_ROOT = Path(__file__).resolve().parent.parent
if str(STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(STANDALONE_ROOT))

from object_runtime.command_state import ObjectCommandState
from object_runtime.debug_renderer import HAND_CONNECTIONS, ObjectDebugRenderer
from object_runtime.detector import (
    OpenVocabularyTargetManager,
    ResidentObjectDetector,
    deduplicate_prompt_candidates,
    parse_ultralytics_detections,
    resolve_inference_device,
    resolve_grounding_prompts,
)
from gesture_runtime.fusion import GestureCommandStep, PointingConfirmation
from object_runtime.perception_builder import (
    bbox_payload,
    build_avoidance_event,
    build_gesture_event,
    build_gesture_perception,
    build_object_perception_event,
    build_pointing_event,
    build_target_track_payload,
    candidate_track_payload,
)
from object_runtime.target_selector import TargetSelector, transform_mask_polygon


def candidate(
    track_id: int,
    label: str = "cup",
    *,
    bbox: tuple[int, int, int, int] = (10, 10, 30, 30),
    confidence: float = 0.9,
    motion: float = 0.0,
    now: float = 10.0,
) -> dict:
    x1, y1, x2, y2 = bbox
    return {
        "class": label,
        "raw_class": label,
        "confidence": confidence,
        "stable_confidence": confidence,
        "bbox": bbox,
        "center": ((x1 + x2) // 2, (y1 + y2) // 2),
        "area": (x2 - x1) * (y2 - y1),
        "track_id": track_id,
        "fresh": True,
        "last_seen": now,
        "motion_offset": motion,
    }


class CommandStateTests(unittest.TestCase):
    def setUp(self) -> None:
        clock = patch("common.vision_protocol.now_ms", return_value=100)
        clock.start()
        self.addCleanup(clock.stop)
        self.state = ObjectCommandState(
            supported_classes={"cup", "bottle"},
            class_aliases={"杯子": "cup"},
            force_open_vocab=False,
            configured_target=None,
            auto_motion_default=False,
        )

    def test_routes_resident_open_vocab_pointing_and_clear(self) -> None:
        resident = self.state.apply(
            {
                "action": "track_object",
                "intent": "track_object",
                "query": "杯子",
                "request_id": "resident",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )
        self.assertTrue(resident.accepted)
        self.assertEqual(resident.mode, "named_target")
        self.assertEqual(self.state.requested_target_class, "cup")

        open_vocab = self.state.apply(
            {
                "action": "track_object",
                "intent": "track_object",
                "query": "red robot",
                "request_id": "open",
                "priority": 70,
                "issued_at_ms": 2,
            }
        )
        self.assertEqual(open_vocab.mode, "open_vocab")
        self.assertEqual(open_vocab.open_vocab_query, "red robot")

        pointing = self.state.apply(
            {
                "action": "track_object",
                "intent": "point_to_object",
                "query": "cup",
                "gesture_required": True,
                "request_id": "point",
                "priority": 70,
                "issued_at_ms": 3,
            }
        )
        self.assertEqual(pointing.mode, "pointing")
        self.assertTrue(self.state.pointing_mode)
        self.assertEqual(self.state.requested_target_class, "cup")
        self.assertIsNone(self.state.requested_model_query)

        cleared = self.state.apply(
            {
                "action": "clear_tracking",
                "request_id": "clear",
                "priority": 70,
                "issued_at_ms": 4,
            }
        )
        self.assertTrue(cleared.reset_tracking)
        self.assertEqual(self.state.mode, "idle")

        restored = self.state.apply(
            {
                "action": "resume_object_tracking",
                "target": "object",
                "request_id": "restore",
                "priority": 70,
                "issued_at_ms": 5,
            }
        )
        self.assertTrue(restored.accepted)
        self.assertTrue(restored.status_fields["restored"])
        self.assertEqual(self.state.mode, "idle")

    def test_rejects_lower_priority_without_mutating_target(self) -> None:
        self.state.apply(
            {
                "action": "track_object",
                "query": "cup",
                "request_id": "manual",
                "priority": 90,
                "issued_at_ms": 10,
            }
        )
        rejected = self.state.apply(
            {
                "action": "track_object",
                "query": "bottle",
                "request_id": "asr",
                "priority": 70,
                "issued_at_ms": 11,
            }
        )
        self.assertFalse(rejected.accepted)
        self.assertEqual(self.state.requested_target_class, "cup")


class DetectorTests(unittest.TestCase):
    def test_inference_device_prefers_cuda_and_falls_back_to_cpu(self) -> None:
        self.assertEqual(resolve_inference_device("auto", True), "cuda:0")
        self.assertEqual(resolve_inference_device("auto", False), "cpu")
        self.assertEqual(resolve_inference_device("cuda:0", False), "cpu")
        self.assertEqual(resolve_inference_device("cpu", True), "cpu")

    def test_chinese_open_vocab_query_expands_to_model_prompts(self) -> None:
        expansions = {
            "耳机": ["airpods case", "earbud charging case", "headphones"],
            "无线耳机": ["airpods case", "wireless earbuds"],
        }
        self.assertEqual(
            resolve_grounding_prompts("看手里拿着的耳机", expansions),
            ("airpods case", "earbud charging case", "headphones"),
        )
        self.assertEqual(
            resolve_grounding_prompts("手里的无线耳机", expansions),
            ("airpods case", "wireless earbuds"),
        )
        self.assertEqual(
            resolve_grounding_prompts("red robot", expansions),
            ("red robot",),
        )

    def test_overlapping_prompt_boxes_are_one_candidate(self) -> None:
        airpods = candidate(
            900001,
            "airpods case",
            bbox=(10, 10, 50, 50),
            confidence=0.8,
        )
        charging_case = candidate(
            900001,
            "earbud charging case",
            bbox=(11, 11, 51, 51),
            confidence=0.6,
        )
        headphones = candidate(
            900001,
            "headphones",
            bbox=(60, 10, 90, 40),
            confidence=0.7,
        )
        merged = deduplicate_prompt_candidates(
            [charging_case, headphones, airpods],
            0.65,
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["class"], "airpods case")
        self.assertEqual(
            merged[0]["grounded_labels"],
            ["airpods case", "earbud charging case"],
        )

    def test_open_vocab_manager_keeps_query_and_actual_grounded_label(self) -> None:
        box = SimpleNamespace(
            conf=np.array([0.8]),
            xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
            cls=np.array([0]),
            id=None,
        )

        class FakeModel:
            def __init__(self) -> None:
                self.prompts = []

            def get_text_pe(self, prompts):
                self.prompts = list(prompts)
                return np.zeros((len(prompts), 2), dtype=np.float32)

            def set_classes(self, prompts, embeddings):
                self.prompts = list(prompts)

            def predict(self, *_args, **_kwargs):
                return [
                    SimpleNamespace(
                        names={0: "airpods case"},
                        boxes=[box],
                        masks=None,
                    )
                ]

        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "text_model_path": "model/mobileclip2_b.ts",
                "candidate_confirm_frames": 1,
                "candidate_score_margin": 0.0,
                "prompt_expansions": {
                    "耳机": ["airpods case", "earbud charging case"]
                },
            },
            (100, 100),
        )
        manager.model = FakeModel()
        manager.tracker_factory = None
        manager.set_query("手里拿着的耳机")
        selected = manager._relocalize(
            np.zeros((100, 100, 3), dtype=np.uint8),
            1,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(manager.model.prompts, ["airpods case", "earbud charging case"])
        self.assertEqual(selected["query"], "手里拿着的耳机")
        self.assertEqual(selected["grounded_label"], "airpods case")
        self.assertEqual(
            manager.last_diagnostics["grounding_prompts"],
            ["airpods case", "earbud charging case"],
        )

    def test_parse_ultralytics_clips_box_and_preserves_mask(self) -> None:
        box = SimpleNamespace(
            conf=np.array([0.8]),
            xyxy=np.array([[-10.0, 5.0, 120.0, 95.0]]),
            cls=np.array([0]),
            id=np.array([12]),
        )
        result = SimpleNamespace(
            names={0: "cup"},
            boxes=[box],
            masks=SimpleNamespace(
                xy=[np.array([[5.0, 5.0], [95.0, 5.0], [95.0, 90.0]])]
            ),
        )
        parsed = parse_ultralytics_detections(
            result,
            "unknown",
            "yoloe",
            (100, 80),
        )
        self.assertEqual(parsed[0]["bbox"], (0, 5, 100, 80))
        self.assertEqual(parsed[0]["track_id"], 12)
        self.assertEqual(parsed[0]["mask_source"], "segmentation")

    def test_resident_detector_builds_cache_and_motion(self) -> None:
        boxes = [
            SimpleNamespace(
                conf=np.array([0.9]),
                xyxy=np.array([[10.0, 10.0, 30.0, 30.0]]),
                cls=np.array([0]),
                id=np.array([7]),
            )
        ]

        class FakeModel:
            def track(self, *_args, **_kwargs):
                return [SimpleNamespace(names={0: "cup"}, boxes=boxes)]

        detector = ResidentObjectDetector(
            FakeModel(),
            {
                "image_size": 640,
                "max_detections": 10,
                "motion_window_frames": 3,
                "motion_jitter_deadzone": 0.0,
            },
            {"cup"},
        )
        cache: dict[str, dict] = {}
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        display, tracked = detector.detect(
            frame,
            frame_index=1,
            now=1.0,
            track_cache=cache,
        )
        self.assertEqual(len(display), 1)
        self.assertEqual(len(tracked), 1)
        self.assertIn("id:7", cache)

    def test_resident_cuda_inference_failure_retries_once_on_cpu(self) -> None:
        boxes = [
            SimpleNamespace(
                conf=np.array([0.9]),
                xyxy=np.array([[10.0, 10.0, 30.0, 30.0]]),
                cls=np.array([0]),
                id=np.array([7]),
            )
        ]

        class FakeModel:
            def __init__(self) -> None:
                self.devices: list[str] = []

            def to(self, device):
                self.devices.append(str(device))

            def track(self, *_args, **kwargs):
                self.devices.append(str(kwargs["device"]))
                if kwargs["device"] == "cuda:0":
                    raise RuntimeError("CUDA out of memory")
                return [SimpleNamespace(names={0: "cup"}, boxes=boxes)]

        model = FakeModel()
        detector = ResidentObjectDetector(
            model,
            {"image_size": 640, "max_detections": 10},
            {"cup"},
            "cuda:0",
        )
        _display, tracked = detector.detect(
            np.zeros((100, 100, 3), dtype=np.uint8),
            frame_index=1,
            now=1.0,
            track_cache={},
        )
        self.assertEqual(detector.device, "cpu")
        self.assertEqual(model.devices, ["cuda:0", "cpu", "cpu"])
        self.assertEqual(len(tracked), 1)

    def test_yoloe_cuda_inference_failure_retries_once_on_cpu(self) -> None:
        box = SimpleNamespace(
            conf=np.array([0.8]),
            xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
            cls=np.array([0]),
            id=None,
        )

        class FakeModel:
            def __init__(self) -> None:
                self.devices: list[str] = []

            def get_text_pe(self, prompts):
                return np.zeros((len(prompts), 2), dtype=np.float32)

            def set_classes(self, prompts, embeddings):
                pass

            def to(self, device):
                self.devices.append(str(device))

            def predict(self, *_args, **kwargs):
                self.devices.append(str(kwargs["device"]))
                if kwargs["device"] == "cuda:0":
                    raise RuntimeError("CUDA provider failed")
                return [SimpleNamespace(names={0: "cup"}, boxes=[box], masks=None)]

        model = FakeModel()
        manager = OpenVocabularyTargetManager(
            {
                "enabled": True,
                "text_model_path": "model/mobileclip2_b.ts",
                "candidate_confirm_frames": 1,
                "candidate_score_margin": 0.0,
            },
            (100, 100),
            "cuda:0",
        )
        manager.model = model
        manager.tracker_factory = None
        manager.set_query("cup")
        selected = manager._relocalize(
            np.zeros((100, 100, 3), dtype=np.uint8),
            1,
        )
        self.assertIsNotNone(selected)
        self.assertEqual(manager.device, "cpu")
        self.assertEqual(model.devices, ["cuda:0", "cpu", "cpu"])


class TargetSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.selector = TargetSelector(
            {
                "confidence": 0.3,
                "continuation_confidence": 0.1,
                "track_hold_s": 1.0,
                "motion_threshold": 0.03,
                "auto_release_threshold": 0.01,
                "auto_release_s": 1.0,
                "auto_switch_confirm_frames": 2,
            }
        )

    def test_named_target_acquires_and_holds_same_track(self) -> None:
        cup = candidate(4, now=10.0)
        acquired = self.selector.select(
            current_detections=[cup],
            track_cache={"id:4": cup},
            frame_size=(100, 100),
            now=10.0,
            minimum_area=1.0,
            requested_target_class="cup",
            requested_model_query=None,
            pointing_mode=False,
            auto_motion_enabled=False,
            open_candidate=None,
            pointing_candidate=None,
        )
        self.assertEqual(acquired.target["track_id"], 4)
        self.selector.record_output(acquired.target)

        held = self.selector.select(
            current_detections=[],
            track_cache={"id:4": cup},
            frame_size=(100, 100),
            now=10.5,
            minimum_area=1.0,
            requested_target_class="cup",
            requested_model_query=None,
            pointing_mode=False,
            auto_motion_enabled=False,
            open_candidate=None,
            pointing_candidate=None,
        )
        self.assertFalse(held.target["fresh"])

    def test_pointing_target_overrides_existing_target(self) -> None:
        old = candidate(1, label="bottle")
        pointed = candidate(2, label="cup")
        self.selector.active_track_id = 1
        self.selector.active_target_source = "named"
        result = self.selector.select(
            current_detections=[old, pointed],
            track_cache={"id:1": old, "id:2": pointed},
            frame_size=(100, 100),
            now=10.0,
            minimum_area=1.0,
            requested_target_class=None,
            requested_model_query="cup",
            pointing_mode=True,
            auto_motion_enabled=False,
            open_candidate=pointed,
            pointing_candidate=pointed,
        )
        self.assertEqual(result.target["track_id"], 2)
        self.assertEqual(self.selector.active_target_source, "pointing")

    def test_mask_transform_tracks_bbox_affine(self) -> None:
        transformed = transform_mask_polygon(
            [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0)],
            (0, 0, 40, 40),
            (20, 10, 100, 90),
            (120, 100),
        )
        self.assertEqual(transformed[0], (40.0, 30.0))


class PerceptionBuilderTests(unittest.TestCase):
    def test_track_payload_preserves_existing_protocol_fields(self) -> None:
        payload = candidate_track_payload(
            candidate(3, bbox=(10, 20, 50, 80)),
            100,
            100,
        )
        self.assertEqual(payload["bbox_norm"], [0.1, 0.2, 0.5, 0.8])
        self.assertEqual(payload["center_norm"], {"x": 0.3, "y": 0.5})
        self.assertEqual(payload["state"], "tracking")
        self.assertEqual(payload["area_ratio"], 0.24)
        self.assertTrue(payload["fresh"])
        self.assertEqual(payload["error_x_norm"], -0.2)
        self.assertEqual(payload["error_y_norm"], 0.0)
        self.assertEqual(payload["width_ratio"], 0.4)
        self.assertEqual(payload["height_ratio"], 0.6)

        held = candidate(4, bbox=(10, 20, 50, 80))
        held["fresh"] = False
        held_payload = candidate_track_payload(held, 100, 100)
        self.assertFalse(held_payload["fresh"])
        self.assertEqual(held_payload["state"], "hold")

    def test_avoidance_selects_largest_nonexcluded_candidate(self) -> None:
        person = candidate(1, "person", bbox=(0, 0, 100, 100))
        cup = candidate(2, "cup", bbox=(0, 0, 80, 80))
        event, selected, bbox = build_avoidance_event(
            [person, cup],
            100,
            100,
            {"person"},
            0.5,
        )
        self.assertTrue(event["detected"])
        self.assertEqual(event["current_area_ratio"], 0.64)
        self.assertIs(selected, cup)
        self.assertEqual(bbox["area_ratio"], 0.64)
        self.assertEqual(bbox_payload((-10, 0, 120, 80), 100, 100)["area_ratio"], 0.8)
        below, selected, _ = build_avoidance_event(
            [candidate(3, "cup", bbox=(0, 0, 20, 20))],
            100,
            100,
            set(),
            0.5,
        )
        self.assertFalse(below["detected"])
        self.assertEqual(below["current_area_ratio"], 0.04)
        self.assertIsNone(selected)

    @staticmethod
    def _gesture() -> dict:
        return {
            "name": "Pointing_Up",
            "score": 0.91,
            "handedness": "right",
            "handedness_score": 0.88,
            "landmarks": [
                {
                    "x": 0.1 + (index % 5) * 0.1,
                    "y": 0.1 + (index // 5) * 0.1,
                    "z": 0.0,
                }
                for index in range(21)
            ],
        }

    def test_builds_gesture_start_and_stop_perception(self) -> None:
        gesture = self._gesture()
        start_step = GestureCommandStep(
            state="start",
            finger="index",
            due=True,
            actionable=True,
            blocked_until_release=False,
        )
        event = build_gesture_event(
            gesture,
            gesture_name="Pointing_Up",
            gesture_score=0.91,
            command="CROSS_EYES",
            detector_active=True,
            detector_finger="index",
            lifecycle_step=start_step,
            suppressed_by_pointing=False,
            pointing_pose_valid=True,
            pointing_ray={"direction": {"x": 1.0, "y": 0.0}},
            frame_size=(640, 480),
        )
        expected_length = round((0.3 * 639.0) / math.hypot(639.0, 479.0), 6)
        self.assertEqual(event["state"], "start")
        self.assertTrue(event["actionable"])
        self.assertFalse(event["suppressed_by_pointing"])
        self.assertTrue(event["pointing_pose_valid"])
        self.assertEqual(event["active_finger_length_ratio"], expected_length)

        perception = build_gesture_perception(
            "reb_object",
            17,
            gesture,
            event,
            "CROSS_EYES",
            0.86,
            "req_gesture",
        )
        self.assertEqual(perception["kind"], "gesture")
        self.assertEqual(perception["state"], "start")
        self.assertEqual(perception["tracks"][0]["track_id"], "hand:reb_object:right")
        self.assertEqual(perception["tracks"][0]["request_id"], "req_gesture")
        self.assertEqual(perception["tracks"][0]["bbox_norm"], [0.08, 0.08, 0.52, 0.52])

        stop_event = build_gesture_event(
            gesture,
            gesture_name="Pointing_Up",
            gesture_score=0.91,
            command="CROSS_EYES",
            detector_active=False,
            detector_finger=None,
            lifecycle_step=GestureCommandStep(
                state="stop",
                finger="index",
                due=True,
                actionable=False,
                blocked_until_release=False,
                stop_reason="gesture_released",
            ),
            suppressed_by_pointing=False,
            pointing_pose_valid=False,
            pointing_ray=None,
            frame_size=(640, 480),
        )
        stopped = build_gesture_perception(
            "reb_object",
            18,
            gesture,
            stop_event,
            "CROSS_EYES",
            0.0,
            "req_gesture",
        )
        self.assertEqual(stopped["state"], "stop")
        self.assertEqual(stopped["tracks"], [])
        self.assertNotIn("target", stopped)

    def test_builds_pointing_target_and_both_object_event_branches(self) -> None:
        pointed = candidate(12, bbox=(40, 20, 80, 90), confidence=0.87)
        pointed.update(
            {
                "query_match_score": 0.76,
                "ray_score": 0.81,
                "source": "yoloe",
            }
        )
        pointing = build_pointing_event(
            requested=True,
            requested_query="杯子",
            requested_target_class=None,
            requested_model_query="cup",
            confirm_frames=3,
            required_frames=3,
            pose_valid=True,
            ray={"direction": {"x": 1.0, "y": 0.0}},
            candidate=pointed,
        )
        self.assertEqual(
            {
                key: pointing[key]
                for key in ("confirmed", "track_id", "label", "ray_score", "match_score")
            },
            {
                "confirmed": True,
                "track_id": 12,
                "label": "cup",
                "ray_score": 0.81,
                "match_score": 0.76,
            },
        )

        target = build_target_track_payload(
            pointed,
            100,
            100,
            request_id="req_point",
            requested_query="杯子",
            requested_target_class=None,
            requested_model_query="cup",
            pointing_mode=True,
            pointing_candidate=pointed,
        )
        self.assertEqual(target["request_id"], "req_point")
        self.assertEqual(target["query"], "杯子")
        self.assertEqual(target["model_prompt"], "cup")
        self.assertTrue(target["pointing_confirmed"])
        self.assertEqual(target["match_score"], 0.76)
        self.assertEqual(target["ray_score"], 0.81)

        gesture = {"state": "idle", "actionable": False}
        avoidance = {"detected": False, "current_area_ratio": 0.2, "threshold": 0.7}
        tracking = build_object_perception_event(
            camera_id="reb_object",
            frame_id=21,
            tracks=[target],
            target=target,
            state="tracking",
            query="杯子",
            model_prompt="cup",
            gesture=gesture,
            pointing=pointing,
            avoidance=avoidance,
            captured_at_ms=1_000,
            ttl_ms=500,
        )
        self.assertEqual(tracking["type"], "vision.perception")
        self.assertEqual(tracking["kind"], "object")
        self.assertEqual(tracking["target"]["request_id"], "req_point")
        self.assertEqual(tracking["ttl_ms"], 500)
        self.assertEqual(tracking["expires_at_ms"], 1_500)
        self.assertNotIn("model_error", tracking)

        locating = build_object_perception_event(
            camera_id="reb_object",
            frame_id=22,
            tracks=[],
            target=None,
            state="locating",
            query="杯子",
            model_prompt="cup",
            gesture=gesture,
            pointing={**pointing, "confirmed": False},
            avoidance=avoidance,
            model_error="model unavailable",
        )
        self.assertEqual(locating["state"], "locating")
        self.assertEqual(locating["tracks"], [])
        self.assertNotIn("target", locating)
        self.assertEqual(locating["model_error"], "model unavailable")

    def test_pointing_confirmation_selector_and_builder_compose(self) -> None:
        pointed = candidate(4, bbox=(20, 20, 60, 60), confidence=0.9)
        pointed["ray_score"] = 0.8
        confirmation = PointingConfirmation(3, 0.42)
        for _ in range(2):
            self.assertFalse(confirmation.update(pointed["track_id"], pointed["ray_score"]))
        self.assertTrue(confirmation.update(pointed["track_id"], pointed["ray_score"]))

        selector = TargetSelector({"confidence": 0.3})
        selection = selector.select(
            current_detections=[pointed],
            track_cache={"id:4": pointed},
            frame_size=(100, 100),
            now=10.0,
            minimum_area=1.0,
            requested_target_class=None,
            requested_model_query="cup",
            pointing_mode=True,
            auto_motion_enabled=False,
            open_candidate=pointed,
            pointing_candidate=pointed,
        )
        target = build_target_track_payload(
            selection.target,
            100,
            100,
            request_id="req_composed",
            requested_query="杯子",
            requested_target_class=None,
            requested_model_query="cup",
            pointing_mode=True,
            pointing_candidate=pointed,
        )
        self.assertTrue(target["pointing_confirmed"])
        self.assertEqual(target["request_id"], "req_composed")


class DebugRendererTests(unittest.TestCase):
    def test_renderer_keeps_full_hand_skeleton(self) -> None:
        class FakeCV2:
            FONT_HERSHEY_SIMPLEX = 0

            def __init__(self) -> None:
                self.lines = 0
                self.circles = 0

            def line(self, *_args, **_kwargs) -> None:
                self.lines += 1

            def circle(self, *_args, **_kwargs) -> None:
                self.circles += 1

            def rectangle(self, *_args, **_kwargs) -> None:
                pass

            def putText(self, *_args, **_kwargs) -> None:
                pass

        fake = FakeCV2()
        renderer = ObjectDebugRenderer(fake)
        landmarks = [
            {"x": index / 21.0, "y": index / 21.0, "z": 0.0}
            for index in range(21)
        ]
        renderer.render(
            np.zeros((100, 100, 3), dtype=np.uint8),
            detections=[],
            target=None,
            active_track_id=None,
            avoidance_candidate=None,
            avoidance_bbox=None,
            gesture={"landmarks": landmarks, "fingertips": []},
            pointing_ray=None,
            gesture_name="pointing",
            gesture_score=0.9,
            action="",
        )
        self.assertEqual(fake.lines, len(HAND_CONNECTIONS))
        self.assertEqual(fake.circles, 21)

    def test_renderer_stops_confirmed_ray_at_endpoint(self) -> None:
        class FakeCV2:
            FONT_HERSHEY_SIMPLEX = 0

            def __init__(self) -> None:
                self.line_segments = []

            def line(self, _frame, start, end, *_args) -> None:
                self.line_segments.append((start, end))

            def circle(self, *_args) -> None:
                pass

            def rectangle(self, *_args) -> None:
                pass

            def putText(self, *_args) -> None:
                pass

        fake = FakeCV2()
        ObjectDebugRenderer(fake).render(
            np.zeros((100, 200, 3), dtype=np.uint8),
            detections=[],
            target=None,
            active_track_id=None,
            avoidance_candidate=None,
            avoidance_bbox=None,
            gesture={"landmarks": [], "fingertips": []},
            pointing_ray={
                "origin": {"x": 0.25, "y": 0.5},
                "direction": {"x": 1.0, "y": 0.0},
                "tip_px": {"x": 50, "y": 50},
                "end_px": {"x": 120, "y": 50},
                "terminated": True,
            },
            gesture_name="pointing",
            gesture_score=0.9,
            action="",
        )
        self.assertEqual(fake.line_segments[-1], ((50, 50), (120, 50)))


if __name__ == "__main__":
    unittest.main()
