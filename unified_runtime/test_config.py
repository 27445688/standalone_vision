from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class UnifiedRuntimeConfigTests(unittest.TestCase):
    def test_runtime_preserves_publisher_frame_resolution(self) -> None:
        config = json.loads(
            (ROOT / "unified_runtime" / "config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(config["camera"]["id"], "reb_vision")
        self.assertNotIn("width", config["camera"])
        self.assertNotIn("height", config["camera"])

        main = (ROOT / "unified_runtime" / "main.py").read_text(encoding="utf-8")
        self.assertIn("LiveKitVideoSource(", main)
        self.assertEqual(config["camera"]["transport"], "livekit")
        self.assertEqual(config["camera"]["url"], "ws://192.168.1.13:7880")
        self.assertEqual(config["camera"]["room"], "robot-test")
        self.assertEqual(config["camera"]["source_identity"], "camera-a")
        self.assertIn("SharedFrameCache(packet, cv2)", main)
        self.assertIn("packet.width", main)
        self.assertIn("packet.height", main)

    def test_publisher_is_the_only_resolution_owner(self) -> None:
        sender = (
            ROOT / "deployment" / "windows_camera_sender.env.bat"
        ).read_text(encoding="utf-8")
        self.assertIn('set "WIDTH=1920"', sender)
        self.assertIn('set "HEIGHT=1080"', sender)
        self.assertIn('set "FPS=30"', sender)
        self.assertIn('set "LIVEKIT_MAX_BITRATE=20"', sender)
        self.assertIn('set "CAPTURE_MODE=ffmpeg_mjpeg"', sender)
        self.assertIn('set "FFMPEG_RTBUFSIZE=8M"', sender)
        self.assertIn('set "VISION_WIDTH=%WIDTH%"', sender)
        self.assertIn('set "VISION_HEIGHT=%HEIGHT%"', sender)

        from scripts.camera_launch import camera_command
        args = camera_command({"VISION_WIDTH": "800", "VISION_HEIGHT": "600",
                               "LIVEKIT_URL": "ws://livekit.example:7880",
                               "LIVEKIT_ROOM": "test-room"})
        self.assertEqual(args[args.index("--width") + 1], "800")
        self.assertEqual(args[args.index("--height") + 1], "600")
        self.assertEqual(args[args.index("--url") + 1], "ws://livekit.example:7880")
        self.assertEqual(args[args.index("--room") + 1], "test-room")

    def test_shared_frame_pipeline_has_one_camera_source_and_one_gesture_engine(self) -> None:
        config = json.loads(
            (ROOT / "unified_runtime" / "config.json").read_text(encoding="utf-8")
        )
        self.assertIs(config["preview"]["show_gesture_label"], False)
        attention = config["face_attention"]
        from unified_runtime.face_attention import FaceAttentionSelector
        selector = FaceAttentionSelector(attention)
        selected = selector.select({"tracks": [
            {"track_id": 1, "confidence": .99, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
            {"track_id": 2, "confidence": .5, "bbox": {"x1": 20, "y1": 0, "x2": 40, "y2": 20}},
        ]}, at_ms=1000)
        self.assertEqual(selected.track["track_id"], 2)
        object_attention = config["object_attention"]
        self.assertTrue(object_attention["enabled"])
        self.assertTrue(object_attention["motion_attention"]["enabled"])
        self.assertEqual(
            object_attention["ambient_excluded_labels"],
            ["person", "hand"],
        )
        registration_api = config["face_registration_api"]
        self.assertTrue(registration_api["enabled"])
        self.assertEqual(registration_api["host"], "0.0.0.0")
        self.assertEqual(registration_api["port"], 8766)

        main = (ROOT / "unified_runtime" / "main.py").read_text(encoding="utf-8")
        self.assertEqual(main.count("LiveKitVideoSource("), 1)
        self.assertEqual(main.count("SharedGesturePipeline("), 1)
        self.assertEqual(main.count("RoomEventPublisher("), 1)
        self.assertIn("FramePacket(", main)
        self.assertIn("SharedFrameCache(", main)
        self.assertIn("FaceAttentionSelector(", main)
        self.assertIn("FaceExpressionRuntime(", main)
        self.assertIn("ObjectAttentionSelector(", main)
        self.assertIn("FaceRegistrationHttpApi(", main)
        self.assertIn("face_registration_api.record_events(face_result.management)", main)
        self.assertIn("face_registration=face_registration_api.display_status()", main)
        self.assertIn("face_attention.select(", main)
        self.assertIn("object_attention.select(", main)
        self.assertIn("selected_face_expression=latest_selected_face_expression", main)
        expression = config["face_expression"]
        self.assertTrue(expression["enabled"])
        self.assertEqual(expression["model_path"], "face_runtime/model/emotieff/enet_b2_7.onnx")
        self.assertEqual(
            expression["providers"],
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(expression["max_fps"], 5.0)
        self.assertEqual(expression["cpu_max_fps"], 2.0)
        self.assertEqual(expression["ema_alpha"], 0.65)
        self.assertEqual(expression["initial_confirm_frames"], 2)
        self.assertEqual(expression["switch_confirm_frames"], 2)
        self.assertEqual(expression["minimum_hold_ms"], 400)
        self.assertIn("compact_object(", main)
        self.assertIn("object_decision.track", main)
        self.assertTrue(config["object_attention"]["person_motion_enabled"])
        self.assertTrue(
            config["processing"]["face_person_roi"][
                "defer_full_analysis_fallback"
            ]
        )
        self.assertEqual(
            config["processing"]["scheduling"]["max_stages_per_frame"],
            1,
        )
        self.assertLess(
            main.index("object_attention.select("),
            main.index('inference_scheduler.mark("object"'),
        )
        self.assertLess(
            main.index("fusion_result = fusion.update("),
            main.index('inference_scheduler.mark("face"'),
        )
        # Engine routing and gesture TTL are covered by behavioral integration
        # tests; source spelling is not a runtime contract.
        self.assertNotIn("publisher.publish_perception(person_perception)", main)

    def test_room_payloads_are_projected_to_the_embedded_contract(self) -> None:
        from unified_runtime.output_projection import (
            compact_face,
            compact_gesture,
            compact_object,
        )

        face = compact_face(
            {"frame_size": [1000, 1000], "tracks": [{"name": "张三", "bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 400}, "confidence": 0.9}]}
        )
        self.assertEqual(
            face,
            {
                "type": "vision.perception",
                "kind": "face",
                "tracks": [{"name": "张三", "bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 400}, "expression": None, "area_ratio": 0.04}],
            },
        )
        selected_object = {
            "label": "cup",
            "bbox": {"x1": 120, "y1": 250, "x2": 460, "y2": 910},
            "track_id": 7,
        }
        object_payload = compact_object(
            {
                "tracks": [
                    selected_object,
                    {
                        "label": "chair",
                        "bbox": {"x1": 10, "y1": 20, "x2": 80, "y2": 100},
                        "track_id": 8,
                    },
                ]
            },
            selected_object,
        )
        self.assertEqual(
            object_payload,
            {
                "type": "vision.perception",
                "kind": "object",
                "tracks": [{"label": "cup", "bbox": {"x1": 120, "y1": 250, "x2": 460, "y2": 910}}],
            },
        )
        gesture = compact_gesture(
            {"gesture": {"state": "active", "active_finger_length_ratio": 0.084521, "command": "CROSS_EYES"}}
        )
        self.assertEqual(
            gesture,
            {
                "type": "vision.perception",
                "kind": "gesture",
                "gesture": {
                    "state": "active",
                    "active_finger_length_ratio": 0.084521,
                },
            },
        )

        multi_hand = compact_gesture(
            {
                "gesture": {
                    "state": "active",
                    "active_finger_length_ratio": 0.08,
                },
                "hands": [
                    {
                        "track_id": "hand:reb_vision:1",
                        "hand_track_id": 1,
                        "name": "Pointing_Up",
                        "score": 0.95,
                        "handedness": "left",
                        "state": "active",
                        "finger": "index",
                        "actionable": True,
                        "pointing_pose_valid": True,
                        "bbox_norm": [0.1, 0.2, 0.3, 0.7],
                        "active_finger_length_ratio": 0.08,
                    },
                    {
                        "track_id": "hand:reb_vision:2",
                        "hand_track_id": 2,
                        "name": "Open_Palm",
                        "score": 0.91,
                        "handedness": "right",
                        "state": "idle",
                        "finger": None,
                        "actionable": False,
                        "pointing_pose_valid": False,
                        "bbox_norm": [0.6, 0.2, 0.8, 0.7],
                        "active_finger_length_ratio": 0.0,
                    },
                ],
            }
        )
        self.assertEqual(
            multi_hand,
            {
                "type": "vision.perception",
                "kind": "gesture",
                "gesture": {
                    "state": "active",
                    "active_finger_length_ratio": 0.08,
                },
            },
        )

    def test_face_room_projection_contains_only_the_selected_face(self) -> None:
        from unified_runtime.output_projection import compact_face

        first = {
            "track_id": 1,
            "name": "张三",
            "confidence": 0.98,
            "bbox": {"x1": 538, "y1": 259, "x2": 1075, "y2": 821},
            "bbox_norm": [0.21, 0.18, 0.42, 0.57],
        }
        second = {
            "track_id": 2,
            "name": "李四",
            "confidence": 0.95,
            "bbox": {"x1": 1200, "y1": 280, "x2": 1600, "y2": 800},
            "bbox_norm": [0.47, 0.19, 0.63, 0.56],
            "expression": "高兴",
        }
        payload = compact_face({"frame_size": [2560, 1440], "tracks": [first, second]}, second)
        self.assertEqual(
            payload,
            {
                "type": "vision.perception",
                "kind": "face",
                "tracks": [
                    {
                        "name": "李四",
                        "bbox": {
                            "x1": 1200,
                            "y1": 280,
                            "x2": 1600,
                            "y2": 800,
                        },
                        "expression": "高兴",
                        "area_ratio": 0.056424,
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
