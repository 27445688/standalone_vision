from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

from scripts import supervise_vision
from scripts.check_runtime_environment import inspect_environment


ROOT = Path(__file__).resolve().parents[1]


class CameraLaunchTests(unittest.TestCase):
    def launcher(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.camera_launch"),
                             "camera modes need one shared launch implementation")
        return importlib.import_module("scripts.camera_launch")

    def test_supervisor_uses_livekit_camera_overrides(self):
        environment = {
            "ENABLE_UNIFIED": "0", "WIDTH": "1920", "HEIGHT": "1080", "FPS": "30",
            "VISION_WIDTH": "1280", "VISION_HEIGHT": "720", "VISION_FPS": "24",
            "VISION_CAMERA_INDEX": "2", "LIVEKIT_URL": "ws://livekit.example:7880",
            "LIVEKIT_ROOM": "custom", "LIVEKIT_SOURCE_IDENTITY": "front-camera",
            "LIVEKIT_MAX_BITRATE": "32", "LIVEKIT_SENDER_PREVIEW": "1",
            "VISION_CAPTURE_MODE": "ffmpeg_mjpeg", "FFMPEG_EXE": "ffmpeg-custom",
            "FFMPEG_RTBUFSIZE": "16M",
        }
        with patch.dict("os.environ", environment, clear=True):
            command = supervise_vision.commands()["camera"]
        for flag, expected in {
            "--width": "1280", "--height": "720", "--fps": "24", "--camera": "2",
            "--url": "ws://livekit.example:7880", "--room": "custom",
            "--identity": "front-camera", "--track-name": "native-source",
            "--max-bitrate": "32", "--capture-mode": "ffmpeg_mjpeg",
            "--ffmpeg-exe": "ffmpeg-custom", "--ffmpeg-rtbufsize": "16M",
        }.items():
            with self.subTest(flag=flag):
                self.assertIn(flag, command)
                self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertIn("--preview", command)
        self.assertTrue(command[2].endswith("sender.py"))

    def test_one_click_defaults_publish_and_subscribe_the_same_livekit_track(self):
        launch = self.launcher()
        with patch.dict("os.environ", {}, clear=True):
            camera = launch.camera_command({})
            unified = supervise_vision.commands()["unified"]
        pairs = (
            ("--url", "--livekit-url"),
            ("--room", "--livekit-room"),
            ("--identity", "--livekit-source-identity"),
            ("--track-name", "--livekit-track-name"),
        )
        for sender_flag, unified_flag in pairs:
            with self.subTest(sender_flag=sender_flag):
                self.assertEqual(
                    camera[camera.index(sender_flag) + 1],
                    unified[unified.index(unified_flag) + 1],
                )
        self.assertEqual(camera[camera.index("--camera") + 1], "0")
        self.assertEqual(camera[camera.index("--width") + 1], "1920")
        self.assertEqual(camera[camera.index("--height") + 1], "1080")
        self.assertEqual(camera[camera.index("--fps") + 1], "30")

    def test_visual_llm_supervisor_uses_livekit_and_dedicated_room(self):
        environment = {
            "ENABLE_UNIFIED": "0",
            "ENABLE_CAMERA_PUBLISHER": "0",
            "ENABLE_VISUAL_LLM": "1",
            "LIVEKIT_URL": "ws://livekit.example:7880",
            "ROOM_VISUAL_LLM_URL": "ws://room.example:8090/robot/room/reb_visualllm",
        }
        with patch.dict("os.environ", environment, clear=True):
            command = supervise_vision.commands()["visual_llm"]
        self.assertEqual(
            command[command.index("--livekit-url") + 1],
            "ws://livekit.example:7880",
        )
        self.assertEqual(
            command[command.index("--room-output-url") + 1],
            "ws://room.example:8090/robot/room/reb_visualllm",
        )
        config_path = command[command.index("--config") + 1].replace("\\", "/")
        self.assertIn("visual_llm_runtime/config.json", config_path)

    def test_livekit_url_uses_livekit_override_then_config(self):
        launch = self.launcher()
        cases = [
            ({"LIVEKIT_URL": "wss://full.example/livekit", "VISION_STREAM_URL": "ws://old"}, "wss://full.example/livekit"),
            ({}, "ws://192.168.1.13:7880"),
        ]
        for environment, expected in cases:
            with self.subTest(environment=environment):
                command = launch.camera_command(environment)
                self.assertEqual(command[command.index("--url") + 1], expected)

    def test_supervisor_keeps_camera_and_unified_in_same_livekit_room(self):
        environment = {"LIVEKIT_URL": "ws://livekit:7880", "LIVEKIT_ROOM": "shared"}
        with patch.dict("os.environ", environment, clear=True):
            commands = supervise_vision.commands()
        self.assertEqual(commands["unified"][commands["unified"].index("--livekit-url") + 1],
                         "ws://livekit:7880")
        self.assertEqual(commands["unified"][commands["unified"].index("--livekit-room") + 1], "shared")
        self.assertEqual(commands["camera"][commands["camera"].index("--url") + 1],
                         "ws://livekit:7880")
        self.assertEqual(commands["camera"][commands["camera"].index("--room") + 1], "shared")

    def test_direct_supervisor_without_environment_retains_configured_video_url(self):
        launch = self.launcher()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "unified_runtime").mkdir()
            (root / "unified_runtime/config.json").write_text(json.dumps({"camera": {"url": "wss://configured/video"}}))
            with patch.object(launch, "ROOT", root), patch.dict("os.environ", {}, clear=True):
                command = supervise_vision.commands()["camera"]
            self.assertEqual(command[command.index("--url") + 1], "wss://configured/video")

    def test_once_and_loop_keep_identical_metadata_and_camera_arguments(self):
        launch = self.launcher()
        environment = {
            "VISION_WIDTH": "800",
            "LIVEKIT_SENDER_PREVIEW": "1",
            "VISION_CAPTURE_MODE": "opencv",
        }
        with patch.dict("os.environ", environment, clear=True), \
                patch.object(launch.subprocess, "call", return_value=7) as once, redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main(["once"]), 7)
            once_command = once.call_args.args[0]
        with patch.dict("os.environ", environment, clear=True), \
                patch.object(launch.subprocess, "call", side_effect=[7, KeyboardInterrupt]) as loop, \
                patch.object(launch.time, "sleep"), redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main([]), 0)
            loop_command = loop.call_args_list[0].args[0]
        self.assertEqual(once_command, loop_command)
        self.assertIn("--preview", once_command)
        self.assertEqual(once_command[once_command.index("--width") + 1], "800")

    def test_preflight_validates_livekit_address_and_identity(self):
        launch = self.launcher()
        with patch.object(launch.shutil, "which", return_value="C:/ffmpeg.exe"):
            self.assertTrue(launch.inspect_camera_dependencies({})["ready"])
            self.assertFalse(launch.inspect_camera_dependencies({"LIVEKIT_URL": "http://bad"})["ready"])
        with patch.object(launch.shutil, "which", return_value=None):
            self.assertFalse(launch.inspect_camera_dependencies({})["ready"])
            self.assertTrue(
                launch.inspect_camera_dependencies({"VISION_CAPTURE_MODE": "opencv"})["ready"]
            )

    def test_check_does_not_start_process_or_import_camera_models(self):
        launch = self.launcher()
        with patch.dict("os.environ", {"LIVEKIT_URL": "ws://livekit:7880", "VISION_CAPTURE_MODE": "opencv"}, clear=True), \
                patch.object(launch.subprocess, "call") as child, redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main(["--check"]), 0)
            self.assertFalse(child.called)


class EnvironmentProfileTests(unittest.TestCase):
    def installed(self, values):
        def version(name):
            if name not in values:
                raise importlib.metadata.PackageNotFoundError(name)
            return values[name]
        return version

    def test_camera_profile_does_not_require_algorithm_packages(self):
        report = inspect_environment(ROOT / "constraints-windows.txt",
            self.installed({"opencv-python": "4.10.0.84", "livekit": "1.1.19", "livekit-api": "1.2.1"}), profiles=["camera"])
        self.assertTrue(report["matches"])
        self.assertEqual({item["name"] for item in report["packages"]}, {"opencv-python", "livekit", "livekit-api"})

    def test_unified_sface_profile_excludes_insightface_but_checks_required_versions(self):
        values = {"numpy": "1.26.4", "opencv-contrib-python": "4.10.0.84", "Pillow": "10.4.0",
                  "websockets": "14.2", "mediapipe": "0.10.21", "onnxruntime-gpu": "1.20.2",
                  "ultralytics": "8.4.0", "ftfy": "6.3.1", "livekit": "1.1.19",
                  "livekit-api": "1.2.1"}
        report = inspect_environment(ROOT / "constraints-windows.txt", self.installed(values), profiles=["unified", "attention"])
        self.assertTrue(report["matches"])
        self.assertNotIn("insightface", {item["name"] for item in report["packages"]})
        values["websockets"] = "15.0"
        self.assertFalse(inspect_environment(ROOT / "constraints-windows.txt", self.installed(values), profiles=["attention"])["matches"])


if __name__ == "__main__":
    unittest.main()
