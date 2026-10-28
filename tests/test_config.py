from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vision_service.config import ConfigError, load_deployment, load_vision

ROOT = Path(__file__).resolve().parents[1]


def write(directory: str, name: str, value: dict) -> Path:
    path = Path(directory) / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def deployment(**overrides) -> dict:
    value = json.loads((ROOT / "config" / "deployment.json").read_text(encoding="utf-8"))
    value.update(overrides)
    return value


class DeploymentTests(unittest.TestCase):
    def test_shipped_files_load(self) -> None:
        loaded = load_deployment()
        self.assertEqual(loaded.robot_id, "A")
        self.assertEqual(loaded.room_url("perception"), "ws://192.168.1.47:8090/robot/roomv2/reb_visualdata")
        self.assertEqual(loaded.room_url("description"), "ws://192.168.1.47:8090/robot/roomv2/reb_visualllm")
        self.assertEqual(loaded.room_url("main"), "ws://192.168.1.47:8090/robot/roomv2/reb_main")
        cloud = loaded.cloud_vlm
        self.assertEqual((cloud.url, cloud.model, cloud.api_key_env),
                         ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "qwen3.8-flash",
                          "DASHSCOPE_API_KEY"))
        vision = load_vision()
        self.assertTrue(vision.intent.enabled)
        # a recognised person who turns away keeps the name far longer than a face blink
        self.assertGreaterEqual(vision.fusion.identity_track_hold_ms, 60 * vision.fusion.identity_hold_ms)

    def test_room_comes_from_the_selected_robot(self) -> None:
        self.assertEqual(load_deployment(robot_id="B").room_url("description"),
                         "ws://192.168.1.47:8090/robot/roomv3/reb_visualllm")
        with patch.dict(os.environ, {"VISION_ROBOT": "B"}):
            self.assertEqual(load_deployment().robot.room, "roomv3")

    def test_changing_the_server_once_moves_every_channel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "d.json", deployment(room_server={"url": "ws://10.0.0.5:9000/robot"}))
            loaded = load_deployment(path)
            self.assertTrue(loaded.room_url("perception").startswith("ws://10.0.0.5:9000/robot/roomv2/"))
            self.assertTrue(loaded.room_url("description").startswith("ws://10.0.0.5:9000/robot/roomv2/"))

    def test_robot_camera_overrides_merge_with_defaults(self) -> None:
        value = deployment()
        value["robots"]["A"]["camera"] = {"width": 1280, "height": 720}
        with tempfile.TemporaryDirectory() as directory:
            camera = load_deployment(write(directory, "d.json", value)).camera
        self.assertEqual((camera.width, camera.height, camera.fps), (1280, 720, 30))

    def test_unknown_keys_and_bad_values_are_rejected(self) -> None:
        cases = [
            deployment(extra=1),
            deployment(robot="Z"),
            deployment(room_server={"url": "http://x"}),
            deployment(channels={"perception": "reb_visualdata"}),
            deployment(cloud_vlm={"url": "dashscope.aliyuncs.com", "model": "qwen3.8-flash"}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(cases):
                with self.subTest(index=index), self.assertRaises(ConfigError):
                    load_deployment(write(directory, f"d{index}.json", value))

    def test_vision_rejects_typos(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ConfigError, "unknown key"):
                load_vision(write(directory, "v.json", {"gaze": {"lost_timeout": 5}}))
            with self.assertRaisesRegex(ConfigError, "must be an integer"):
                load_vision(write(directory, "v.json", {"gaze": {"lost_timeout_ms": "5"}}))
            with self.assertRaises(ConfigError):
                load_vision(write(directory, "v.json", {"face": {"backend": "other"}}))


if __name__ == "__main__":
    unittest.main()
