from __future__ import annotations

import unittest

from vision_service import __main__ as cli
from vision_service.config import load_deployment
from vision_service.ops import download_models


class CliTests(unittest.TestCase):
    def test_preview_flag(self) -> None:
        self.assertFalse(cli.parse_args([]).preview)
        args = cli.parse_args(["--source", "camera", "--preview"])
        self.assertEqual((args.source, args.preview), ("camera", True))

    def test_camera_overrides_replace_only_given_fields(self) -> None:
        deployment = load_deployment(robot_id="A")
        self.assertIs(cli.with_camera_overrides(deployment, cli.parse_args([])), deployment)
        changed = cli.with_camera_overrides(deployment, cli.parse_args(["--width", "1280", "--height", "720"]))
        self.assertEqual((changed.camera.width, changed.camera.height), (1280, 720))
        self.assertEqual(changed.camera.fps, deployment.camera.fps)
        self.assertEqual(changed.camera.device_index, deployment.camera.device_index)


class IntentChannelTests(unittest.TestCase):
    def test_vision_intent_needs_the_main_channel_before_anything_starts(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from vision_service.config import DEFAULT_DEPLOYMENT

        value = json.loads(Path(DEFAULT_DEPLOYMENT).read_text(encoding="utf-8"))
        del value["channels"]["main"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deployment.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertLogs("config", "ERROR") as logs:
                self.assertEqual(cli.main(["--deployment", str(path), "--check"]), 2)
        self.assertIn("main", logs.output[0])
        self.assertIn("reb_main", logs.output[0])


class PortInUseTests(unittest.TestCase):
    def test_a_busy_http_port_stops_before_loading_anything(self) -> None:
        from unittest import mock

        with mock.patch("vision_service.api.http_server.port_available", return_value=False), \
                self.assertLogs("config", "ERROR") as logs:
            self.assertEqual(cli.main(["--check"]), 3)
        self.assertIn("already in use", logs.output[0])


class DownloadModelsTests(unittest.TestCase):
    def test_every_required_model_has_a_download_source(self) -> None:
        names = {path.name for path, _sha in download_models.required_files()}
        self.assertIn("yolo26s.pt", names)
        self.assertLessEqual(names, set(download_models.SOURCES))


if __name__ == "__main__":
    unittest.main()
