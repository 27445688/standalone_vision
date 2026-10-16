from __future__ import annotations

import unittest

from vision_service import __main__ as cli
from vision_service.ops import download_models


class CliTests(unittest.TestCase):
    def test_preview_flag(self) -> None:
        self.assertFalse(cli.parse_args([]).preview)
        args = cli.parse_args(["--source", "camera", "--preview"])
        self.assertEqual((args.source, args.preview), ("camera", True))


class DownloadModelsTests(unittest.TestCase):
    def test_every_required_model_has_a_download_source(self) -> None:
        names = {path.name for path, _sha in download_models.required_files()}
        self.assertIn("yolo26n.pt", names)
        self.assertLessEqual(names, set(download_models.SOURCES))


if __name__ == "__main__":
    unittest.main()
