from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .shared_config import SharedConfigError, read_bool


class SharedConfigTests(unittest.TestCase):
    def _write(self, payload: object, directory: str) -> Path:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_read_bool_accepts_json_booleans(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write({"enabled": True}, directory)
            self.assertTrue(read_bool("enabled", path))

            path = self._write({"enabled": False}, directory)
            self.assertFalse(read_bool("enabled", path))

    def test_read_bool_rejects_string_and_number_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for invalid in ("true", "1", 1, 0, None):
                path = self._write({"enabled": invalid}, directory)
                with self.subTest(invalid=invalid):
                    with self.assertRaises(SharedConfigError):
                        read_bool("enabled", path)

    def test_read_bool_requires_the_config_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write({}, directory)
            with self.assertRaisesRegex(
                SharedConfigError,
                "missing shared config value: enabled",
            ):
                read_bool("enabled", path)


if __name__ == "__main__":
    unittest.main()
