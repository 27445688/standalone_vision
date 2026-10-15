from __future__ import annotations

import unittest

import numpy as np

from scripts.camera_compat import frame_is_usable, open_compatible_camera


class _Capture:
    def __init__(self, scenario: dict, backend: int):
        self.scenario = scenario
        self.backend = backend
        self.opened = bool(scenario.get("opened", True))
        self.properties: dict[int, float] = {}
        self.reads = 0

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.properties[key] = value
        return True

    def get(self, key):
        values = self.scenario.get("get", {})
        return values.get(key, self.properties.get(key, 0))

    def read(self):
        self.reads += 1
        frame = self.scenario.get("frame")
        return frame is not None, frame

    def release(self):
        self.opened = False


class _CV2:
    CAP_DSHOW = 1
    CAP_MSMF = 2
    CAP_ANY = 3
    CAP_PROP_FOURCC = 4
    CAP_PROP_FRAME_WIDTH = 5
    CAP_PROP_FRAME_HEIGHT = 6
    CAP_PROP_FPS = 7
    CAP_PROP_BUFFERSIZE = 8

    def __init__(self):
        self.by_backend = {
            self.CAP_DSHOW: {"frame": np.zeros((480, 640, 3), np.uint8)},
            self.CAP_MSMF: {
                "frame": np.full((720, 1280, 3), 90, np.uint8),
                "get": {
                    self.CAP_PROP_FRAME_WIDTH: 1280,
                    self.CAP_PROP_FRAME_HEIGHT: 720,
                    self.CAP_PROP_FPS: 30,
                },
            },
            self.CAP_ANY: {"opened": False},
        }

    @staticmethod
    def VideoWriter_fourcc(*value):
        return 123

    def VideoCapture(self, source, backend):
        return _Capture(self.by_backend[backend], backend)


class CameraCompatibilityTests(unittest.TestCase):
    def test_black_frame_is_rejected(self) -> None:
        usable, quality = frame_is_usable(np.zeros((10, 10, 3), np.uint8))
        self.assertFalse(usable)
        self.assertEqual(quality.maximum, 0)

    def test_dark_but_structured_frame_is_kept(self) -> None:
        frame = np.zeros((10, 10, 3), np.uint8)
        frame[2:4, 2:4] = 30
        self.assertTrue(frame_is_usable(frame)[0])

    def test_auto_backend_falls_back_from_black_dshow_to_msmf(self) -> None:
        selected = open_compatible_camera(
            _CV2(),
            0,
            width=1280,
            height=720,
            fps=30,
            warmup_frames=3,
        )
        self.assertEqual(selected.backend, "msmf")
        self.assertEqual((selected.width, selected.height), (1280, 720))
        self.assertGreater(selected.quality.mean, 80)


if __name__ == "__main__":
    unittest.main()
