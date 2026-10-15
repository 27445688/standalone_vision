from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from camera_sender import sender
from camera_sender.ffmpeg_mjpeg import MJPEGMode


class _Reader:
    def __init__(self, ffmpeg, device, mode, *, rtbufsize):
        self.args = (ffmpeg, device, mode, rtbufsize)
        self.closed = False

    def read_frame(self):
        return b"jpeg"

    def close(self):
        self.closed = True


class LiveKitSenderCaptureTests(unittest.TestCase):
    def args(self, **overrides):
        values = dict(
            ffmpeg_exe="ffmpeg",
            camera_name="",
            camera=0,
            width=1920,
            height=1080,
            fps=30.0,
            ffmpeg_rtbufsize="8M",
            file=None,
            capture_mode="ffmpeg_mjpeg",
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_ffmpeg_capture_selects_native_mjpeg_but_publishes_requested_fps(self):
        selected = MJPEGMode(1920, 1080, 60.0002)
        decoded = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with (
            patch.object(sender, "resolve_ffmpeg", return_value="C:/ffmpeg.exe"),
            patch.object(sender, "resolve_device_name", return_value="USB Camera"),
            patch.object(sender, "list_mjpeg_modes", return_value=[selected]),
            patch.object(sender, "select_mjpeg_mode", return_value=selected),
            patch.object(sender, "FFmpegMJPEGReader", _Reader),
            patch.object(sender.FFmpegDecodedCapture, "_decode", return_value=decoded),
        ):
            capture = sender.FFmpegDecodedCapture(self.args())

        self.assertEqual(capture.capture_fps, 60.0002)
        self.assertEqual(capture.publish_fps, 30.0)
        self.assertIn("ffmpeg_dshow_mjpeg:USB Camera", capture.label)
        capture.release()
        self.assertTrue(capture.reader.closed)

    def test_open_capture_routes_camera_to_ffmpeg_adapter(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake = SimpleNamespace(
            first_frame=frame,
            publish_fps=30.0,
            label="ffmpeg",
        )
        with patch.object(sender, "FFmpegDecodedCapture", return_value=fake) as factory:
            capture, first, fps, label = sender.open_capture(self.args())
        factory.assert_called_once()
        self.assertIs(capture, fake)
        self.assertIs(first, frame)
        self.assertEqual(fps, 30.0)
        self.assertEqual(label, "ffmpeg")



class SenderDefaultsTests(unittest.TestCase):
    def test_defaults_come_from_the_deployment_file(self) -> None:
        args = sender.parse_args([])
        self.assertEqual((args.url, args.room, args.identity), ("ws://192.168.1.13:7880", "robot-test", "camera-a"))
        self.assertEqual((args.width, args.height, args.fps, args.capture_mode), (1920, 1080, 30.0, "ffmpeg_mjpeg"))
        self.assertEqual(sender.parse_args(["--robot", "B"]).identity, "camera-b")
        self.assertEqual(sender.parse_args(["--width", "1280", "--height", "720"]).width, 1280)


if __name__ == "__main__":
    unittest.main()
