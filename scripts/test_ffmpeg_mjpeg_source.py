from __future__ import annotations

import argparse
import asyncio
import unittest
import threading
from unittest.mock import patch

from scripts.ffmpeg_mjpeg_source import (
    FFmpegMJPEGReader,
    JPEGStreamParser,
    MJPEGMode,
    select_mjpeg_mode,
)
from scripts.publish_camera_frames_to_room import (
    NativeCaptureUnavailable,
    publish_native_mjpeg_frames,
)


class FFmpegMJPEGSourceTests(unittest.TestCase):
    def test_parser_splits_fragmented_jpegs(self) -> None:
        parser = JPEGStreamParser()
        first = b"\xff\xd8one\xff\xd9"
        second = b"\xff\xd8two\xff\xd9"
        self.assertEqual(parser.feed(b"noise" + first[:4]), [])
        self.assertEqual(parser.feed(first[4:] + second), [first, second])

    def test_exact_2k_mode_wins(self) -> None:
        modes = [
            MJPEGMode(1280, 720, 60.0),
            MJPEGMode(2560, 1440, 30.0),
            MJPEGMode(3840, 2160, 30.0),
        ]
        self.assertEqual(
            select_mjpeg_mode(modes, 2560, 1440, 30),
            MJPEGMode(2560, 1440, 30.0),
        )

    def test_2k_15_publish_request_can_use_native_2k_30_capture(self) -> None:
        modes = [
            MJPEGMode(1920, 1080, 60.0),
            MJPEGMode(2560, 1440, 30.0),
        ]
        self.assertEqual(
            select_mjpeg_mode(modes, 2560, 1440, 15),
            MJPEGMode(2560, 1440, 30.0),
        )

    def test_requested_fps_is_selected_inside_advertised_range(self) -> None:
        modes = [
            MJPEGMode(1280, 960, 5.0),
            MJPEGMode(1280, 960, 30.0),
        ]
        self.assertEqual(
            select_mjpeg_mode(modes, 1280, 960, 15),
            MJPEGMode(1280, 960, 15.0),
        )

    def test_unsupported_request_falls_back_without_upscaling(self) -> None:
        modes = [MJPEGMode(640, 480, 30.0), MJPEGMode(1920, 1080, 30.0)]
        self.assertEqual(
            select_mjpeg_mode(modes, 1280, 720, 30),
            MJPEGMode(640, 480, 30.0),
        )

    def test_reader_delivers_only_latest_frame_and_counts_superseded_frames(self) -> None:
        reader = object.__new__(FFmpegMJPEGReader)
        reader.start = lambda: None
        reader._condition = threading.Condition()
        reader._stop = threading.Event()
        reader._latest_frame = b"newest"
        reader._latest_frame_epoch_ms = 1000
        reader._latest_frame_at = 1.0
        reader._latest_sequence = 3
        reader._delivered_sequence = 0
        reader._consumer_dropped_frames = 0
        reader._reader_error = None
        self.assertEqual(reader.read_frame(), b"newest")
        self.assertEqual(reader.consumer_dropped_frames, 2)

    def test_realtime_buffer_default_is_bounded(self) -> None:
        reader = FFmpegMJPEGReader(
            "ffmpeg",
            "USB Camera",
            MJPEGMode(2560, 1440, 30.0),
        )
        self.assertEqual(reader.rtbufsize, "8M")

    def test_auto_mode_falls_back_when_advertised_mjpeg_cannot_read_first_frame(self) -> None:
        class BrokenReader:
            def read_frame(self):
                raise RuntimeError("timed out waiting for latest MJPEG frame")

            def close(self):
                pass

        args = argparse.Namespace(
            capture_mode="auto",
            reconnect_delay_s=2.0,
        )
        with patch(
            "scripts.publish_camera_frames_to_room._native_mjpeg_reader",
            return_value=BrokenReader(),
        ):
            with self.assertRaises(NativeCaptureUnavailable):
                asyncio.run(publish_native_mjpeg_frames(args))

    def test_explicit_native_mode_does_not_request_opencv_fallback(self) -> None:
        class BrokenReader:
            def read_frame(self):
                raise RuntimeError("native failure")

            def close(self):
                pass

        args = argparse.Namespace(
            capture_mode="ffmpeg_mjpeg",
            reconnect_delay_s=0.0,
        )
        calls = 0

        def factory(_args):
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise KeyboardInterrupt
            return BrokenReader()

        with patch(
            "scripts.publish_camera_frames_to_room._native_mjpeg_reader",
            side_effect=factory,
        ):
            with self.assertRaises(KeyboardInterrupt):
                asyncio.run(publish_native_mjpeg_frames(args))


if __name__ == "__main__":
    unittest.main()
