from __future__ import annotations

import unittest
import threading

from camera_sender.ffmpeg_mjpeg import (
    FFmpegMJPEGReader,
    JPEGStreamParser,
    MJPEGMode,
    select_mjpeg_mode,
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


if __name__ == "__main__":
    unittest.main()
