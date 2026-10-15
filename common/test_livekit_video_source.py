from __future__ import annotations

from types import SimpleNamespace
import threading
import time
import unittest

import numpy as np

from .livekit_video_source import LiveKitVideoSource


class _FakeCv2:
    COLOR_RGB2BGR = 4

    @staticmethod
    def cvtColor(frame, code):
        if code != _FakeCv2.COLOR_RGB2BGR:
            raise AssertionError(code)
        return frame[:, :, ::-1].copy()


class _Rtc:
    class TrackKind:
        KIND_VIDEO = 2


class LiveKitVideoSourceTests(unittest.TestCase):
    @staticmethod
    def source() -> LiveKitVideoSource:
        source = object.__new__(LiveKitVideoSource)
        source.cv2 = _FakeCv2()
        source.source_identity = "camera-a"
        source.track_name = "native-source"
        source._condition = threading.Condition()
        source._latest_frame = None
        source._latest_sequence = 0
        source._delivered_sequence = 0
        source._latest_received_at = 0.0
        source._latest_received_at_epoch_ms = 0
        source._delivered_received_at_epoch_ms = 0
        source._latest_metadata = {}
        source._delivered_metadata = {}
        source._source_frames = 0
        source._consumer_dropped_frames = 0
        source._last_read_wait_ms = 0.0
        source._conversion_total_ms = 0.0
        source._converted_frames = 0
        source._last_conversion_ms = 0.0
        source._rolling_source_fps = 0.0
        source._fps_window_started = 0.0
        source._fps_window_frames = 0
        source._last_metrics_log_at = time.monotonic()
        source.decoder_name = "test"
        source.read_timeout_s = 0.01
        source._stop = threading.Event()
        source.url = "ws://livekit.example:7880"
        source.room_name = "robot-test"
        return source

    def test_rgb24_is_converted_to_opencv_bgr(self) -> None:
        source = self.source()
        frame = SimpleNamespace(width=2, height=1, data=bytes([1, 2, 3, 4, 5, 6]))

        converted = source._frame_to_bgr(frame)

        np.testing.assert_array_equal(
            converted,
            np.array([[[3, 2, 1], [6, 5, 4]]], dtype=np.uint8),
        )

    def test_invalid_rgb24_buffer_is_rejected(self) -> None:
        source = self.source()
        with self.assertRaisesRegex(ValueError, "unexpected RGB24 buffer size"):
            source._frame_to_bgr(SimpleNamespace(width=2, height=1, data=b"short"))

    def test_track_filter_requires_identity_and_video_but_not_track_name(self) -> None:
        source = self.source()
        track = SimpleNamespace(kind=2, name="native-source")
        publication = SimpleNamespace(name="native-source")
        participant = SimpleNamespace(identity="camera-a")
        self.assertTrue(source._accept_track(track, publication, participant, _Rtc))
        participant.identity = "somebody-else"
        self.assertFalse(source._accept_track(track, publication, participant, _Rtc))
        participant.identity = "camera-a"
        track.kind = 1
        self.assertFalse(source._accept_track(track, publication, participant, _Rtc))
        track.kind = 2
        track.name = "screen"
        publication.name = "screen"
        self.assertTrue(source._accept_track(track, publication, participant, _Rtc))

    def test_source_keeps_only_latest_frame_and_reports_receiver_metadata(self) -> None:
        source = self.source()
        source._store_frame(np.zeros((1, 2, 3), dtype=np.uint8), 0.4)
        source._store_frame(np.ones((1, 2, 3), dtype=np.uint8), 0.5)

        ok, frame = source.read()

        self.assertTrue(ok)
        self.assertEqual(source.last_frame_sequence, 2)
        self.assertTrue(np.all(frame == 1))
        self.assertGreater(source.last_frame_received_at_ms, 0)
        self.assertFalse(source.last_frame_metadata["clock_synchronized"])

    def test_peek_does_not_advance_inference_cursor(self) -> None:
        source = self.source()
        source._store_frame(np.ones((1, 1, 3), dtype=np.uint8), 0.1)

        sequence, _frame = source.peek_latest_frame()

        self.assertEqual(sequence, 1)
        self.assertEqual(source.last_frame_sequence, 0)


if __name__ == "__main__":
    unittest.main()
