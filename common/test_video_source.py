from __future__ import annotations

import unittest
import threading

import numpy as np

from .room_binary_protocol import pack_typed_binary_frame
from .video_source import WebSocketImageSource


class _FakeCv2:
    IMREAD_COLOR = 1

    def __init__(self, decoded_frame: np.ndarray | None) -> None:
        self.decoded_frame = decoded_frame
        self.decoded_bytes: bytes | None = None

    def imdecode(self, array: np.ndarray, flags: int):
        self.decoded_bytes = array.tobytes()
        return self.decoded_frame

    def resize(self, frame: np.ndarray, size: tuple[int, int]):
        width, height = size
        return np.zeros((height, width, 3), dtype=np.uint8)


class WebSocketImageSourceProtocolTests(unittest.TestCase):
    @staticmethod
    def _source(cv2_module: _FakeCv2 | None = None) -> WebSocketImageSource:
        source = object.__new__(WebSocketImageSource)
        source.cv2 = cv2_module or _FakeCv2(None)
        source.width = 0
        source.height = 0
        source._last_decode_error = None
        return source

    def test_typed_video_frame_payload_is_extracted(self) -> None:
        source = self._source()
        jpeg = b"\xff\xd8\xff\xd9"
        message = pack_typed_binary_frame(jpeg)

        self.assertEqual(source._extract_image_bytes(message), jpeg)

    def test_text_room_control_messages_are_ignored(self) -> None:
        source = self._source()
        self.assertIsNone(source._extract_image_bytes("/9j/2Q=="))
        self.assertIsNone(source._extract_image_bytes('{"image":"/9j/2Q=="}'))
        source._decode_failures = 0
        source._log_decode_failure('{"type":"WELCOME"}')
        self.assertEqual(source._decode_failures, 0)

    def test_bare_jpeg_is_rejected(self) -> None:
        source = self._source()

        with self.assertRaisesRegex(ValueError, "truncated"):
            source._extract_image_bytes(b"\xff\xd8\xff\xd9")

    def test_non_video_binary_type_is_rejected(self) -> None:
        source = self._source()
        message = pack_typed_binary_frame(b"payload", "PING")

        with self.assertRaisesRegex(ValueError, "unexpected.*VIDEO_FRAME.*PING"):
            source._extract_image_bytes(message)

    def test_decoder_receives_only_jpeg_payload_after_header(self) -> None:
        jpeg = b"\xff\xd8jpeg-data\xff\xd9"
        decoded = np.zeros((2, 3, 3), dtype=np.uint8)
        fake_cv2 = _FakeCv2(decoded)
        source = self._source(fake_cv2)

        frame = source._decode_message(pack_typed_binary_frame(jpeg))

        self.assertIs(frame, decoded)
        self.assertEqual(fake_cv2.decoded_bytes, jpeg)
        self.assertIsNone(source._last_decode_error)

    def test_protocol_error_is_contained_by_decoder(self) -> None:
        source = self._source()

        self.assertIsNone(source._decode_message(b"\xff\xd8\xff\xd9"))
        self.assertIn("truncated", source._last_decode_error or "")

    def test_peek_latest_frame_does_not_advance_inference_cursor(self) -> None:
        decoded = np.zeros((2, 3, 3), dtype=np.uint8)
        source = self._source(_FakeCv2(decoded))
        source._condition = threading.Condition()
        source._latest_sequence = 2
        source._delivered_sequence = 1
        source._latest_image_bytes = b"jpeg-data"
        source._decoded_cache_sequence = 0
        source._decoded_cache_frame = None
        source._decode_total_ms = 0.0
        source._decoded_frames = 0

        sequence, frame = source.peek_latest_frame()

        self.assertEqual(sequence, 2)
        self.assertIsNot(frame, decoded)
        self.assertEqual(source.last_frame_sequence, 1)


if __name__ == "__main__":
    unittest.main()
