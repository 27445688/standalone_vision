from __future__ import annotations

import unittest

from .room_binary_protocol import (
    MAX_TYPE_LENGTH,
    VIDEO_FRAME_TYPE,
    pack_typed_binary_frame,
    unpack_typed_binary_frame,
)


class RoomBinaryProtocolTests(unittest.TestCase):
    def test_video_frame_round_trip_uses_big_endian_type_length(self) -> None:
        payload = b"\xff\xd8jpeg\xff\xd9"

        message = pack_typed_binary_frame(payload)

        type_bytes = VIDEO_FRAME_TYPE.encode("utf-8")
        self.assertEqual(message[:2], len(type_bytes).to_bytes(2, "big"))
        self.assertEqual(message[2 : 2 + len(type_bytes)], type_bytes)
        self.assertEqual(
            unpack_typed_binary_frame(message, VIDEO_FRAME_TYPE),
            (VIDEO_FRAME_TYPE, payload),
        )

    def test_custom_utf8_type_round_trip(self) -> None:
        message = pack_typed_binary_frame(b"payload", "视频帧")

        self.assertEqual(
            unpack_typed_binary_frame(message),
            ("视频帧", b"payload"),
        )

    def test_bytes_like_payload_and_message_are_supported(self) -> None:
        message = pack_typed_binary_frame(bytearray(b"jpeg"), "FRAME")

        self.assertEqual(
            unpack_typed_binary_frame(memoryview(message), "FRAME"),
            ("FRAME", b"jpeg"),
        )

    def test_non_bytes_like_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "payload must be bytes"):
            pack_typed_binary_frame("jpeg")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "message must be bytes"):
            unpack_typed_binary_frame("message")  # type: ignore[arg-type]

    def test_invalid_type_name_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "type_name must be str"):
            pack_typed_binary_frame(b"payload", b"FRAME")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "type_name must not be empty"):
            pack_typed_binary_frame(b"payload", "")
        with self.assertRaisesRegex(ValueError, "type_name is too long"):
            pack_typed_binary_frame(b"payload", "x" * (MAX_TYPE_LENGTH + 1))

    def test_missing_or_empty_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing 2-byte type length"):
            unpack_typed_binary_frame(b"\x00")
        with self.assertRaisesRegex(ValueError, "empty type name"):
            unpack_typed_binary_frame(b"\x00\x00payload")

    def test_truncated_type_is_rejected(self) -> None:
        message = (11).to_bytes(2, "big") + b"VIDEO"

        with self.assertRaisesRegex(ValueError, "type length is 11 bytes"):
            unpack_typed_binary_frame(message)

    def test_little_endian_type_length_is_rejected_as_truncated(self) -> None:
        message = (len(VIDEO_FRAME_TYPE)).to_bytes(2, "little")
        message += VIDEO_FRAME_TYPE.encode("utf-8") + b"jpeg"

        with self.assertRaisesRegex(ValueError, "truncated"):
            unpack_typed_binary_frame(message)

    def test_non_utf8_type_is_rejected(self) -> None:
        message = (2).to_bytes(2, "big") + b"\xff\xfe" + b"payload"

        with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
            unpack_typed_binary_frame(message)

    def test_unexpected_type_is_rejected(self) -> None:
        message = pack_typed_binary_frame(b"jpeg", "OTHER_FRAME")

        with self.assertRaisesRegex(ValueError, "expected 'VIDEO_FRAME'"):
            unpack_typed_binary_frame(message, VIDEO_FRAME_TYPE)

    def test_invalid_expected_type_is_rejected(self) -> None:
        message = pack_typed_binary_frame(b"jpeg")

        with self.assertRaisesRegex(TypeError, "expected_type must be str"):
            unpack_typed_binary_frame(message, b"VIDEO_FRAME")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "expected_type must not be empty"):
            unpack_typed_binary_frame(message, "")


if __name__ == "__main__":
    unittest.main()
