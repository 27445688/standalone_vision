from __future__ import annotations

import json
from typing import Any, Final, Mapping


VIDEO_FRAME_TYPE: Final = "VIDEO_FRAME"
VIDEO_FRAME_V2_TYPE: Final = "VIDEO_FRAME_V2"
MAX_VIDEO_METADATA_BYTES: Final = 4096
TYPE_LENGTH_BYTES: Final = 2
MAX_TYPE_LENGTH: Final = (1 << (TYPE_LENGTH_BYTES * 8)) - 1


def pack_video_frame(
    payload: bytes | bytearray | memoryview,
    metadata: Mapping[str, Any] | None = None,
) -> bytes:
    """Legacy JPEG by default; opt-in v2 adds a bounded JSON metadata header.

    V2 requires the room server to allow/forward VIDEO_FRAME_V2. No claim is
    made that an existing room's type allowlist accepts this new type.
    """
    if metadata is None:
        return pack_typed_binary_frame(payload)
    checked = _validate_video_metadata(metadata)
    encoded = json.dumps(checked, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_VIDEO_METADATA_BYTES:
        raise ValueError("video metadata header is too large")
    return pack_typed_binary_frame(
        len(encoded).to_bytes(4, "big") + encoded + _coerce_bytes_like(payload, field_name="payload"),
        VIDEO_FRAME_V2_TYPE,
    )


def unpack_video_frame(message: bytes | bytearray | memoryview) -> tuple[bytes, dict[str, Any] | None]:
    type_name, payload = unpack_typed_binary_frame(message)
    if type_name == VIDEO_FRAME_TYPE:
        return payload, None
    if type_name != VIDEO_FRAME_V2_TYPE:
        raise ValueError(f"unexpected typed binary frame type: expected 'VIDEO_FRAME' or 'VIDEO_FRAME_V2', received {type_name!r}")
    if len(payload) < 4:
        raise ValueError("video metadata header is truncated")
    length = int.from_bytes(payload[:4], "big")
    if not 0 < length <= MAX_VIDEO_METADATA_BYTES:
        raise ValueError("video metadata length is invalid")
    if len(payload) < 4 + length:
        raise ValueError("video metadata is truncated")
    try:
        metadata = json.loads(payload[4:4 + length].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("video metadata is not valid JSON") from exc
    return payload[4 + length:], _validate_video_metadata(metadata)


def _validate_video_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("video metadata must be an object")
    session_id = value.get("session_id")
    if not isinstance(session_id, str) or not 0 < len(session_id) <= 128:
        raise ValueError("video metadata session_id must be a bounded nonempty string")
    for key in ("frame_id", "captured_at_ms"):
        if type(value.get(key)) is not int or not 0 <= value[key] <= 2**63 - 1:
            raise ValueError(f"video metadata {key} must be a nonnegative integer")
    result = dict(value)
    result.setdefault("timestamp_kind", "publisher_receive")
    if result["timestamp_kind"] not in {"publisher_receive", "sensor_capture"}:
        raise ValueError("video metadata timestamp_kind is unsupported")
    return result


def pack_typed_binary_frame(
    payload: bytes | bytearray | memoryview,
    type_name: str = VIDEO_FRAME_TYPE,
) -> bytes:
    """Pack an opaque payload with the room server's typed-binary envelope."""

    type_bytes = _encode_type_name(type_name)
    payload_bytes = _coerce_bytes_like(payload, field_name="payload")
    return len(type_bytes).to_bytes(TYPE_LENGTH_BYTES, "big") + type_bytes + payload_bytes


def unpack_typed_binary_frame(
    message: bytes | bytearray | memoryview,
    expected_type: str | None = None,
) -> tuple[str, bytes]:
    """Unpack ``uint16_be type_length + UTF-8 type + opaque payload``."""

    message_bytes = _coerce_bytes_like(message, field_name="message")
    if len(message_bytes) < TYPE_LENGTH_BYTES:
        raise ValueError(
            "typed binary frame is truncated: missing 2-byte type length header"
        )

    type_length = int.from_bytes(message_bytes[:TYPE_LENGTH_BYTES], "big")
    if type_length == 0:
        raise ValueError("typed binary frame has an empty type name")

    payload_offset = TYPE_LENGTH_BYTES + type_length
    if len(message_bytes) < payload_offset:
        available = len(message_bytes) - TYPE_LENGTH_BYTES
        raise ValueError(
            "typed binary frame is truncated: "
            f"type length is {type_length} bytes but only {available} bytes are available"
        )

    type_bytes = message_bytes[TYPE_LENGTH_BYTES:payload_offset]
    try:
        type_name = type_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("typed binary frame type name is not valid UTF-8") from exc

    if expected_type is not None:
        _encode_type_name(expected_type, field_name="expected_type")
        if type_name != expected_type:
            raise ValueError(
                f"unexpected typed binary frame type: expected {expected_type!r}, "
                f"received {type_name!r}"
            )

    return type_name, message_bytes[payload_offset:]


def _coerce_bytes_like(value: object, *, field_name: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    raise TypeError(
        f"{field_name} must be bytes, bytearray, or memoryview; "
        f"received {type(value).__name__}"
    )


def _encode_type_name(type_name: object, *, field_name: str = "type_name") -> bytes:
    if not isinstance(type_name, str):
        raise TypeError(f"{field_name} must be str; received {type(type_name).__name__}")
    if not type_name:
        raise ValueError(f"{field_name} must not be empty")

    type_bytes = type_name.encode("utf-8")
    if len(type_bytes) > MAX_TYPE_LENGTH:
        raise ValueError(
            f"{field_name} is too long: UTF-8 encoding exceeds {MAX_TYPE_LENGTH} bytes"
        )
    return type_bytes
