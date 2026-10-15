"""Project rich internal perception results onto the embedded room contract."""

from __future__ import annotations

import math
from typing import Any
from common.frame_packet import FramePacket


def with_perception_metadata(payload: dict[str, Any], packet: FramePacket,
                             *, expires_at_ms: int | None = None) -> dict[str, Any]:
    """Opt-in v2 envelope; legacy compact functions keep their exact contract."""
    return {**payload, "protocol_version": 2, "camera_id": packet.camera_id,
            "frame_id": packet.frame_id, "captured_at_ms": packet.captured_at_ms,
            "received_at_ms": packet.received_at_ms, "frame_size": [packet.width, packet.height],
            "expires_at_ms": expires_at_ms,
            "source_session_id": packet.source_session_id, "source_frame_id": packet.source_frame_id,
            "source_captured_at_ms": packet.source_captured_at_ms,
            "clock_synchronized": packet.clock_synchronized}


_UNSET = object()


def _compact_tracks(
    perception: dict[str, Any],
    *,
    name_field: str,
) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    tracks = perception.get("tracks")
    if not isinstance(tracks, list):
        return compact
    for track in tracks:
        if not isinstance(track, dict):
            continue
        bbox = track.get("bbox")
        if not isinstance(bbox, dict) or not all(
            key in bbox for key in ("x1", "y1", "x2", "y2")
        ):
            continue
        compact.append(
            {
                name_field: track.get(name_field),
                "bbox": {
                    "x1": int(round(float(bbox["x1"]))),
                    "y1": int(round(float(bbox["y1"]))),
                    "x2": int(round(float(bbox["x2"]))),
                    "y2": int(round(float(bbox["y2"]))),
                },
            }
        )
    return compact


def _face_area_ratio(
    perception: dict[str, Any], track: dict[str, Any], bbox: dict[str, int],
) -> float | None:
    """Measure the final integer source bbox, never the analysis frame or ROI."""
    x1, y1, x2, y2 = (bbox[key] for key in ("x1", "y1", "x2", "y2"))
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return None
    if any(key in perception for key in ("frame_width", "frame_height", "frame_size")):
        dimensions = (
            (perception.get("frame_width"), perception.get("frame_height"))
            if "frame_width" in perception or "frame_height" in perception
            else perception.get("frame_size")
        )
        if not isinstance(dimensions, (list, tuple)) or len(dimensions) != 2:
            return None
        try:
            if any(isinstance(value, bool) for value in dimensions):
                return None
            width, height = (float(value) for value in dimensions)
            if not all(math.isfinite(value) and value > 0 and value.is_integer()
                       for value in (width, height)):
                return None
            width, height = int(width), int(height)
        except (TypeError, ValueError, OverflowError):
            return None
        if x2 > width or y2 > height:
            return None
        return round(((x2 - x1) * (y2 - y1)) / (width * height), 6)
    # Small offline callers may already carry an internal measurement. Missing
    # source dimensions plus a missing ratio is unknown, not a zero-area face.
    ratio = track.get("area_ratio")
    if (isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
            and 0 <= ratio <= 1 and math.isfinite(ratio)):
        return round(float(ratio), 6)
    return None


def compact_face(
    perception: dict[str, Any],
    selected_track: dict[str, Any] | None | object = _UNSET,
) -> dict[str, Any]:
    """Publish one selected face with its area in the complete source frame."""

    if selected_track is _UNSET:
        target = perception.get("target")
        if isinstance(target, dict):
            selected_track = target
        else:
            tracks = perception.get("tracks")
            selected_track = (
                tracks[0]
                if isinstance(tracks, list) and tracks and isinstance(tracks[0], dict)
                else None
            )
    try:
        compact = _compact_tracks(
            {"tracks": [selected_track] if isinstance(selected_track, dict) else []},
            name_field="name",
        )
    except (TypeError, ValueError, OverflowError):
        compact = []
    if compact:
        ratio = _face_area_ratio(perception, selected_track, compact[0]["bbox"])
        if ratio is None:
            compact = []
        else:
            compact[0]["expression"] = selected_track.get("expression")
            compact[0]["area_ratio"] = ratio
    return {
        "type": "vision.perception",
        "kind": "face",
        "tracks": compact,
    }


def compact_object(
    perception: dict[str, Any],
    selected_track: dict[str, Any] | None | object = _UNSET,
) -> dict[str, Any]:
    """Publish at most one internally selected live object using source pixels."""

    if selected_track is _UNSET:
        target = perception.get("target")
        selected_track = target if isinstance(target, dict) else None
    return {
        "type": "vision.perception",
        "kind": "object",
        "tracks": _compact_tracks(
            {"tracks": [selected_track] if isinstance(selected_track, dict) else []},
            name_field="label",
        ),
    }


def compact_gesture(perception: dict[str, Any]) -> dict[str, Any]:
    gesture = perception.get("gesture")
    gesture_payload = gesture if isinstance(gesture, dict) else {}
    payload = {
        "type": "vision.perception",
        "kind": "gesture",
        "gesture": {
            "state": gesture_payload.get("state"),
            "active_finger_length_ratio": gesture_payload.get(
                "active_finger_length_ratio", 0.0
            ),
        },
    }
    return payload
