"""Wire messages published to the robot room.

``vision.people`` is the new full-scene message.  ``legacy_face`` and
``legacy_gesture`` keep the exact v1 ``vision.perception`` shape that the
embedded executor and the brain already parse.
"""

from __future__ import annotations

from typing import Any

from vision_service.gaze.controller import GazeDecision
from vision_service.types import Box, PeopleFrame, Person


def area_ratio(box: Box, width: int, height: int) -> float | None:
    pixels = box.to_int()
    if pixels["x1"] < 0 or pixels["y1"] < 0 or pixels["x2"] > width or pixels["y2"] > height:
        return None
    return round(box.int_area() / max(1, width * height), 6) if box.int_area() > 0 else None


def person_payload(person: Person, width: int, height: int) -> dict[str, Any]:
    face = person.face
    return {
        "subject_id": person.subject_id,
        "track_id": person.person_track_id,
        "bbox": person.body.clipped(width, height).to_int() if person.body else None,
        "face_bbox": face.box.clipped(width, height).to_int() if face else None,
        "face_area_ratio": area_ratio(face.box.clipped(width, height), width, height) if face else None,
        "name": person.name,
        "identity_state": person.identity_state,
        "identity_confidence": None if person.identity_confidence is None else round(person.identity_confidence, 4),
        "confidence": round(person.confidence, 4),
    }


def people_message(people: PeopleFrame, gaze: GazeDecision, *, camera_id: str, ttl_ms: int) -> dict[str, Any]:
    frame = people.frame
    return {
        "type": "vision.people",
        "version": 1,
        "camera_id": camera_id,
        "frame_id": frame.frame_id,
        "timestamp_ms": frame.timestamp_ms,
        "expires_at_ms": frame.timestamp_ms + ttl_ms,
        "frame_size": [frame.width, frame.height],
        "gaze": {"mode": gaze.mode, "state": gaze.state, "subject_id": gaze.subject_id,
                 "request_id": gaze.request_id},
        "people": [person_payload(person, frame.width, frame.height) for person in people.people],
    }


def legacy_face(person: Person | None, width: int, height: int, expression: str | None = None) -> dict[str, Any]:
    """v1 compact face: at most one face (the gaze target) or ``tracks: []``."""
    tracks = []
    if person is not None and person.face is not None:
        box = person.face.box.clipped(width, height)
        ratio = area_ratio(box, width, height)
        if ratio is not None:
            tracks.append({"name": person.name, "bbox": box.to_int(), "expression": expression,
                           "area_ratio": ratio})
    return {"type": "vision.perception", "kind": "face", "tracks": tracks}


def legacy_gesture(state: str | None, finger_length_ratio: float) -> dict[str, Any]:
    return {"type": "vision.perception", "kind": "gesture",
            "gesture": {"state": state, "active_finger_length_ratio": float(finger_length_ratio)}}
