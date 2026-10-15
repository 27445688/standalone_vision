"""Small builders for people frames used across tests."""

from __future__ import annotations

import numpy as np

from vision_service.types import Box, Detection, FaceInfo, Frame, PeopleFrame, Person


def frame(frame_id: int = 1, timestamp_ms: int = 1_000_000, width: int = 1920, height: int = 1080) -> Frame:
    return Frame(frame_id, timestamp_ms, np.zeros((height, width, 3), np.uint8))


def person(track_id: int | None, body: tuple | None, face: tuple | None = None, *, name: str | None = None,
           state: str | None = None, face_id: int | None = None, confidence: float = 0.9) -> Person:
    face_info = FaceInfo(face_id if face_id is not None else (track_id or 0) + 100, Box(*face), 0.95) if face else None
    if state is None:
        state = "identified" if name else ("unknown" if face else "no_face")
    subject = f"person_{track_id}" if track_id is not None else f"face_{face_info.track_id}"
    return Person(subject, track_id, Box(*body) if body else None, face_info, confidence, name, state,
                  0.8 if name else None)


def people_frame(people: list[Person], objects: list[Detection] | None = None, **frame_kwargs) -> PeopleFrame:
    return PeopleFrame(frame(**frame_kwargs), people, objects or [])
