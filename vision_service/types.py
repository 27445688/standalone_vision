"""Value types shared by every module.  Pixel boxes are in source-frame pixels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_xyxy(cls, values: Iterable[Any]) -> "Box":
        x1, y1, x2, y2 = (float(item) for item in list(values)[:4])
        return cls(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5

    def is_valid(self) -> bool:
        values = (self.x1, self.y1, self.x2, self.y2)
        return all(math.isfinite(value) for value in values) and self.x2 > self.x1 and self.y2 > self.y1

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def translated(self, dx: float, dy: float) -> "Box":
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def clipped(self, width: int, height: int) -> "Box":
        return Box(min(max(self.x1, 0.0), width), min(max(self.y1, 0.0), height),
                   min(max(self.x2, 0.0), width), min(max(self.y2, 0.0), height))

    def to_int(self) -> dict[str, int]:
        return {"x1": int(round(self.x1)), "y1": int(round(self.y1)),
                "x2": int(round(self.x2)), "y2": int(round(self.y2))}

    def int_area(self) -> int:
        box = self.to_int()
        return max(0, box["x2"] - box["x1"]) * max(0, box["y2"] - box["y1"])

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        w, h = max(1, width), max(1, height)
        return (min(1.0, max(0.0, self.x1 / w)), min(1.0, max(0.0, self.y1 / h)),
                min(1.0, max(0.0, self.x2 / w)), min(1.0, max(0.0, self.y2 / h)))

    def intersection(self, other: "Box") -> float:
        return (max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
                * max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1)))

    def iou(self, other: "Box") -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass(frozen=True, slots=True)
class Frame:
    """One decoded BGR frame. ``timestamp_ms`` is the receive-side Unix time."""

    frame_id: int
    timestamp_ms: int
    image: Any

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass(slots=True)
class Detection:
    """A tracked detector output in source pixels."""

    label: str
    box: Box
    confidence: float
    track_id: int | None = None


@dataclass(slots=True)
class FaceInfo:
    track_id: int
    box: Box
    confidence: float
    raw: Any = None  # backend track object, for alignment/expression


@dataclass(slots=True)
class Person:
    """One person in one frame: a body track, a face track, or both."""

    subject_id: str
    person_track_id: int | None
    body: Box | None
    face: FaceInfo | None
    confidence: float
    name: str | None = None
    identity_state: str = "no_face"  # identified | pending | unknown | no_face
    identity_confidence: float | None = None


@dataclass(slots=True)
class PeopleFrame:
    """Everything the perception pipeline knows about one frame."""

    frame: Frame
    people: list[Person]
    objects: list[Detection] = field(default_factory=list)
    face_tracks: list[Any] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    analysis_image: Any = None  # the resized image detectors ran on

    def find(self, subject_id: str) -> Person | None:
        return next((person for person in self.people if person.subject_id == subject_id), None)
