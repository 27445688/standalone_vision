"""Per-frame perception: people, faces, identities and objects from one frame."""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import defaultdict
from typing import Any

from vision_service.config import VisionConfig
from vision_service.perception.face_stage import FaceStage, identity_of
from vision_service.perception.fusion import FusionClock, PersonFaceFusion
from vision_service.types import Box, Detection, FaceInfo, Frame, PeopleFrame, Person

logger = logging.getLogger(__name__)


FACE_IN_BODY_OVERLAP = 0.6  # share of a face box that must lie inside the body box
FACE_IN_BODY_UPPER = 0.6    # the face centre must sit in the top part of the body box


def host_body(face: Box, bodies: list[Person]) -> Person | None:
    """The face-less body this face belongs to, if one clearly contains it.

    Fusion leaves a face unlinked when two body boxes overlap and it cannot tell
    whose face it is; reporting the face and the body as two people then turns
    one person into two.  Only bodies without a face are candidates; the one whose
    centre line is closest to the face wins.
    """
    best, best_offset = None, None
    cx, cy = face.center
    for person in bodies:
        body = person.body
        if body is None or face.area <= 0 or face.intersection(body) / face.area < FACE_IN_BODY_OVERLAP:
            continue
        if not body.y1 - 0.1 * body.height <= cy <= body.y1 + FACE_IN_BODY_UPPER * body.height:
            continue
        offset = abs(cx - body.center[0]) / max(1.0, body.width)
        if best_offset is None or offset < best_offset:
            best, best_offset = person, offset
    return best


def unique_names(people: list[Person]) -> list[Person]:
    """One name per frame: when several people carry the same name, only the best match keeps it.

    A visible face beats a name held on a turned-away body; then the closer match
    and the larger face win.  The others become ``pending``; the vote on their own
    face decides later.
    """
    holders: dict[str, list[int]] = defaultdict(list)
    for index, person in enumerate(people):
        if person.name:
            holders[person.name].append(index)
    result = list(people)
    for indices in holders.values():
        if len(indices) < 2:
            continue
        keep = max(indices, key=lambda index: (people[index].face is not None,
                                               people[index].identity_confidence or -1.0,
                                               people[index].face.box.area if people[index].face else 0.0))
        for index in indices:
            if index != keep:
                result[index] = dataclasses.replace(people[index], name=None, identity_state="pending",
                                                    identity_confidence=None)
    return result


def fit_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    scale = min(1.0, max_width / max(1, width), max_height / max(1, height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


class PerceptionPipeline:
    def __init__(self, config: VisionConfig, detector: Any, face_stage: FaceStage | None,
                 fusion: PersonFaceFusion, cv2_module: Any) -> None:
        self.config = config
        self.detector = detector
        self.face_stage = face_stage
        self.fusion = fusion
        self.cv2 = cv2_module
        self._frames = 0
        self._face_tracks: list[Any] = []

    def analysis_image(self, frame: Frame) -> Any:
        size = fit_size(frame.width, frame.height, self.config.analysis.max_width, self.config.analysis.max_height)
        if size == (frame.width, frame.height):
            return frame.image
        return self.cv2.resize(frame.image, size, interpolation=self.cv2.INTER_AREA)

    def process(self, frame: Frame) -> PeopleFrame:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        analysis = self.analysis_image(frame)
        scale_x = frame.width / analysis.shape[1]
        scale_y = frame.height / analysis.shape[0]
        timings["resize"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        people, objects = self.detector.detect(analysis)
        people = [Detection(item.label, item.box.scaled(scale_x, scale_y), item.confidence, item.track_id)
                  for item in people]
        objects = [Detection(item.label, item.box.scaled(scale_x, scale_y), item.confidence, item.track_id)
                   for item in objects]
        timings["detect"] = (time.perf_counter() - started) * 1000

        if self.face_stage is not None and self._frames % max(1, self.config.face.every_n_frames) == 0:
            started = time.perf_counter()
            self._face_tracks = self.face_stage.process(frame, analysis, people)
            timings["face"] = (time.perf_counter() - started) * 1000
        self._frames += 1

        started = time.perf_counter()
        result = PeopleFrame(frame, self._assemble(frame, people), objects,
                             list(self._face_tracks), timings, analysis)
        timings["fuse"] = (time.perf_counter() - started) * 1000
        return result

    def _assemble(self, frame: Frame, people: list[Detection]) -> list[Person]:
        width, height = frame.width, frame.height
        live_faces = {track.track_id: track for track in self._face_tracks if track.state == "tracked"}
        face_rows = []
        for track in live_faces.values():
            name, state, confidence = self._identity(track)
            face_rows.append({"track_id": track.track_id, "bbox_norm": Box.from_xyxy(track.bbox).normalized(width, height),
                              "name": name, "identity_state": state,
                              "identity": {"name": name, "confidence": confidence}})
        person_rows = [{"track_id": item.track_id, "label": "person", "bbox_norm": item.box.normalized(width, height)}
                       for item in people]
        links = self.fusion.update(FusionClock(frame.frame_id, frame.timestamp_ms), face_rows, person_rows)

        result: list[Person] = []
        linked_faces: set[int] = set()
        for item in people:
            link = links.person_links.get(str(item.track_id), {})
            face_id = link.get("face_track_id")
            track = live_faces.get(int(face_id)) if face_id not in (None, "") else None
            if track is not None:
                linked_faces.add(track.track_id)
                name, state, confidence = self._identity(track)
                if state != "identified" and link.get("name"):  # held by fusion for this person
                    name, state, confidence = link["name"], "identified", link.get("identity_confidence")
            elif link.get("name"):
                name, state, confidence = link["name"], "identified", link.get("identity_confidence")
            else:
                name, state, confidence = None, "no_face", None
            result.append(Person(f"person_{item.track_id}", item.track_id, item.box,
                                 self._face_info(track), item.confidence, name, state, confidence))
        for track_id, track in live_faces.items():
            if track_id in linked_faces:
                continue
            name, state, confidence = self._identity(track)
            host = host_body(Box.from_xyxy(track.bbox), [person for person in result if person.face is None])
            if host is not None:  # the body this face sits on: one person, not two
                if state != "identified" and host.name:
                    name, state, confidence = host.name, "identified", host.identity_confidence
                result[result.index(host)] = dataclasses.replace(
                    host, face=self._face_info(track), name=name, identity_state=state, identity_confidence=confidence)
                continue
            result.append(Person(f"face_{track_id}", None, None, self._face_info(track),
                                 float(track.detection_confidence), name, state, confidence))
        return unique_names(result)

    def _identity(self, track: Any) -> tuple[str | None, str, float | None]:
        return identity_of(track, self.face_stage.min_votes if self.face_stage else 4)

    @staticmethod
    def _face_info(track: Any) -> FaceInfo | None:
        if track is None:
            return None
        return FaceInfo(track.track_id, Box.from_xyxy(track.bbox), float(track.detection_confidence), track)
