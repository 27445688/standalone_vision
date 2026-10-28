"""Associate face tracks with same-frame person tracks; hold identity across gaps.

Ported from the v1 Unified runtime. Inputs are plain dicts with ``track_id`` and
``bbox_norm`` (and ``label`` for people, ``name``/``identity``/``identity_state``
for faces).

A name outlives its face in two ways: briefly (``identity_hold_ms``) whatever
happens, and - with ``identity_track_hold_ms`` - for as long as the body stays
tracked on its own, so a recognised person who turns away keeps the name.  The
long hold ends early when the body overlaps another (who is who is no longer
certain), when the same name is recognised on another face, or when this
body's own face settles its vote on someone else or no one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping



def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if isinstance(value, Mapping):
        values = (value.get("x1"), value.get("y1"), value.get("x2"), value.get("y2"))
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        values = value[:4]
    else:
        return None
    numbers = [_number(item) for item in values]
    if any(item is None for item in numbers):
        return None
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(item))) for item in numbers)  # type: ignore[arg-type]
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )


def _identity(face: Mapping[str, Any]) -> tuple[str | None, float | None]:
    identity = face.get("identity") if isinstance(face.get("identity"), Mapping) else {}
    name = str(face.get("name") or identity.get("name") or "").strip() or None
    if name is not None and name.lower() in {"unknown", "none", "-"}:
        name = None
    confidence = _number(identity.get("confidence"))
    if confidence is None:
        confidence = _number(face.get("confidence"))
    return name, confidence


@dataclass(slots=True)
class FusionResult:
    entities: list[dict[str, Any]]
    face_links: dict[str, dict[str, Any]]
    person_links: dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class FusionClock:
    """The frame identity fusion needs: id, time and a camera label for entity ids."""

    frame_id: int
    captured_at_ms: int
    camera_id: str = "camera"


class PersonFaceFusion:
    """One-to-one face/person association with explicit ambiguity rejection."""

    def __init__(
        self,
        *,
        minimum_score: float = 0.58,
        ambiguity_margin: float = 0.08,
        upper_body_limit: float = 0.62,
        identity_hold_frames: int | None = None,
        identity_hold_ms: int = 3000,
        entity_rebind_iou: float = 0.35,
        entity_rebind_margin: float = 0.08,
        identity_track_hold_ms: int = 0,
        crowd_iou: float = 0.3,
    ) -> None:
        self.minimum_score = max(0.0, min(1.0, float(minimum_score)))
        self.ambiguity_margin = max(0.0, float(ambiguity_margin))
        self.upper_body_limit = max(0.1, min(1.0, float(upper_body_limit)))
        self.identity_hold_frames = (
            max(0, int(identity_hold_frames))
            if identity_hold_frames is not None
            else None
        )
        self.identity_hold_ms = max(0, int(identity_hold_ms))
        self.entity_rebind_iou = max(0.0, min(1.0, float(entity_rebind_iou)))
        self.entity_rebind_margin = max(0.0, float(entity_rebind_margin))
        self.identity_track_hold_ms = max(0, int(identity_track_hold_ms))
        self.crowd_iou = max(0.0, min(1.0, float(crowd_iou)))
        self._memory: dict[str, dict[str, Any]] = {}
        self._next_entity_id = 1

    @staticmethod
    def _track_key(track: Mapping[str, Any]) -> str:
        return str(track.get("track_id") or track.get("id") or "")

    def _score(
        self,
        face: Mapping[str, Any],
        person: Mapping[str, Any],
    ) -> float | None:
        face_box = _bbox(face.get("bbox_norm"))
        person_box = _bbox(person.get("bbox_norm"))
        if face_box is None or person_box is None:
            return None
        face_area = _area(face_box)
        person_area = _area(person_box)
        if face_area <= 0.0 or person_area <= 0.0 or face_area > person_area * 0.5:
            return None
        face_center_x = (face_box[0] + face_box[2]) / 2.0
        face_center_y = (face_box[1] + face_box[3]) / 2.0
        person_width = max(1e-6, person_box[2] - person_box[0])
        person_height = max(1e-6, person_box[3] - person_box[1])
        horizontal_padding = person_width * 0.06
        vertical_ratio = (face_center_y - person_box[1]) / person_height
        if not (
            person_box[0] - horizontal_padding
            <= face_center_x
            <= person_box[2] + horizontal_padding
            and -0.08 <= vertical_ratio <= self.upper_body_limit
        ):
            return None
        containment = _intersection(face_box, person_box) / face_area
        if containment < 0.55:
            return None
        horizontal = 1.0 - min(
            1.0,
            abs(face_center_x - (person_box[0] + person_box[2]) / 2.0)
            / max(person_width * 0.55, 1e-6),
        )
        upper_prior = 1.0 - min(1.0, abs(vertical_ratio - 0.18) / 0.44)
        person_key = self._track_key(person)
        face_key = self._track_key(face)
        continuity = 1.0 if self._memory.get(person_key, {}).get("face_track_id") == face_key else 0.0
        score = containment * 0.45 + horizontal * 0.20 + upper_prior * 0.20 + continuity * 0.15
        return max(0.0, min(1.0, score))

    def _new_memory(self, packet: "FusionClock", person_box: Any) -> dict[str, Any]:
        memory = {
            "entity_id": f"person:{packet.camera_id}:{self._next_entity_id}",
            "person_bbox": person_box,
            "face_track_id": None,
            "name": None,
            "identity_confidence": None,
            "last_identity_frame_id": -10**9,
            "last_identity_at_ms": -10**12,
            "last_person_frame_id": packet.frame_id,
            "last_person_at_ms": packet.captured_at_ms,
        }
        self._next_entity_id += 1
        return memory

    def _memory_expired(
        self,
        packet: "FusionClock",
        memory: Mapping[str, Any],
        *,
        identity: bool,
    ) -> bool:
        prefix = "last_identity" if identity else "last_person"
        age_ms = packet.captured_at_ms - int(memory.get(f"{prefix}_at_ms", -10**12))
        if age_ms > self.identity_hold_ms:
            return True
        if self.identity_hold_frames is None:
            return False
        age_frames = packet.frame_id - int(
            memory.get(f"{prefix}_frame_id", -10**9)
        )
        return age_frames > self.identity_hold_frames

    def _tracked_name_fresh(self, packet: "FusionClock", memory: Mapping[str, Any]) -> bool:
        """Within the long hold for a body whose face is out of sight."""
        age_ms = packet.captured_at_ms - int(memory.get("last_identity_at_ms", -10**12))
        return self.identity_track_hold_ms > 0 and age_ms <= self.identity_track_hold_ms

    def _crowded(self, people: list[dict[str, Any]]) -> set[str]:
        """Keys of people whose box overlaps another person's by ``crowd_iou`` or more."""
        boxes = [(self._track_key(person), _bbox(person.get("bbox_norm"))) for person in people]
        crowded: set[str] = set()
        for index, (key, box) in enumerate(boxes):
            for other_key, other in boxes[index + 1:]:
                if box is None or other is None:
                    continue
                inter = _intersection(box, other)
                union = _area(box) + _area(other) - inter
                if union > 0 and inter / union >= self.crowd_iou:
                    crowded.update((key, other_key))
        return crowded

    def _bind_person_memories(
        self,
        packet: "FusionClock",
        people: list[dict[str, Any]],
    ) -> None:
        # Reserve every still-visible ID before considering new IDs. A new
        # detection must not steal a later entry's live identity memory.
        live_keys = {self._track_key(person) for person in people}
        claimed_entity_ids: set[str] = set()
        for person in people:
            person_key = self._track_key(person)
            person_box = _bbox(person.get("bbox_norm"))
            memory = self._memory.get(person_key)
            if memory is None and person_box is not None:
                candidates: list[tuple[float, str, dict[str, Any]]] = []
                for old_key, old_memory in self._memory.items():
                    if old_key in live_keys:
                        continue
                    entity_id = str(old_memory.get("entity_id") or "")
                    if entity_id and entity_id in claimed_entity_ids:
                        continue
                    old_box = _bbox(old_memory.get("person_bbox"))
                    if self._memory_expired(
                        packet, old_memory, identity=False
                    ) or old_box is None:
                        continue
                    union = _area(person_box) + _area(old_box) - _intersection(person_box, old_box)
                    iou = _intersection(person_box, old_box) / max(union, 1e-9)
                    candidates.append((iou, old_key, old_memory))
                candidates.sort(reverse=True, key=lambda item: item[0])
                if candidates and candidates[0][0] >= self.entity_rebind_iou:
                    runner_up = candidates[1][0] if len(candidates) > 1 else -1.0
                    if candidates[0][0] - runner_up >= self.entity_rebind_margin:
                        _iou, old_key, memory = candidates[0]
                        self._memory.pop(old_key, None)
            if memory is None:
                memory = self._new_memory(packet, person.get("bbox_norm"))
            memory["person_bbox"] = person.get("bbox_norm")
            memory["last_person_frame_id"] = packet.frame_id
            memory["last_person_at_ms"] = packet.captured_at_ms
            self._memory[person_key] = memory
            entity_id = str(memory.get("entity_id") or "")
            if entity_id:
                claimed_entity_ids.add(entity_id)

    def update(
        self,
        packet: "FusionClock",
        face_tracks: Iterable[Mapping[str, Any]],
        object_tracks: Iterable[Mapping[str, Any]],
    ) -> FusionResult:
        faces = [dict(item) for item in face_tracks if self._track_key(item)]
        people = [
            dict(item)
            for item in object_tracks
            if self._track_key(item)
            and str(item.get("label") or item.get("class") or "").strip().lower()
            == "person"
            and item.get("fresh", True) is not False
        ]
        self._bind_person_memories(packet, people)
        edges: list[tuple[float, str, str, dict[str, Any], dict[str, Any]]] = []
        by_face: dict[str, list[float]] = {}
        by_person: dict[str, list[float]] = {}
        for face in faces:
            face_key = self._track_key(face)
            for person in people:
                person_key = self._track_key(person)
                score = self._score(face, person)
                if score is None:
                    continue
                edges.append((score, face_key, person_key, face, person))
                by_face.setdefault(face_key, []).append(score)
                by_person.setdefault(person_key, []).append(score)
        for scores in (*by_face.values(), *by_person.values()):
            scores.sort(reverse=True)

        used_faces: set[str] = set()
        used_people: set[str] = set()
        matches: dict[str, tuple[float, dict[str, Any], dict[str, Any]]] = {}
        for score, face_key, person_key, face, person in sorted(edges, reverse=True, key=lambda item: item[0]):
            if score < self.minimum_score or face_key in used_faces or person_key in used_people:
                continue
            face_scores = by_face[face_key]
            person_scores = by_person[person_key]
            face_ambiguous = len(face_scores) > 1 and score - face_scores[1] < self.ambiguity_margin
            person_ambiguous = len(person_scores) > 1 and score - person_scores[1] < self.ambiguity_margin
            if face_ambiguous or person_ambiguous:
                continue
            used_faces.add(face_key)
            used_people.add(person_key)
            matches[person_key] = (score, face, person)

        fresh_owners = {self._track_key(face): person_key
                        for person_key, (_score, face, _person) in matches.items()}
        held_owners: dict[str, list[str]] = {}
        for person_key, memory in self._memory.items():
            face_key = str(memory.get("face_track_id") or "")
            if face_key and person_key not in matches and not self._memory_expired(packet, memory, identity=True):
                held_owners.setdefault(face_key, []).append(person_key)
        for face_key, owners in held_owners.items():
            # A fresh match is authoritative. Otherwise conflicting held
            # owners are ambiguous; neither may claim the current face.
            if face_key not in fresh_owners and len(owners) == 1:
                continue
            for person_key in owners:
                self._memory[person_key].update({"face_track_id": None, "name": None,
                    "identity_confidence": None})

        fresh_names = {name for _score, face, _person in matches.values() for name in (_identity(face)[0],) if name}
        crowded = self._crowded(people)
        entities: list[dict[str, Any]] = []
        face_links: dict[str, dict[str, Any]] = {}
        person_links: dict[str, dict[str, Any]] = {}
        live_person_keys = {self._track_key(person) for person in people}
        for person in people:
            person_key = self._track_key(person)
            match = matches.get(person_key)
            if match is not None:
                score, face, _ = match
                face_key = self._track_key(face)
                name, confidence = _identity(face)
                memory = self._memory[person_key]
                still_voting = face.get("identity_state") == "pending" and self._tracked_name_fresh(packet, memory)
                if name is None and memory.get("name") and memory["name"] not in fresh_names and (
                        not self._memory_expired(packet, memory, identity=True) or still_voting):
                    # The face is visible but its vote is not settled (angle, blur, or it has just
                    # turned back): keep the name this person had instead of dropping it.
                    memory["face_track_id"] = face_key
                    name = memory["name"]
                    confidence = _number(memory.get("identity_confidence"))
                    identity_state = "held"
                else:
                    memory.update(
                        {
                            "face_track_id": face_key,
                            "name": name,
                            "identity_confidence": confidence,
                            "last_identity_frame_id": packet.frame_id,
                            "last_identity_at_ms": packet.captured_at_ms,
                        }
                    )
                    identity_state = "identified" if name else "unknown"
                face_bbox = _bbox(face.get("bbox_norm"))
                association_score: float | None = round(score, 6)
            else:
                memory = self._memory.get(person_key, {})
                if memory.get("name") in fresh_names:  # recognised on another face right now
                    memory.update({"face_track_id": None, "name": None, "identity_confidence": None})
                if not self._memory_expired(packet, memory, identity=True):
                    face_key = str(memory.get("face_track_id") or "") or None
                    name = memory.get("name")
                    confidence = _number(memory.get("identity_confidence"))
                    identity_state = "held" if name else "unknown"
                elif memory.get("name") and person_key not in crowded and self._tracked_name_fresh(packet, memory):
                    # Face out of sight (turned away) while the body is tracked on its own.
                    face_key, name = None, memory["name"]
                    confidence = _number(memory.get("identity_confidence"))
                    identity_state = "held"
                else:
                    memory.update(
                        {
                            "face_track_id": None,
                            "name": None,
                            "identity_confidence": None,
                        }
                    )
                    face_key, name, confidence = None, None, None
                    identity_state = "unknown"
                face_bbox = None
                association_score = None
            link = {
                "entity_id": memory.get("entity_id")
                or f"person:{packet.camera_id}:{person_key}",
                "person_track_id": person.get("track_id"),
                "face_track_id": face_key,
                "name": name,
                "identity_confidence": confidence,
                "identity_state": identity_state,
                "association_score": association_score,
            }
            person_links[person_key] = dict(link)
            if face_key:
                face_links[str(face_key)] = dict(link)
            entity = {
                **link,
                "camera_id": packet.camera_id,
                "frame_id": packet.frame_id,
                "captured_at_ms": packet.captured_at_ms,
                "bbox_norm": person.get("bbox_norm"),
                "person_bbox_norm": person.get("bbox_norm"),
                "face_bbox_norm": list(face_bbox) if face_bbox is not None else None,
                "confidence": person.get("confidence"),
                "state": "tracking",
            }
            entities.append(entity)

        for key in list(self._memory):
            if key not in live_person_keys and self._memory_expired(
                packet, self._memory[key], identity=False
            ):
                self._memory.pop(key, None)
        return FusionResult(entities, face_links, person_links)
