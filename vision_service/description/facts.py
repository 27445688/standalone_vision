"""Structured scene facts in the brain's ``visualllm`` v2 format.

The brain (AnnieHarbor ``room_monitor._visual_facts``) rejects the whole
``facts`` object if any rule below is broken, so ``validate_facts`` mirrors it
exactly and ``build_facts`` shrinks content until it fits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from vision_service.types import Detection, PeopleFrame, Person

CHINESE_LABELS: dict[str, str] = json.loads(
    (Path(__file__).with_name("coco_zh.json")).read_text(encoding="utf-8"))
FACTS_LIMIT = 1100
SUBJECT_KEYS = {"id", "kind", "attributes", "action", "position", "confidence"}
IDENTITY_KEY = "identity"  # only emitted when the brain has agreed to accept it


def validate_facts(value: Any, *, allow_identity: bool = False) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    if not set(value) <= {"subjects", "relations", "uncertainties", "changes"}:
        return False
    subjects = value.get("subjects", [])
    if not isinstance(subjects, list) or len(subjects) > 12:
        return False
    allowed = SUBJECT_KEYS | ({IDENTITY_KEY} if allow_identity else set())
    for item in subjects:
        if (not isinstance(item, dict) or not set(item) <= allowed
                or any(not isinstance(item.get(key), str) for key in ("id", "kind"))
                or not item["id"].strip() or not item["kind"].strip()):
            return False
        if any(key in item and not isinstance(item[key], str) for key in ("action", "position")):
            return False
        if "attributes" in item and (not isinstance(item["attributes"], list) or len(item["attributes"]) > 8
                                     or any(not isinstance(attr, str) for attr in item["attributes"])):
            return False
        if "confidence" in item and (type(item["confidence"]) not in (float, int)
                                     or not 0 <= item["confidence"] <= 1):
            return False
    for name in ("relations", "uncertainties", "changes"):
        items = value.get(name, [])
        if not isinstance(items, list) or len(items) > 16:
            return False
        if name == "relations":
            if any(not isinstance(item, dict) or set(item) != {"subject", "relation", "object"}
                   or any(not isinstance(part, str) for part in item.values()) for item in items):
                return False
        elif any(not isinstance(item, str) for item in items):
            return False
    return len(encode(value)) <= FACTS_LIMIT


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def position_of(center_x: float, width: int, height_ratio: float | None = None) -> str:
    third = center_x / max(1, width)
    side = "画面左侧" if third < 1 / 3 else ("画面中间" if third < 2 / 3 else "画面右侧")
    if height_ratio is None:
        return side
    if height_ratio >= 0.6:
        return side + "近处"
    if height_ratio < 0.3:
        return side + "远处"
    return side


def _person_box(person: Person):
    return person.body or (person.face.box if person.face else None)


def _person_subject(person: Person, width: int, height: int, action: str | None,
                    include_identity: bool) -> dict[str, Any]:
    box = _person_box(person)
    subject: dict[str, Any] = {"id": person.subject_id, "kind": "person",
                               "confidence": round(max(0.0, min(1.0, person.confidence)), 2)}
    if box is not None:
        ratio = box.height / max(1, height) if person.body is not None else None
        subject["position"] = position_of(box.center[0], width, ratio)
    if action:
        subject["action"] = action
    if include_identity and person.identity_state == "identified" and person.name:
        subject[IDENTITY_KEY] = {"name": person.name, "state": "identified", "source": "face"}
    return subject


def object_id(detection: Detection) -> str:
    return f"{detection.label.replace(' ', '_')}_{detection.track_id}"


def _object_subject(detection: Detection, people: list[Person], width: int) -> dict[str, Any]:
    cx, cy = detection.box.center
    holder = next((person for person in people if person.body is not None
                   and person.body.x1 <= cx <= person.body.x2 and person.body.y1 <= cy <= person.body.y2), None)
    position = f"{holder.subject_id}附近" if holder else position_of(cx, width)
    return {"id": object_id(detection), "kind": detection.label, "position": position,
            "confidence": round(max(0.0, min(1.0, detection.confidence)), 2)}


def ordered_people(people: Iterable[Person]) -> list[Person]:
    def size(person: Person) -> float:
        box = _person_box(person)
        return box.area if box is not None else 0.0
    return sorted(people, key=size, reverse=True)


def build_facts(snapshot: PeopleFrame, *, actions: dict[str, str] | None = None,
                previous_people: set[str] | None = None, max_objects: int = 6,
                include_identity: bool = False) -> dict[str, Any]:
    width, height = snapshot.frame.width, snapshot.frame.height
    actions = actions or {}
    people = ordered_people(snapshot.people)[:12]
    subjects = [_person_subject(person, width, height, actions.get(person.subject_id), include_identity)
                for person in people]
    objects = sorted(snapshot.objects, key=lambda item: item.confidence, reverse=True)
    subjects += [_object_subject(item, people, width) for item in objects[:max(0, min(max_objects, 12 - len(subjects)))]]
    current = {person.subject_id for person in snapshot.people}
    changes: list[str] = []
    if previous_people is not None:
        changes += [f"{subject_id}进入画面" for subject_id in sorted(current - previous_people)]
        changes += [f"{subject_id}离开画面" for subject_id in sorted(previous_people - current)]
    facts = {"subjects": subjects, "relations": [], "uncertainties": [], "changes": changes[:16]}
    return fit_budget(facts, allow_identity=include_identity)


def fit_budget(facts: dict[str, Any], *, allow_identity: bool = False) -> dict[str, Any]:
    """Drop the least important content until the brain accepts the facts."""
    facts = json.loads(encode(facts))
    while not validate_facts(facts, allow_identity=allow_identity):
        subjects = facts["subjects"]
        objects = [item for item in subjects if item.get("kind") != "person"]
        if facts["changes"]:
            facts["changes"].pop()
        elif objects:
            subjects.remove(objects[-1])
        elif any("action" in item and len(item["action"]) > 12 for item in subjects):
            for item in subjects:
                if "action" in item:
                    item["action"] = item["action"][:12]
        elif len(subjects) > 1:
            subjects.pop()
        else:
            return {"subjects": [], "relations": [], "uncertainties": [], "changes": []}
    return facts


def template_description(snapshot: PeopleFrame, *, mention_names: bool = True) -> str:
    """A first-person sentence built from perception only, used when the VLM is unavailable."""
    names = [person.name for person in ordered_people(snapshot.people)
             if mention_names and person.identity_state == "identified" and person.name][:4]
    others = len(snapshot.people) - len(names)
    labels: list[str] = []
    for item in sorted(snapshot.objects, key=lambda obj: obj.confidence, reverse=True):
        label = CHINESE_LABELS.get(item.label, item.label)
        if label not in labels:
            labels.append(label)
    if names:
        head = "我看到" + "、".join(names) + (f"，还有另外{others}个人" if others else "")
    elif others:
        head = f"我看到{others}个人"
    else:
        head = "我现在没看到人"
    tail = (f"，旁边能看到{'、'.join(labels[:4])}" if snapshot.people else f"，能看到{'、'.join(labels[:4])}") if labels else ""
    return head + tail + "。"
