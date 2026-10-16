"""Structured scene observations (``observations`` v1) for a second-pass language model.

The vision side only observes; a larger model on the brain side turns this
into speech.  The contract is built for stable parsing:

* every key is always present (``None`` / ``[]`` when there is nothing);
* every person is keyed by the same ``subject_id`` as in ``vision.people`` and
  everything in one message comes from one frame (people, positions, gaze,
  expression, and the crops the VLM answered about);
* positions are enums from the robot's point of view (image left = the robot's
  left) plus the normalised box, with a ready-made Chinese phrase;
* what a person does and holds comes from a crop of that person only, and
  negative or unsure answers ("没拿东西", "看不清") are dropped, so a missing
  value means "nothing worth saying", never "nothing there";
* ``action`` is a label from a fixed vocabulary, smoothed across rounds (see
  ``actions``); the model's own wording is kept in ``action_detail``.

``description`` is assembled from the same fields: one sentence per person,
led by that person's label (name, else "一位朋友"/"另一位朋友").
"""

from __future__ import annotations

import re
from typing import Any

from vision_service.types import Box, PeopleFrame, Person

VERSION = 1
STRANGERS = ("一位朋友", "另一位朋友", "第三位朋友", "第四位朋友")
SIDE_TEXT = {"left": "左边", "center": "正前方", "right": "右边"}
NEGATIVE = re.compile(r"没(?:有)?(?:拿|明显|什么|看到|动作|东西)|空手|看不(?:清|到|出)|不(?:清楚|确定|太清|明显)|"
                      r"无法|似乎没|好像没|未(?:拿|见)|^无$|^没有$")
# The surroundings answer sometimes describes the person too ("人物坐桌前", "穿着黑色衣服的人");
# that belongs to people[], so such clauses are dropped from ``environment``.
PERSON_CLAUSE = re.compile(r"人物|有人|的人|男人|女人|男子|女子|他|她|戴着?|穿着?|坐(?:在|着)|站(?:在|着)|专注|^人")
ANSWER_LABEL = re.compile(r"^(?:在做|做|动作)\s*[：:]\s*")
HOLDING_SPLIT = re.compile(r"(?:拿着|手里)\s*[：:]")
ITEM_COLOUR = re.compile(r"^(?P<item>[^，,、]+)[，,、]\s*(?P<colour>[一-龥]{1,3}色)$")


def keep_positive(text: str) -> str:
    """Drop clauses that say something is absent or unclear."""
    clauses = [clause.strip() for clause in re.split(r"[，,。；;！!？?]", text or "")]
    return "，".join(clause for clause in clauses if clause and not NEGATIVE.search(clause))


def scene_only(text: str) -> str:
    """Drop clauses of the surroundings answer that are about a person."""
    clauses = [clause.strip() for clause in re.split(r"[，,。；;！!？?]", text or "")]
    return "，".join(clause for clause in clauses if clause and not PERSON_CLAUSE.search(clause))


def parse_person_answer(text: str) -> tuple[str | None, str | None]:
    """'在做：坐着看电脑 拿着：手机，黑色' -> ('坐着看电脑', '黑色的手机')."""
    parts = HOLDING_SPLIT.split(text or "", maxsplit=1)
    action = keep_positive(ANSWER_LABEL.sub("", parts[0].strip()))
    holding = keep_positive(parts[1]) if len(parts) > 1 else ""
    match = ITEM_COLOUR.match(holding)
    if match:
        holding = f"{match['colour']}的{match['item']}"
    return action or None, holding or None


def person_region(person: Person, width: int, height: int) -> Box | None:
    """The body box, else head and shoulders around the face; clipped to the frame."""
    if person.body is not None:
        return person.body.clipped(width, height)
    if person.face is not None:
        face = person.face.box
        return Box(face.x1 - face.width, face.y1 - face.height * 0.5,
                   face.x2 + face.width, face.y2 + face.height * 3).clipped(width, height)
    return None


def position_of(box: Box, width: int, height: int) -> dict[str, Any]:
    """{side, distance, text, bbox_norm} from the robot's point of view."""
    third = box.center[0] / max(1, width)
    ratio = box.height / max(1, height)
    side = "left" if third < 1 / 3 else ("right" if third > 2 / 3 else "center")
    distance = "near" if ratio >= 0.6 else ("far" if ratio < 0.3 else "middle")
    if side == "center" and distance == "near":
        text = "在我面前"
    else:
        text = f"在{SIDE_TEXT[side]}" + {"near": "，离我比较近", "far": "，离我比较远", "middle": ""}[distance]
    return {"side": side, "distance": distance, "text": text,
            "bbox_norm": [round(value, 4) for value in box.normalized(width, height)]}


def labels_for(people: list[Person], mention_names: bool) -> dict[str, tuple[str, str | None]]:
    """subject_id -> (label used in sentences, recognised name or None)."""
    labels: dict[str, tuple[str, str | None]] = {}
    strangers = 0
    for person in people:
        name = person.name if mention_names and person.identity_state == "identified" and person.name else None
        if name is None:
            label, strangers = STRANGERS[min(strangers, len(STRANGERS) - 1)], strangers + 1
        else:
            label = name
        labels[person.subject_id] = (label, name)
    return labels


def _objects(snapshot: PeopleFrame, people: list[Person], labels: dict[str, tuple[str, str | None]],
             names: dict[str, str], limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    width, height = snapshot.frame.width, snapshot.frame.height
    for item in sorted(snapshot.objects, key=lambda detection: detection.confidence, reverse=True):
        cx, cy = item.box.center
        holder = next((person for person in people if person.body is not None
                       and person.body.x1 <= cx <= person.body.x2 and person.body.y1 <= cy <= person.body.y2), None)
        name = names.get(item.label, item.label)
        near = holder.subject_id if holder is not None else None
        if (name, near) in seen:
            continue
        seen.add((name, near))
        position = position_of(item.box.clipped(width, height), width, height)
        rows.append({"name": name, "near_subject_id": near, "near_label": labels[near][0] if near else None,
                     "side": position["side"], "bbox_norm": position["bbox_norm"],
                     "confidence": round(float(item.confidence), 2)})
        if len(rows) >= limit:
            break
    return rows


def build_observations(snapshot: PeopleFrame, people: list[Person], *,
                       answers: dict[str, tuple[str | None, ...]] | None = None,
                       environment: str | None = None, looking_at: str | None = None,
                       expressions: dict[str, str] | None = None, previous: dict[str, str] | None = None,
                       mention_names: bool = True, object_names: dict[str, str] | None = None,
                       max_objects: int = 6) -> dict[str, Any]:
    """The v1 payload; ``previous`` maps the last message's subject_ids to their labels."""
    width, height = snapshot.frame.width, snapshot.frame.height
    answers, expressions = answers or {}, expressions or {}
    labels = labels_for(people, mention_names)
    rows = []
    for person in people:
        label, name = labels[person.subject_id]
        box = person_region(person, width, height)
        action, holding, detail = (tuple(answers.get(person.subject_id, ())) + (None, None, None))[:3]
        rows.append({
            "subject_id": person.subject_id,
            "label": label,
            "name": name,
            "known": name is not None,
            "identity_state": person.identity_state,
            "identity_confidence": None if person.identity_confidence is None else round(person.identity_confidence, 4),
            "position": position_of(box, width, height) if box is not None else None,
            "action": action,
            "action_detail": detail,
            "holding": holding,
            "expression": expressions.get(person.subject_id),
            "is_gaze_target": person.subject_id == looking_at,
        })
    changes: list[dict[str, Any]] = []
    if previous is not None:
        changes += [{"type": "appeared", "subject_id": person.subject_id, "label": labels[person.subject_id][0]}
                    for person in people if person.subject_id not in previous]
        current = {person.subject_id for person in people}
        changes += [{"type": "left", "subject_id": subject_id, "label": label}
                    for subject_id, label in previous.items() if subject_id not in current]
    return {
        "version": VERSION,
        "people_count": len(snapshot.people),
        "looking_at": looking_at if any(person.subject_id == looking_at for person in people) else None,
        "people": rows,
        "environment": scene_only(keep_positive(environment or "")) or None,
        "objects": _objects(snapshot, people, labels, object_names or {}, max_objects),
        "changes": changes,
    }


def compose_description(observations: dict[str, Any], max_chars: int = 240) -> str:
    """One sentence per person, each led by the person's label; then the surroundings."""
    sentences = [f"{change['label']}刚出现。" for change in observations["changes"] if change["type"] == "appeared"]
    for row in observations["people"]:
        parts = [row["label"] + (row["position"]["text"] if row["position"] else "")]
        if row["action"]:
            parts.append(row["action"])
        if row["holding"]:
            parts.append(f"手里拿着{row['holding']}")
        sentences.append("，".join(parts) + "。")
    if not observations["people"]:
        sentences.append("现在没看到人。")
    if observations["environment"]:
        sentences.append(f"周围是{observations['environment']}。")
    elif observations["objects"]:
        sentences.append("能看到" + "、".join(dict.fromkeys(item["name"] for item in observations["objects"])) + "。")
    return "".join(sentences)[:max_chars]
