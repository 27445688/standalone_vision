"""Bind names to what the vision model writes, without the model ever seeing a name.

Recognised people (named by the local face library, including people whose face
is turned away but whose body track still carries the name) get a numbered
magenta box on a copy of the frame.  The model is asked to follow its first
mention of a boxed person with ``【number】``; ``bind_names`` turns the first tag
of each number into ``（name）`` and drops the rest.  Anyone the model did not tag
is listed in a closing sentence with their side of the picture, so a name is
never lost and never attached to the wrong words by guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from vision_service.description.observations import person_region, position_of
from vision_service.types import Box, Person

MARK_BGR = (255, 0, 255)  # the prompt calls it 紫色
SIDES = {"left": "画面左边", "center": "画面中间", "right": "画面右边"}
SENTENCE_ENDS = "。！？；!?"
_TAG = re.compile(r"[【\[〔［]\s*(\d{1,2})\s*[】\]〕］]")
_MARKUP = re.compile(r"[*#`]+")
_BULLET = re.compile(r"^\s*(?:[-•·]|\d+[.、)）])\s*")


@dataclass(frozen=True, slots=True)
class Mark:
    number: int
    subject_id: str
    name: str
    box: Box
    side: str  # 画面左边 / 画面中间 / 画面右边


def choose_marks(people: list[Person], width: int, height: int, limit: int) -> list[Mark]:
    """Named people, the ``limit`` largest, numbered from left to right."""
    named = []
    for person in people:
        if not person.name or person.identity_state != "identified":
            continue
        region = person_region(person, width, height)
        if region is not None and region.is_valid():
            named.append((person, region))
    named = sorted(named, key=lambda item: item[1].area, reverse=True)[:max(0, limit)]
    named.sort(key=lambda item: item[1].center[0])
    return [Mark(number, person.subject_id, person.name, region,
                 SIDES[position_of(region, width, height)["side"]])
            for number, (person, region) in enumerate(named, start=1)]


def draw_marks(cv2: Any, image: Any, marks: list[Mark]) -> Any:
    """A copy of ``image`` with each mark's box and number; ``image`` itself when there are none."""
    if not marks:
        return image
    canvas = image.copy()
    width = canvas.shape[1]
    thickness = max(2, round(width / 640))
    scale = max(0.5, width / 2100)
    pad = thickness + 2
    for mark in marks:
        box = mark.box.to_int()
        x1, y1 = box["x1"], box["y1"]
        cv2.rectangle(canvas, (x1, y1), (box["x2"], box["y2"]), MARK_BGR, thickness)
        label = str(mark.number)
        (text_width, text_height), _baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = y1 - text_height - 2 * pad
        if top < 0:  # no room above the box: label inside its top-left corner
            top = y1
        cv2.rectangle(canvas, (x1, top), (x1 + text_width + 2 * pad, top + text_height + 2 * pad), MARK_BGR, -1)
        cv2.putText(canvas, label, (x1 + pad, top + text_height + pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


def bind_names(text: str, marks: list[Mark]) -> tuple[str, set[int]]:
    """Replace the first ``【n】`` of each mark with ``（name）``; drop repeats and unknown numbers."""
    names = {mark.number: mark.name for mark in marks}
    used: set[int] = set()

    def replace(match: re.Match) -> str:
        number = int(match.group(1))
        if number in names and number not in used:
            used.add(number)
            return f"（{names[number]}）"
        return ""

    return _TAG.sub(replace, text or ""), used


def names_sentence(marks: list[Mark]) -> str:
    if not marks:
        return ""
    return "认出的人：" + "，".join(f"{mark.name}在{mark.side}" for mark in marks) + "。"


def complete_sentences(text: str) -> str:
    """The text up to its last sentence end; empty when no sentence is complete."""
    end = max(text.rfind(mark) for mark in SENTENCE_ENDS)
    return text[:end + 1] if end >= 0 else ""


def finish(text: str, max_chars: int) -> str:
    """One paragraph without markup, at most ``max_chars``, cut at a sentence end when it is too long."""
    lines = [_BULLET.sub("", _MARKUP.sub("", line)).strip() for line in (text or "").splitlines()]
    lines = [line for line in lines if line]
    joined = "".join(line if line[-1] in SENTENCE_ENDS + "，,、：:" else line + "。" for line in lines[:-1])
    joined = " ".join((joined + (lines[-1] if lines else "")).split()).strip("\"“”' ")
    if len(joined) <= max_chars:
        return joined
    head = joined[:max(0, max_chars)]
    return complete_sentences(head) or head.rstrip("，,、；;：: ")
