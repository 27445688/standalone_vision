"""Robot-voice scene prompts.

The robot speaks the description to people, so it is written in the first
person ("我看到张三坐在桌前…").  The scene image gets a numbered box per person
and the prompt says who each number is ("1号（左边，离我比较近）是张三"), so the
VLM can call recognised people by name while the name itself always comes from
face recognition, never from the model.
"""

from __future__ import annotations

import re
from typing import Any

from vision_service.config import DescriptionConfig
from vision_service.types import Box, PeopleFrame, Person

STRANGER = "一位朋友"
BOX_COLOUR = (0, 220, 255)
NUMBER_LEAK = re.compile(r"\d+\s*号框?\s*(?:是|的)?")


def person_region(person: Person, width: int, height: int) -> Box | None:
    """The body box, else head and shoulders around the face; clipped to the frame."""
    if person.body is not None:
        return person.body.clipped(width, height)
    if person.face is not None:
        face = person.face.box
        return Box(face.x1 - face.width, face.y1 - face.height * 0.5,
                   face.x2 + face.width, face.y2 + face.height * 3).clipped(width, height)
    return None


def spoken_position(box: Box, width: int, height: int) -> str:
    third = box.center[0] / max(1, width)
    side = "左边" if third < 1 / 3 else ("中间" if third < 2 / 3 else "右边")
    ratio = box.height / max(1, height)
    if ratio >= 0.6:
        return side + "，离我比较近"
    if ratio < 0.3:
        return side + "，离我比较远"
    return side


def spoken_name(person: Person, mention_names: bool) -> str | None:
    if mention_names and person.identity_state == "identified" and person.name:
        return person.name
    return None


def annotate(image: Any, boxes: list[Box]) -> Any:
    """A copy of the image with numbered boxes; the numbers match the prompt's roster."""
    import cv2

    out = image.copy()
    width = image.shape[1]
    thickness, tag = max(3, width // 300), max(36, width // 25)
    for number, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = (int(value) for value in (box.x1, box.y1, box.x2, box.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOUR, thickness)
        cv2.rectangle(out, (x1, y1), (x1 + tag, y1 + tag), BOX_COLOUR, -1)
        cv2.putText(out, str(number), (x1 + tag // 5, y1 + tag * 4 // 5), cv2.FONT_HERSHEY_SIMPLEX,
                    tag / 32, (0, 0, 0), max(2, tag // 12))
    return out


def scene_request(snapshot: PeopleFrame, people: list[Person], config: DescriptionConfig) -> tuple[str, Any]:
    """(prompt, image) for the whole-scene VLM call."""
    image = snapshot.frame.image
    height, width = image.shape[:2]
    regions = [(person, box) for person in people
               if (box := person_region(person, width, height)) is not None]
    if not regions:
        return config.empty_scene_prompt, image
    roster = "；".join(
        f"{number}号（{spoken_position(box, width, height)}）是{spoken_name(person, config.mention_names) or STRANGER}"
        for number, (person, box) in enumerate(regions, 1))
    return config.scene_prompt.replace("{people}", roster), annotate(image, [box for _person, box in regions])


def clean_spoken(text: str) -> str:
    """Drop box numbers the model sometimes repeats ("1号是张三" -> "张三")."""
    return NUMBER_LEAK.sub("", text).strip()
