"""Robot-voice scene prompts with names filled in by the program.

The robot speaks the description to people, so it should sound like someone
saying what they see, not a report.  Each person gets a numbered box on the
image and the model is asked to call them "1号", "2号"; the numbers are then
replaced with the names face recognition gave those people ("一位朋友" when
unknown).  Small VLMs often ignore a name list in the prompt, but they keep
the numbers they can see, so the names in the spoken text always match the
people in the snapshot and never depend on the model.
"""

from __future__ import annotations

import re
from typing import Any

from vision_service.config import DescriptionConfig
from vision_service.types import Box, PeopleFrame, Person

STRANGERS = ("一位朋友", "另一位朋友", "第三位朋友", "第四位朋友")
BOX_COLOUR = (0, 220, 255)
PERSON_NUMBER = re.compile(r"(\d+)\s*号(?:框)?(?:的人|这个人|那个人|人物)?")


def person_region(person: Person, width: int, height: int) -> Box | None:
    """The body box, else head and shoulders around the face; clipped to the frame."""
    if person.body is not None:
        return person.body.clipped(width, height)
    if person.face is not None:
        face = person.face.box
        return Box(face.x1 - face.width, face.y1 - face.height * 0.5,
                   face.x2 + face.width, face.y2 + face.height * 3).clipped(width, height)
    return None


def spoken_name(person: Person, mention_names: bool) -> str | None:
    if mention_names and person.identity_state == "identified" and person.name:
        return person.name
    return None


def annotate(image: Any, boxes: list[Box]) -> Any:
    """A copy of the image with numbered boxes; the numbers are how the model refers to people."""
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


def who_text(count: int) -> str:
    if count == 1:
        return "图里只有1个人，用黄色框标为1号"
    return f"图里有{count}个人，用黄色框分别标为" + "、".join(f"{number}号" for number in range(1, count + 1))


def scene_request(snapshot: PeopleFrame, people: list[Person],
                  config: DescriptionConfig) -> tuple[str, Any, list[str | None]]:
    """(prompt, image, name per box number) for the whole-scene VLM call."""
    image = snapshot.frame.image
    height, width = image.shape[:2]
    regions = [(person, box) for person in people
               if (box := person_region(person, width, height)) is not None]
    if not regions:
        return config.empty_scene_prompt, image, []
    names = [spoken_name(person, config.mention_names) for person, _box in regions]
    prompt = config.scene_prompt.replace("{who}", who_text(len(regions)))
    return prompt, annotate(image, [box for _person, box in regions]), names


def name_people(text: str, names: list[str | None]) -> str:
    """Replace "1号" etc. with the recognised names; unknown people become "一位朋友", "另一位朋友"…"""
    strangers: dict[int, str] = {}

    def replace(match: re.Match) -> str:
        number = int(match.group(1))
        if 1 <= number <= len(names) and names[number - 1]:
            return names[number - 1]
        if number not in strangers:
            strangers[number] = STRANGERS[min(len(strangers), len(STRANGERS) - 1)]
        return strangers[number]

    return PERSON_NUMBER.sub(replace, text).strip()
