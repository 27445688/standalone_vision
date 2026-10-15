"""Optional local debug window: people, faces, names and the gaze target."""

from __future__ import annotations

from typing import Any

from vision_service.gaze.controller import GazeDecision
from vision_service.types import PeopleFrame

BODY = (80, 200, 80)
FACE = (0, 200, 255)
TARGET = (255, 0, 255)


class Preview:
    def __init__(self, cv2_module: Any, max_width: int, title: str = "Vision Service") -> None:
        self.cv2 = cv2_module
        self.max_width = max(320, int(max_width))
        self.title = title

    def show(self, people: PeopleFrame, gaze: GazeDecision) -> bool:
        """Draw and show one frame; returns False when the user pressed q/Esc."""
        cv2 = self.cv2
        image = people.frame.image.copy()
        target = gaze.subject_id
        for person in people.people:
            chosen = person.subject_id == target
            if person.body is not None:
                box = person.body.to_int()
                cv2.rectangle(image, (box["x1"], box["y1"]), (box["x2"], box["y2"]), TARGET if chosen else BODY, 4 if chosen else 2)
            if person.face is not None:
                box = person.face.box.to_int()
                cv2.rectangle(image, (box["x1"], box["y1"]), (box["x2"], box["y2"]), TARGET if chosen else FACE, 3)
            anchor = (person.body or (person.face.box if person.face else None))
            if anchor is not None:
                label = f"{person.subject_id} {person.name or person.identity_state}"
                origin = anchor.to_int()
                cv2.putText(image, label, (origin["x1"], max(20, origin["y1"] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, TARGET if chosen else BODY, 2)
        cv2.putText(image, f"gaze {gaze.mode}/{gaze.state} {gaze.subject_id or '-'}", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, TARGET, 2)
        height, width = image.shape[:2]
        if width > self.max_width:
            image = cv2.resize(image, (self.max_width, int(height * self.max_width / width)))
        cv2.imshow(self.title, image)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"), 27)

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(self.title)
        except Exception:
            pass
