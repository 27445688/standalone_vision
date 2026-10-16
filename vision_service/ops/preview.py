"""Optional local debug window: people, faces, names, the gaze target and face registration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vision_service.gaze.controller import GazeDecision
from vision_service.types import PeopleFrame

BODY = (80, 200, 80)
FACE = (0, 200, 255)
TARGET = (255, 0, 255)
CAPTURE = (0, 165, 255)
BANNER = {"capturing": (0, 165, 255), "indexing": (0, 165, 255), "completed": (60, 180, 60),
          "failed": (40, 40, 220), "cancelled": (128, 128, 128)}

# OpenCV's built-in fonts are ASCII only, so names are drawn with Pillow and a CJK font.
CJK_FONTS = (
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def registration_text(registration: dict[str, Any] | None) -> str | None:
    if not registration:
        return None
    name, state = registration.get("name") or "", registration.get("state")
    if state == "capturing":
        return f"注册中：{name}  采集 {registration.get('saved', 0)}/{registration.get('target_samples', 0)}（请正对镜头）"
    if state == "indexing":
        return f"注册中：{name}  建索引…"
    if state == "completed":
        return f"注册完成：{name}"
    if state == "cancelled":
        return f"注册已取消：{name}"
    return f"注册失败：{name}（{registration.get('error') or state}）"


class TextPainter:
    """Draw UTF-8 text in one Pillow pass per frame; falls back to OpenCV (ASCII) without a CJK font."""

    def __init__(self, cv2_module: Any, fonts: tuple[str, ...] = CJK_FONTS) -> None:
        self.cv2 = cv2_module
        self.font_path = next((path for path in fonts if Path(path).is_file()), None)
        self._fonts: dict[int, Any] = {}

    def _font(self, size: int) -> Any:
        if size not in self._fonts:
            from PIL import ImageFont

            self._fonts[size] = ImageFont.truetype(self.font_path, size)
        return self._fonts[size]

    def draw(self, image: Any, items: list[tuple[str, tuple[int, int], tuple[int, int, int]]], size: int) -> Any:
        """items: (text, (x, bottom_y), bgr colour); each text gets a dark backing box."""
        if not items:
            return image
        if self.font_path is None:
            for text, (x, y), colour in items:
                self.cv2.putText(image, text.encode("ascii", "replace").decode(), (x, y),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, size / 32, colour, 2)
            return image
        from PIL import Image, ImageDraw

        canvas = Image.fromarray(image[:, :, ::-1])
        draw = ImageDraw.Draw(canvas)
        font = self._font(size)
        for text, (x, y), colour in items:
            left, top, right, bottom = draw.textbbox((x, y), text, font=font, anchor="ls")
            draw.rectangle((left - 4, top - 4, right + 4, bottom + 4), fill=(0, 0, 0))
            draw.text((x, y), text, font=font, fill=colour[::-1], anchor="ls")
        return np.ascontiguousarray(np.asarray(canvas)[:, :, ::-1])


class Preview:
    def __init__(self, cv2_module: Any, max_width: int, title: str = "Vision Service") -> None:
        self.cv2 = cv2_module
        self.max_width = max(320, int(max_width))
        self.title = title
        self.text = TextPainter(cv2_module)

    def render(self, people: PeopleFrame, gaze: GazeDecision,
               registration: dict[str, Any] | None = None) -> Any:
        cv2 = self.cv2
        image = people.frame.image.copy()
        height, width = image.shape[:2]
        size = max(18, width // 48)
        target = gaze.subject_id
        capturing = registration.get("track_id") if registration and registration.get("state") == "capturing" else None
        labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []
        for person in people.people:
            chosen = person.subject_id == target
            colour = TARGET if chosen else BODY
            if person.body is not None:
                box = person.body.to_int()
                cv2.rectangle(image, (box["x1"], box["y1"]), (box["x2"], box["y2"]), colour, 4 if chosen else 2)
            if person.face is not None:
                box = person.face.box.to_int()
                sampled = capturing is not None and person.face.track_id == capturing
                cv2.rectangle(image, (box["x1"], box["y1"]), (box["x2"], box["y2"]),
                              CAPTURE if sampled else (TARGET if chosen else FACE), 5 if sampled else 3)
            anchor = person.body or (person.face.box if person.face else None)
            if anchor is not None:
                origin = anchor.to_int()
                labels.append((f"{person.subject_id} {person.name or person.identity_state}",
                               (origin["x1"] + 4, max(size + 8, origin["y1"] - 8)), colour))
        labels.append((f"gaze {gaze.mode}/{gaze.state} {gaze.subject_id or '-'}", (12, size + 12), TARGET))
        banner = registration_text(registration)
        if banner:
            labels.append((banner, (12, 2 * size + 30), BANNER.get(registration.get("state"), BANNER["failed"])))
        image = self.text.draw(image, labels, size)
        if width > self.max_width:
            image = cv2.resize(image, (self.max_width, int(height * self.max_width / width)))
        return image

    def show(self, people: PeopleFrame, gaze: GazeDecision, registration: dict[str, Any] | None = None) -> bool:
        """Draw and show one frame; returns False when the user pressed q/Esc."""
        self.cv2.imshow(self.title, self.render(people, gaze, registration))
        return (self.cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"), 27)

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(self.title)
        except Exception:
            pass
