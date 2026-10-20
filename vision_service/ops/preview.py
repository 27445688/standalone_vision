"""Optional local debug window: people, names, gaze, hands/gesture, registration and the scene description."""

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
HAND = (255, 255, 0)
INFO = (255, 255, 255)
BANNER = {"capturing": (0, 165, 255), "indexing": (0, 165, 255), "completed": (60, 200, 60),
          "failed": (60, 60, 255), "cancelled": (180, 180, 180)}
HAND_BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
FINGERTIPS = (4, 8, 12, 16, 20)
GAZE_MODES = {"default": "默认看最大的脸", "locked": "按 look_at 锁定"}
GAZE_STATES = {"tracking": "跟踪", "idle": "画面无人脸", "waiting": "目标暂不可见"}
FINGERS = {"index": "食指", "middle": "中指"}
NO_LINE_START = set("。，、；：！？）」』”’.,;:!?)")
CANNED = {"None": "无", "Closed_Fist": "握拳", "Open_Palm": "张开手掌", "Pointing_Up": "食指朝上",
          "Thumb_Down": "拇指向下", "Thumb_Up": "点赞", "Victory": "剪刀手", "ILoveYou": "我爱你"}

# OpenCV's built-in fonts are ASCII only, so text is drawn with Pillow and a CJK font.
CJK_FONTS = (
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def identity_text(person: Any) -> str:
    """Name, else the vote state plus the closest gallery match and its score (to tune thresholds)."""
    if person.name:
        return person.name
    track = getattr(person.face, "raw", None) if person.face is not None else None
    candidate, score = getattr(track, "identity_candidate", None), getattr(track, "identity_score", None)
    if candidate and isinstance(score, (int, float)):
        return f"{person.identity_state}（最像{candidate} {score:.2f}）"
    return person.identity_state


def gaze_text(gaze: GazeDecision) -> str:
    text = f"注视：{GAZE_MODES.get(gaze.mode, gaze.mode)} · {GAZE_STATES.get(gaze.state, gaze.state)}"
    return f"{text} {gaze.subject_id}" if gaze.subject_id else text


def gesture_text(gesture: dict[str, Any] | None) -> str | None:
    if gesture is None:
        return None
    state, hands = gesture.get("state"), gesture.get("hands") or []
    if state in ("start", "active"):
        return f"手势：单指指令 {state}（{FINGERS.get(gesture.get('finger'), gesture.get('finger') or '')}）"
    if state == "stop":
        return "手势：单指指令结束"
    if not hands:
        return "手势：未检测到手"
    return f"手势：检测到 {len(hands)} 只手（单指指令需竖起食指或中指并保持）"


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


def description_text(description: dict[str, Any] | None) -> str | None:
    if not description:
        return None
    text = description.get("last_description")
    if not text:
        return "描述：等待第一条…" if description.get("enabled") else None
    source = {"vlm": "模型", "perception": "感知模板"}.get(description.get("last_source"), "")
    return f"描述（{source}）：{text}" if source else f"描述：{text}"


SPRITE_CACHE_SIZE = 256


class TextPainter:
    """Draw UTF-8 text with a dark outline; OpenCV (ASCII only) when no CJK font is installed.

    Each label is rendered once by Pillow into a small cached RGBA tile and alpha-blended
    into the frame, so a frame costs a few small blends instead of a full-frame Pillow pass.
    """

    def __init__(self, cv2_module: Any, fonts: tuple[str, ...] = CJK_FONTS) -> None:
        self.cv2 = cv2_module
        self.font_path = next((path for path in fonts if Path(path).is_file()), None)
        self._fonts: dict[int, Any] = {}
        self._sprites: dict[tuple, tuple[Any, Any, int, int]] = {}
        self._wrapped: dict[tuple, list[str]] = {}

    def _font(self, size: int) -> Any:
        if size not in self._fonts:
            from PIL import ImageFont

            self._fonts[size] = ImageFont.truetype(self.font_path, size)
        return self._fonts[size]

    def wrap(self, text: str, max_width: int, size: int) -> list[str]:
        key = (text, max_width, size)
        if key not in self._wrapped:  # the description changes about once a second, frames come faster
            measure = (self._font(size).getlength if self.font_path else (lambda part: len(part) * size * 0.6))
            lines, line = [], ""
            for char in text:
                if line and char not in NO_LINE_START and measure(line + char) > max_width:
                    lines.append(line)
                    line = ""
                line += char
            if len(self._wrapped) >= SPRITE_CACHE_SIZE:
                self._wrapped.clear()
            self._wrapped[key] = lines + ([line] if line else [])
        return self._wrapped[key]

    def draw(self, image: Any, items: list[tuple[str, tuple[int, int], tuple[int, int, int]]], size: int) -> Any:
        """items: (text, (x, baseline_y), bgr colour)."""
        if not items:
            return image
        if self.font_path is None:
            for text, (x, y), colour in items:
                ascii_text = text.encode("ascii", "replace").decode()
                self.cv2.putText(image, ascii_text, (x, y), self.cv2.FONT_HERSHEY_SIMPLEX, size / 32, (0, 0, 0), 4)
                self.cv2.putText(image, ascii_text, (x, y), self.cv2.FONT_HERSHEY_SIMPLEX, size / 32, colour, 2)
            return image
        height, width = image.shape[:2]
        for text, (x, y), colour in items:
            premultiplied, keep, left, top = self._sprite(text, colour, size)
            x0, y0 = x + left, y + top
            x1, y1 = min(width, x0 + keep.shape[1]), min(height, y0 + keep.shape[0])
            sx, sy = max(0, -x0), max(0, -y0)
            x0, y0 = max(0, x0), max(0, y0)
            if x1 <= x0 or y1 <= y0:
                continue
            region = image[y0:y1, x0:x1]
            tile = (slice(sy, sy + (y1 - y0)), slice(sx, sx + (x1 - x0)))
            region[:] = (region * keep[tile] + premultiplied[tile]).astype(np.uint8)
        return image

    def _sprite(self, text: str, colour: tuple[int, int, int], size: int) -> tuple[Any, Any, int, int]:
        """(colour × alpha, 1 − alpha, x offset, y offset) of one outlined label, relative to its baseline."""
        key = (text, colour, size)
        sprite = self._sprites.get(key)
        if sprite is None:
            from PIL import Image, ImageDraw

            font, stroke = self._font(size), max(2, size // 12)
            left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=stroke)
            tile = Image.new("RGBA", (max(1, right - left), max(1, bottom - top)), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text((-left, -top), text, font=font, fill=tuple(colour[::-1]) + (255,),
                                      anchor="ls", stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            rgba = np.asarray(tile, dtype=np.float32)
            alpha = rgba[:, :, 3:4] / 255.0
            sprite = (rgba[:, :, 2::-1] * alpha, 1.0 - alpha, int(left), int(top))
            if len(self._sprites) >= SPRITE_CACHE_SIZE:
                self._sprites.clear()
            self._sprites[key] = sprite
        return sprite


class Preview:
    def __init__(self, cv2_module: Any, max_width: int, title: str = "Vision Service") -> None:
        self.cv2 = cv2_module
        self.max_width = max(320, int(max_width))
        self.title = title
        self.text = TextPainter(cv2_module)

    def _hands(self, image: Any, gesture: dict[str, Any] | None, labels: list, size: int) -> None:
        height, width = image.shape[:2]
        for hand in (gesture or {}).get("hands") or []:
            points = [(int(point["x"] * (width - 1)), int(point["y"] * (height - 1))) for point in hand["landmarks"]]
            if len(points) < 21:
                continue
            for start, end in HAND_BONES:
                self.cv2.line(image, points[start], points[end], HAND, 2)
            for index, point in enumerate(points):
                self.cv2.circle(image, point, 6 if index in FINGERTIPS else 3, HAND, -1)
            name = hand.get("name")
            if name and name != "no_hand":
                score = hand.get("score")
                label = CANNED.get(name, name) + (f" {score:.2f}" if isinstance(score, (int, float)) else "")
                labels.append((label, (points[0][0] + 8, min(height - 8, points[0][1] + size + 8)), HAND))

    def render(self, people: PeopleFrame, gaze: GazeDecision, registration: dict[str, Any] | None = None,
               gesture: dict[str, Any] | None = None, description: dict[str, Any] | None = None,
               expressions: dict[str, str] | None = None) -> Any:
        cv2 = self.cv2
        image = people.frame.image.copy()
        height, width = image.shape[:2]
        size = max(18, width // 48)
        line = size + 12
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
                above = origin["y1"] - 8
                expression = (expressions or {}).get(person.subject_id)
                labels.append((f"{person.subject_id} {identity_text(person)}"
                               + (f" · {expression}" if expression else ""),
                               (origin["x1"] + 4, above if above >= size + 4 else origin["y1"] + size + 6), colour))
        self._hands(image, gesture, labels, size)
        # Status block at the bottom-left (person labels sit at the top of their boxes): gaze, gesture,
        # registration, then up to three lines of the latest scene description.
        rows = [(text, colour) for text, colour in (
            (gaze_text(gaze), TARGET), (gesture_text(gesture), HAND),
            (registration_text(registration), BANNER.get((registration or {}).get("state"), BANNER["failed"])))
            if text]
        summary = description_text(description)
        if summary:
            wrapped = self.text.wrap(summary, width - 24, size)
            if len(wrapped) > 3:
                wrapped = wrapped[:2] + [wrapped[2][:-1] + "…"]
            rows += [(text, INFO) for text in wrapped]
        for row, (text, colour) in enumerate(rows):
            labels.append((text, (12, height - 12 - (len(rows) - 1 - row) * line), colour))
        image = self.text.draw(image, labels, size)
        if width > self.max_width:
            image = cv2.resize(image, (self.max_width, int(height * self.max_width / width)))
        return image

    def render_waiting(self, lines: list[str]) -> Any:
        """Dark 16:9 screen with ``lines`` (wrapped) in the middle and the exit key at the bottom."""
        width = min(self.max_width, 1280)
        height = width * 9 // 16
        size = max(18, width // 40)
        line = size + 14
        rows = [part for text in lines for part in self.text.wrap(text, width - 48, size)]
        top = max(size + 12, (height - line * len(rows)) // 2 + size)
        labels = [(text, (24, top + row * line), INFO) for row, text in enumerate(rows)]
        labels.append(("按 q 或 Esc 关闭窗口", (24, height - 20), BODY))
        return self.text.draw(np.full((height, width, 3), 32, np.uint8), labels, size)

    def idle(self, lines: list[str] | None) -> bool:
        """No new frame: show the waiting screen (``None`` keeps the last frame) and handle keys; False on q/Esc."""
        if lines is not None:
            self.cv2.imshow(self.title, self.render_waiting(lines))
        return (self.cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"), 27)

    def show(self, people: PeopleFrame, gaze: GazeDecision, registration: dict[str, Any] | None = None,
             gesture: dict[str, Any] | None = None, description: dict[str, Any] | None = None,
             expressions: dict[str, str] | None = None) -> bool:
        """Draw and show one frame; returns False when the user pressed q/Esc."""
        self.cv2.imshow(self.title, self.render(people, gaze, registration, gesture, description, expressions))
        return (self.cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"), 27)

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(self.title)
        except Exception:
            pass
