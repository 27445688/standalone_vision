"""A fixed action vocabulary and cross-frame smoothing for the per-person answers.

The VLM words the same activity differently every second ("专注看屏幕", "学习电脑",
"专注看电脑"...).  ``canonical_action`` maps its answer onto a short fixed list
(first matching rule wins, so the more specific activities come first), and
``LabelSmoother`` only switches a person to a new label once two consecutive
rounds agree, holding the current one through rounds that say nothing usable.
The raw answer is still published as ``action_detail``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

ACTION_RULES: tuple[tuple[str, str], ...] = (
    ("打电话", r"打电话|接电话|讲电话|通话"),
    ("看手机", r"手机"),
    ("打字", r"打字|键盘|敲"),
    ("看电脑", r"电脑|屏幕|显示器|笔记本|编程|代码"),
    ("写字", r"写字|书写|写|记笔记|笔记"),
    ("看书", r"看书|读书|阅读|翻书|书"),
    ("喝水", r"喝|水杯|杯子"),
    ("吃东西", r"吃"),
    ("挥手", r"挥手|招手|挥"),
    ("说话", r"说话|讲话|交谈|聊天|对话|讨论"),
    ("戴着耳机", r"耳机|听音乐|听歌|听音频"),
    ("看着我", r"看镜头|看向镜头|看着我|看向我|对着镜头|注视镜头"),
    ("走动", r"走|行走|经过|路过"),
    ("专注做事", r"专注|学习|工作|思考"),
    ("站着", r"站"),
    ("坐着", r"坐"),
)
ACTIONS = tuple(label for label, _pattern in ACTION_RULES)
_COMPILED = tuple((label, re.compile(pattern)) for label, pattern in ACTION_RULES)
_COLOUR = re.compile(r"[一-龥]{1,3}色的?")
_CLOTHING_COLOUR = re.compile(r"[黑白灰红橙黄绿青蓝紫粉棕褐咖米卡藏银金深浅]色")


def canonical_action(text: str | None) -> str | None:
    """The vocabulary label for a free-form answer, or None when nothing matches."""
    if not text:
        return None
    return next((label for label, pattern in _COMPILED if pattern.search(text)), None)


def holding_key(text: str) -> str:
    """'黑色的手机' and '手机' are the same thing held."""
    return _COLOUR.sub("", text)


def clothing_key(text: str) -> str:
    """'黑色外套' and '黑色上衣' are the same clothes: compare the colours, else the words."""
    return "".join(sorted(set(_CLOTHING_COLOUR.findall(text)))) or text


@dataclass(slots=True)
class _Track:
    current: str | None = None
    seen_ms: int = 0
    candidate: str | None = None
    count: int = 0


class LabelSmoother:
    """Per-key hysteresis: a new value needs ``confirm`` consecutive rounds; gaps hold the old one."""

    def __init__(self, *, confirm: int = 2, hold_ms: int = 10_000,
                 key: Callable[[str], str] = lambda value: value) -> None:
        self.confirm = max(1, confirm)
        self.hold_ms = hold_ms
        self.key = key
        self._tracks: dict[str, _Track] = {}

    def update(self, subject: str, value: str | None, now_ms: int) -> str | None:
        track = self._tracks.setdefault(subject, _Track())
        if value is None:
            track.candidate, track.count = None, 0
            return self.current(subject, now_ms)
        if track.current is None or now_ms - track.seen_ms > self.hold_ms:
            track.current, track.seen_ms, track.candidate, track.count = value, now_ms, None, 0
        elif self.key(value) == self.key(track.current):
            track.current, track.seen_ms, track.candidate, track.count = value, now_ms, None, 0
        else:
            if track.candidate is not None and self.key(value) == self.key(track.candidate):
                track.count += 1
            else:
                track.candidate, track.count = value, 1
            if track.count >= self.confirm:
                track.current, track.seen_ms, track.candidate, track.count = value, now_ms, None, 0
        return track.current

    def current(self, subject: str, now_ms: int) -> str | None:
        track = self._tracks.get(subject)
        if track is None or track.current is None or now_ms - track.seen_ms > self.hold_ms:
            return None
        return track.current

    def forget_missing(self, present: set[str], now_ms: int) -> None:
        """Drop people who have been gone longer than the hold time."""
        for subject in [key for key, track in self._tracks.items()
                        if key not in present and now_ms - track.seen_ms > self.hold_ms]:
            del self._tracks[subject]
