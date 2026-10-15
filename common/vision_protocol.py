"""Canonical command, perception, and execution contracts for robot vision.

Only two room boundaries exist in the control path: ``reb_main`` carries raw
ASR or ``vision.command`` messages, while ``reb_visualdata`` carries
``vision.perception`` and the arbiter-owned ``vision.execution`` messages.
This module deliberately has no model/runtime dependency.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Any


PROTOCOL_VERSION = 1
COMMAND_ROOM_NAME = "reb_main"
RESULT_ROOM_NAME = "reb_visualdata"
COMMAND_MESSAGE_TYPE = "vision.command"
PERCEPTION_MESSAGE_TYPE = "vision.perception"
EXECUTION_MESSAGE_TYPE = "vision.execution"

PERCEPTION_TYPES = frozenset({PERCEPTION_MESSAGE_TYPE})
EXECUTION_TYPES = frozenset({EXECUTION_MESSAGE_TYPE})
ROUTING_TARGETS = frozenset({"face", "object", "gesture", "visual", "all"})
REFERENCE_MODES = frozenset(
    {"held_by_hand", "pointing", "current", "speaker", "scene"}
)

DEFAULT_COMMAND_TTL_MS = 4_000
MAX_COMMAND_TTL_MS = 120_000

SOURCE_PRIORITIES: dict[str, int] = {
    "safety": 100,
    "manual": 90,
    "embedded": 90,
    "brain": 80,
    "asr": 70,
    "gesture": 60,
    "vision": 50,
    "auto": 20,
    "unknown": 50,
}

_FACE_WORDS = (
    "人脸",
    "脸",
    "面部",
    "人物",
    "那个人",
    "这个人",
    "主人",
    "某人",
    "谁",
    "看我",
    "看着我",
    "盯着我",
    "面对我",
    "我的脸",
)
_OBJECT_WORDS = (
    "物体",
    "东西",
    "目标",
    "耳机",
    "耳机盒",
    "耳机仓",
    "蓝牙耳机",
    "无线耳机",
    "earphone",
    "earphones",
    "earbud",
    "earbuds",
    "headphone",
    "headphones",
    "airpods",
    "杯",
    "瓶",
    "手机",
    "电脑",
    "书",
    "球",
    "玩具",
    "桌",
    "椅",
    "箱",
    "车",
    "追踪物",
    "跟踪物",
)
_GESTURE_WORDS = ("手势", "手指", "举手", "挥手", "竖指", "竖手指")
_POINT_WORDS = ("指向", "指一下", "指着", "指给", "所指", "指的")
_TRACK_WORDS = ("看", "找", "追踪", "跟踪", "盯", "面对", "定位", "识别", "拿")
_CLEAR_WORDS = ("停止", "取消", "清除", "别看", "不看", "结束追踪", "放弃")
_OBJECT_RESTORE_WORDS = (
    "恢复观察物体",
    "恢复物体观察",
    "恢复物体追踪",
    "恢复物体跟踪",
    "继续看看周围的东西",
    "取消指定物体",
)
_HELD_REFERENCE_WORDS = ("手里", "手中", "手上", "拿着", "拿的", "手持")

_GENERIC_QUERIES = {
    "人脸",
    "脸",
    "面部",
    "人物",
    "那个人",
    "这个人",
    "某人",
    "主人",
    "我",
    "我的脸",
    "物体",
    "东西",
    "目标",
    "那个东西",
    "这个东西",
    "手势",
    "手指",
    "举手",
    "挥手",
    "竖指",
    "竖手指",
}


def now_ms() -> int:
    """Return wall-clock epoch milliseconds used by room messages."""

    return int(time.time() * 1000)


def new_request_id(prefix: str = "vis") -> str:
    """Create a short, externally safe request id."""

    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _as_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def canonical_target(value: Any) -> str | None:
    """Normalize target names used by face/object command routing."""

    text = _clean_text(value).lower()
    if not text:
        return None
    aliases = {
        "人脸": "face",
        "脸": "face",
        "person": "face",
        "people": "face",
        "human": "face",
        "物体": "object",
        "东西": "object",
        "obj": "object",
        "gesture": "gesture",
        "手势": "gesture",
    }
    return aliases.get(text, text)


def canonical_reference(value: Any) -> str | None:
    """Normalize the bounded spatial-reference vocabulary."""

    text = _clean_text(value).lower()
    if not text:
        return None
    aliases = {
        "held": "held_by_hand",
        "hand": "held_by_hand",
        "手里": "held_by_hand",
        "手中": "held_by_hand",
        "point": "pointing",
        "指向": "pointing",
        "this": "current",
        "当前": "current",
        "me": "speaker",
        "speaker": "speaker",
        "说话人": "speaker",
        "我": "speaker",
        "default": "scene",
        "画面": "scene",
    }
    reference = aliases.get(text, text)
    return reference if reference in REFERENCE_MODES else None


def _remove_command_prefix(text: str) -> str:
    """Remove common Mandarin imperative words while retaining the query."""

    query = text
    query = re.sub(
        r"^(请|帮我|麻烦你|现在|机器人)?\s*"
        r"(看一下|看一看|看下|看看|看着|看|找一下|找一找|找|追踪一下|追踪|跟踪一下|跟踪|"
        r"盯着|盯住|面对|识别一下|识别|定位一下|定位|拿一下|拿|指向一下|指向)\s*",
        "",
        query,
        flags=re.IGNORECASE,
    )
    query = re.sub(r"^(那个|这个|它|他|她|目标)\s*", "", query)
    query = re.sub(r"(好吗|可以吗|吧|呢|啊|呀)[。！!？?]*$", "", query)
    return query.strip(" ，,。.!！?？")


def _pointing_query(text: str, target: str) -> str:
    query = _remove_command_prefix(text)
    query = re.sub(
        r"^(向|朝|往)?\s*(手指|手势)?\s*(所指|指向|指着|指的)\s*(的)?\s*",
        "",
        query,
    )
    query = re.sub(r"^(那个|这个|它|他|她|目标)\s*", "", query)
    query = query.strip(" ，,。.!！?？")
    if target == "face" or query in _GENERIC_QUERIES:
        return ""
    return query


def _has_held_reference(text: str) -> bool:
    return any(word in text for word in _HELD_REFERENCE_WORDS)


def _strip_held_reference(text: str) -> str:
    """Remove the hand relation while retaining the requested object class."""

    query = _remove_command_prefix(text)
    query = re.sub(
        r"^(?:我|你|他|她)?(?:的)?(?:手里|手中|手上)"
        r"(?:正)?(?:拿着的|拿着|拿的|放着的|放着)?(?:的)?\s*",
        "",
        query,
    )
    query = re.sub(
        r"^(?:我|你|他|她)?(?:正)?(?:拿着的|拿着|拿的|手持)(?:的)?\s*",
        "",
        query,
    )
    query = re.sub(r"^(?:这个|那个|这件|那件)\s*", "", query)
    return query.strip(" ，,。.!！?？")


def _identification_route(sentence: str, has_point: bool) -> dict[str, Any] | None:
    """Recognize conservative visual identity questions before track routing."""

    held = _has_held_reference(sentence)
    recognition_word = any(
        word in sentence
        for word in ("认识", "认得", "看出来", "看得出", "知道", "记得", "猜")
    )
    speaker_question = any(
        phrase in sentence
        for phrase in (
            "我是谁",
            "认识我",
            "认得我",
            "知道我是谁",
            "记得我",
            "猜猜我",
            "猜我",
        )
    )
    current_object = any(word in sentence for word in ("这个", "这个东西", "这件", "它", "眼前"))
    current_face = any(word in sentence for word in ("这个人", "那个人", "他", "她"))
    face_question = bool(
        speaker_question
        or
        ("是谁" in sentence and (has_point or current_face or sentence.startswith("这")))
        or (recognition_word and current_face)
    )
    object_question = bool(
        not face_question
        and (
            (
                any(word in sentence for word in ("是什么", "什么东西"))
                and (
                    has_point
                    or held
                    or current_object
                    or sentence.startswith(("这是什么", "那是什么"))
                    or "看出来" in sentence
                    or "看得出" in sentence
                )
            )
            or (recognition_word and current_object)
        )
    )
    if not face_question and not object_question:
        return None

    reference = (
        "speaker"
        if speaker_question
        else ("pointing" if has_point else ("held_by_hand" if held else "current"))
    )
    target = "face" if face_question else "object"
    return {
        "intent": "identify_face" if face_question else "identify_object",
        "action": "track_face" if face_question else "track_object",
        "target": target,
        "reference": reference,
        "category_hint": None,
        "query": "",
        "gesture_required": reference == "pointing",
    }


def infer_asr_route(text: Any) -> dict[str, Any] | None:
    """Map an ASR sentence to a conservative visual intent.

    This is intentionally a small deterministic router.  Complex references
    ("刚才那个", dialogue memory, color/shape reasoning) remain in the brain;
    the original text is always preserved for that layer.
    """

    sentence = _clean_text(text)
    if not sentence:
        return None
    lowered = sentence.lower()
    object_specific_stop = bool(
        any(phrase in sentence for phrase in _OBJECT_RESTORE_WORDS)
        or (
            any(
                word in sentence
                for word in (*_CLEAR_WORDS, "不用看", "不用继续看", "别盯")
            )
            and any(word in sentence or word in lowered for word in _OBJECT_WORDS)
            and not any(word in sentence or word in lowered for word in _FACE_WORDS)
        )
    )
    if object_specific_stop:
        # Preserve the historical clear_tracking envelope and distinguish the
        # object-only restore through its explicit target. Unified releases
        # the forced object without pausing face or gesture attention.
        return {
            "intent": "resume_object_tracking",
            "action": "clear_tracking",
            "target": "object",
            "reference": "scene",
            "category_hint": None,
            "query": "",
        }
    if any(word in sentence or word in lowered for word in _CLEAR_WORDS):
        # A clear command is broadcast by the caller when it has no explicit
        # target.  ``target=visual`` lets both runtimes observe it.
        return {
            "intent": "clear_tracking",
            "action": "clear_tracking",
            "target": "visual",
            "reference": "scene",
            "category_hint": None,
            "query": "",
        }

    has_point = any(word in sentence or word in lowered for word in _POINT_WORDS)
    identification_route = _identification_route(sentence, has_point)
    if identification_route is not None:
        return identification_route

    held_reference = _has_held_reference(sentence)
    has_gesture = any(word in sentence or word in lowered for word in _GESTURE_WORDS)
    has_object = any(word in sentence or word in lowered for word in _OBJECT_WORDS)
    has_face = any(word in sentence or word in lowered for word in _FACE_WORDS)
    has_track_verb = any(word in sentence or word in lowered for word in _TRACK_WORDS)
    ambiguous_point_query = _pointing_query(sentence, "visual") if has_point else ""

    if not (has_point or has_gesture or has_object or has_face or has_track_verb):
        return None

    # Route the pointing request by its spoken target domain. Each visual
    # runtime fuses the hand ray only with targets from its own camera frame.
    if has_point:
        if has_face and not has_object:
            target = "face"
            intent = "point_to_face"
            action = "track_face"
        elif not has_face and not has_object and ambiguous_point_query:
            # A concrete name/description without a spoken domain is offered
            # to both runtimes. Face accepts registered identities, while
            # Object attempts detector evidence; each still confirms the ray
            # only against candidates from its own camera.
            target = "visual"
            intent = "point_to_visual"
            action = "track_visual"
        else:
            target = "object"
            intent = "point_to_object"
            action = "track_object"
    elif has_gesture and not has_object:
        target = "gesture"
        intent = "gesture_command"
        action = "track_gesture"
    elif has_face and not has_object:
        target = "face"
        intent = "track_face"
        action = "track_face"
    elif has_object:
        target = "object"
        intent = "track_object"
        action = "track_object"
    elif has_face:
        target = "face"
        intent = "track_face"
        action = "track_face"
    else:
        # A concrete query without an explicit category is intentionally sent
        # to both visual runtimes.  The face runtime accepts registered names;
        # the object runtime can attempt open-vocabulary localisation.  This
        # avoids misrouting either "看李佳" or "看钢铁侠手办" with a static list.
        inferred_query = _remove_command_prefix(sentence)
        if not inferred_query:
            return None
        target = "visual"
        intent = "resolve_visual_target"
        action = "track_visual"

    query = (
        _pointing_query(sentence, target)
        if has_point
        else (
            _strip_held_reference(sentence)
            if held_reference and target == "object"
            else _remove_command_prefix(sentence)
        )
    )
    if target == "gesture" or query in _GENERIC_QUERIES:
        query = ""
    speaker_reference = bool(
        target == "face"
        and any(
            phrase in sentence
            for phrase in ("看我", "看着我", "看我的脸", "盯着我", "面对我")
        )
    )
    reference = (
        "speaker"
        if speaker_reference
        else (
            "pointing"
            if has_point
            else ("held_by_hand" if held_reference else "scene")
        )
    )
    category_hint = query if target == "object" and query else None

    return {
        "intent": intent,
        "action": action,
        "target": target,
        "reference": reference,
        "category_hint": category_hint,
        "query": query,
        "gesture_required": bool(has_point),
    }


def _command_target(payload: Mapping[str, Any]) -> str | None:
    explicit_target = canonical_target(payload.get("target"))
    if explicit_target in ROUTING_TARGETS:
        return explicit_target
    return None


def _default_priority(source: str) -> int:
    key = _clean_text(source).lower()
    return SOURCE_PRIORITIES.get(key, SOURCE_PRIORITIES["unknown"])


def _bounded_ttl(value: Any, default: int = DEFAULT_COMMAND_TTL_MS) -> int:
    ttl = _as_int(value, default)
    if ttl is None:
        ttl = default
    return max(100, min(MAX_COMMAND_TTL_MS, ttl))


COMMAND_BUSINESS_FIELDS = (
    "action", "target", "intent", "reference", "query", "text", "name", "target_name",
    "face_id", "track_id", "samples", "target_class", "model_prompt", "model_query",
    "query_en", "detector_prompt", "category_hint", "gesture_required", "tracking_duration_ms",
    "speaker_entity_id", "speaker_face_track_id", "speaker_person_track_id", "source", "priority",
)


def command_times(payload: Mapping[str, Any], *, received_at_ms: int,
                  source_clock_offset_ms: int | None = None,
                  local_issued_at_ms: int | None = None) -> dict[str, int]:
    """One clock boundary for ordinary ASR activity and visual commands."""
    received = int(received_at_ms)
    raw_issued = next((payload.get(k) for k in ("issued_at_ms", "timestamp_ms", "timestamp")
                       if payload.get(k) is not None), None)
    source_issued = _as_int(raw_issued)
    offset = int(source_clock_offset_ms or 0)
    issued = source_issued + offset if source_issued is not None else (
        received if local_issued_at_ms is None else int(local_issued_at_ms))
    ttl = _bounded_ttl(payload.get("ttl_ms"), DEFAULT_COMMAND_TTL_MS)
    explicit_expiry = _as_int(payload.get("expires_at_ms"))
    expires = explicit_expiry + offset if explicit_expiry is not None else issued + ttl
    return {"issued_at_ms": issued, "received_at_ms": received,
            "ttl_ms": ttl, "expires_at_ms": expires}


def normalize_command(
    payload: Mapping[str, Any],
    *,
    default_source: str = "brain",
    received_at_ms: int | None = None,
    source_clock_offset_ms: int | None = None,
    local_issued_at_ms: int | None = None,
) -> dict[str, Any] | None:
    """Normalize raw ASR or ``vision.command`` into one command envelope.

    Structured commands with any other top-level ``type`` are rejected.  The
    routing category belongs in ``target`` and a face name/object description
    belongs in ``query``; those fields are never overloaded.
    """

    if not isinstance(payload, Mapping):
        return None
    raw_type = _clean_text(payload.get("type")).lower()
    source = _clean_text(payload.get("source")) or default_source
    received = now_ms() if received_at_ms is None else int(received_at_ms)

    if raw_type == "asr":
        text = _clean_text(payload.get("text"))
        route = infer_asr_route(text)
        if route is None:
            return None
        action = route["action"]
        target = route["target"]
        intent = route["intent"]
        source = "asr"
        query = route.get("query", "")
        reference = canonical_reference(route.get("reference")) or "scene"
        category_hint = _clean_text(route.get("category_hint")) or None
        gesture_required = bool(route.get("gesture_required"))
    else:
        if raw_type != COMMAND_MESSAGE_TYPE:
            return None
        action = _clean_text(payload.get("action"))
        if not action:
            return None
        target = _command_target(payload)
        intent = _clean_text(payload.get("intent")) or action
        query = _clean_text(payload.get("query"))
        category_hint = _clean_text(payload.get("category_hint")) or None
        reference = canonical_reference(payload.get("reference"))
        if reference is None:
            reference = (
                "pointing"
                if payload.get("gesture_required")
                or intent in {"point_to_face", "point_to_object", "point_to_visual"}
                else (
                    "current"
                    if intent in {"identify_object", "identify_face"}
                    else "scene"
                )
            )
        if intent in {"identify_object", "identify_face"} and category_hint is None:
            query = ""
        elif not query and category_hint:
            query = category_hint
        gesture_required = bool(
            payload.get("gesture_required")
            or intent in {"point_to_face", "point_to_object", "point_to_visual"}
            or reference == "pointing"
        )

    target_for_routing = canonical_target(target)
    if target_for_routing not in ROUTING_TARGETS:
        return None

    request_id = _clean_text(payload.get("request_id") or payload.get("command_id"))
    if not request_id:
        # Stable fallback deduplicates transport retries.  Including the
        # source timestamp lets a later repetition of the same utterance be a
        # new request while preserving one id across all visual processes.
        stable = {
            "type": raw_type,
            "action": action,
            "intent": intent,
            "target": target_for_routing,
            "reference": reference,
            "category_hint": category_hint,
            "query": query,
            "text": _clean_text(payload.get("text")),
            "input_timestamp": next((payload.get(k) for k in ("issued_at_ms", "timestamp_ms", "timestamp") if payload.get(k) is not None), None),
            "source": source,
            "priority": _as_int(payload.get("priority"), _default_priority(source)),
            "parameters": {key: payload[key] for key in COMMAND_BUSINESS_FIELDS if key in payload},
        }
        digest = hashlib.sha1(
            json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        request_id = f"cmd_{digest}"

    clock = command_times(payload, received_at_ms=received,
                          source_clock_offset_ms=source_clock_offset_ms,
                          local_issued_at_ms=local_issued_at_ms)
    issued_at, ttl_ms, expires_at = clock["issued_at_ms"], clock["ttl_ms"], clock["expires_at_ms"]
    priority = _as_int(payload.get("priority"), _default_priority(source))
    if priority is None:
        priority = _default_priority(source)
    priority = max(0, min(100, priority))

    command: dict[str, Any] = dict(payload)
    command.update(
        {
            "type": COMMAND_MESSAGE_TYPE,
            "action": action,
            "message_type": COMMAND_MESSAGE_TYPE,
            "protocol_version": PROTOCOL_VERSION,
            "command_id": request_id,
            "request_id": request_id,
            "source": source,
            "priority": priority,
            "issued_at_ms": issued_at,
            "received_at_ms": received,
            "ttl_ms": ttl_ms,
            "expires_at_ms": expires_at,
            "target": target_for_routing,
            "intent": intent,
            "reference": reference,
            "category_hint": category_hint,
            "query": query,
            "gesture_required": gesture_required,
        }
    )
    if raw_type == "asr":
        command["text"] = _clean_text(payload.get("text"))
    command["query"] = query
    return command


def command_is_expired(command: Mapping[str, Any], at_ms: int | None = None) -> bool:
    expires = _as_int(command.get("expires_at_ms"), None)
    if expires is None:
        issued = _as_int(command.get("issued_at_ms"), None)
        ttl = _as_int(command.get("ttl_ms"), DEFAULT_COMMAND_TTL_MS)
        if issued is None:
            return False
        expires = issued + max(100, ttl or DEFAULT_COMMAND_TTL_MS)
    current = now_ms() if at_ms is None else int(at_ms)
    return current >= expires


def command_dedupe_key(command: Mapping[str, Any]) -> str:
    request_id = _clean_text(command.get("request_id") or command.get("command_id"))
    if request_id:
        return request_id
    stable = {
        "type": command.get("type"),
        "action": command.get("action"),
        "intent": command.get("intent"),
        "target": command.get("target"),
        "reference": command.get("reference"),
        "category_hint": command.get("category_hint"),
        "query": command.get("query"),
        "text": command.get("text"),
    }
    return hashlib.sha1(
        json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class CommandDeduper:
    """Small thread-safe request-id cache shared by room subscribers."""

    def __init__(self, window_ms: int = 30_000) -> None:
        self.window_ms = max(1_000, int(window_ms))
        self._seen: dict[str, int] = {}
        self._lock = threading.Lock()

    def accept(self, command: Mapping[str, Any], at_ms: int | None = None) -> bool:
        now = now_ms() if at_ms is None else int(at_ms)
        key = command_dedupe_key(command)
        with self._lock:
            stale = [item for item, expiry in self._seen.items() if expiry <= now]
            for item in stale:
                self._seen.pop(item, None)
            if key in self._seen:
                return False
            expires = _as_int(command.get("expires_at_ms"), now + self.window_ms)
            self._seen[key] = max(now + self.window_ms, expires or now + self.window_ms)
            return True

    def forget(self, command: Mapping[str, Any]) -> None:
        """Allow a command to be retried when it could not enter the queue."""

        key = command_dedupe_key(command)
        with self._lock:
            self._seen.pop(key, None)


class TrackingPriorityGate:
    """Shared priority state for the one globally active visual intent.

    Transport TTL is checked before this gate.  Once accepted, priority stays
    active until an equal/higher command replaces it or clear resets it.
    Same-priority replays must not predate the active command, and clear keeps
    a time watermark so pre-clear commands cannot reactivate tracking later.
    """

    def __init__(self) -> None:
        self.priority: int | None = None
        self.request_id: str | None = None
        self.issued_at_ms: int | None = None
        self.clear_watermark_ms: int | None = None

    def try_acquire(self, command: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
        incoming = _as_int(command.get("priority"), 0)
        incoming = max(0, min(100, int(incoming or 0)))
        incoming_issued_at = _as_int(command.get("issued_at_ms"))
        if (
            incoming_issued_at is not None
            and self.clear_watermark_ms is not None
            and incoming_issued_at <= self.clear_watermark_ms
        ):
            return False, {
                "reason": "at_or_before_clear_watermark",
                "incoming_priority": incoming,
                "active_priority": self.priority,
                "active_request_id": self.request_id,
                "incoming_issued_at_ms": incoming_issued_at,
                "clear_watermark_ms": self.clear_watermark_ms,
            }
        if self.priority is not None and incoming < self.priority:
            return False, {
                "reason": "lower_priority",
                "incoming_priority": incoming,
                "active_priority": self.priority,
                "active_request_id": self.request_id,
            }
        if (
            self.priority is not None
            and incoming == self.priority
            and incoming_issued_at is not None
            and self.issued_at_ms is not None
            and incoming_issued_at < self.issued_at_ms
        ):
            return False, {
                "reason": "older_same_priority",
                "incoming_priority": incoming,
                "active_priority": self.priority,
                "active_request_id": self.request_id,
                "incoming_issued_at_ms": incoming_issued_at,
                "active_issued_at_ms": self.issued_at_ms,
            }
        self.priority = incoming
        request_id = command.get("request_id") or command.get("command_id")
        self.request_id = _clean_text(request_id) or None
        self.issued_at_ms = incoming_issued_at
        return True, {"priority": incoming}

    def clear(self, command: Mapping[str, Any] | None = None) -> None:
        clear_issued_at = (
            _as_int(command.get("issued_at_ms")) if command is not None else None
        )
        watermarks = (
            self.clear_watermark_ms,
            self.issued_at_ms,
            clear_issued_at,
        )
        known_watermarks = [value for value in watermarks if value is not None]
        if known_watermarks:
            self.clear_watermark_ms = max(known_watermarks)
        self.priority = None
        self.request_id = None
        self.issued_at_ms = None


def _normalise_bbox(value: Any) -> list[float] | None:
    if isinstance(value, Mapping):
        values = [value.get("x1"), value.get("y1"), value.get("x2"), value.get("y2")]
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        values = list(value[:4])
    else:
        return None
    numbers = [_as_float(item) for item in values]
    if any(item is None for item in numbers):
        return None
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(item))) for item in numbers]  # type: ignore[arg-type]
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def bbox_to_center(bbox_norm: Any) -> dict[str, float] | None:
    bbox = _normalise_bbox(bbox_norm)
    if bbox is None:
        return None
    return {
        "x": round((bbox[0] + bbox[2]) / 2.0, 6),
        "y": round((bbox[1] + bbox[3]) / 2.0, 6),
    }


def make_perception_event(
    kind: str,
    *,
    camera_id: str | None = None,
    frame_id: int | str | None = None,
    tracks: list[Mapping[str, Any]] | None = None,
    target: Mapping[str, Any] | None = None,
    state: str = "tracking",
    event_kind: str = "tracks",
    source: str = "vision",
    timestamp_ms: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a canonical rich perception event for ``reb_visualdata``.

    ``event_kind`` separates high-rate track frames from low-rate runtime or
    management status without introducing additional top-level message types.
    """

    event: dict[str, Any] = dict(extra)
    # Command routing intentionally treats the spoken target ``person`` as
    # Face. Perception now also has a distinct fused body-entity kind, so that
    # one value must not pass through the command-target alias table.
    kind_text = _clean_text(kind).lower()
    perception_kind = "person" if kind_text == "person" else (
        canonical_target(kind) or str(kind)
    )
    event.update(
        {
            "type": PERCEPTION_MESSAGE_TYPE,
            "message_type": PERCEPTION_MESSAGE_TYPE,
            "protocol_version": PROTOCOL_VERSION,
            "source": source,
            "kind": perception_kind,
            "camera_id": camera_id,
            "frame_id": frame_id,
            "timestamp_ms": now_ms() if timestamp_ms is None else int(timestamp_ms),
            "state": state,
            "event_kind": str(event_kind or "tracks"),
        }
    )
    if tracks is not None:
        event["tracks"] = [dict(item) for item in tracks]
    if target is not None:
        event["target"] = dict(target)
    return event


def make_execution_target(
    *,
    state: str,
    target_kind: str | None = None,
    target_id: str | int | None = None,
    camera_id: str | None = None,
    bbox_norm: Any = None,
    confidence: float | None = None,
    request_id: str | None = None,
    attention_epoch: int = 0,
    source: str = "attention",
    ttl_ms: int = 300,
    timestamp_ms: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build the single compact cloud visual decision consumed downstream.

    Coordinate targets use ``state=tracking|hold|lost|idle``.  Validated
    discrete gestures use ``state=command`` together with
    ``execution_mode=gesture_command``, ``command`` and ``phase`` in
    ``extra``.  Both forms share one publisher and therefore cannot expose
    conflicting visual decisions in the same tick.  This message contains no
    servo angle, speed, or PWM command; physical mapping remains embedded-side.
    """

    timestamp = now_ms() if timestamp_ms is None else int(timestamp_ms)
    bounded_ttl = max(100, int(ttl_ms))
    bbox = _normalise_bbox(bbox_norm)
    center = bbox_to_center(bbox)
    payload: dict[str, Any] = dict(extra)
    payload.update(
        {
            "type": EXECUTION_MESSAGE_TYPE,
            "message_type": EXECUTION_MESSAGE_TYPE,
            "protocol_version": PROTOCOL_VERSION,
            "source": source,
            "timestamp_ms": timestamp,
            "state": str(state),
            "target_kind": canonical_target(target_kind),
            "target_id": target_id,
            "camera_id": camera_id,
            "bbox_norm": bbox,
            "center_norm": center,
            "confidence": None if confidence is None else round(float(confidence), 6),
            "request_id": request_id,
            "attention_epoch": int(attention_epoch),
            "ttl_ms": bounded_ttl,
            "expires_at_ms": timestamp + bounded_ttl,
        }
    )
    if center is not None:
        payload["error_x_norm"] = round(center["x"] - 0.5, 6)
        payload["error_y_norm"] = round(center["y"] - 0.5, 6)
    else:
        payload["error_x_norm"] = None
        payload["error_y_norm"] = None
    return payload


def is_perception_message(payload: Mapping[str, Any]) -> bool:
    message_type = _clean_text(payload.get("type") or payload.get("message_type")).lower()
    return message_type in PERCEPTION_TYPES


def is_execution_message(payload: Mapping[str, Any]) -> bool:
    message_type = _clean_text(payload.get("type") or payload.get("message_type")).lower()
    return message_type in EXECUTION_TYPES
