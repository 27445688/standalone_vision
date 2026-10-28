"""``vision.intent`` v1 (brain -> vision) and ``vision.intent.result`` (vision -> brain) on ``reb_main``.

Only ``type=vision.intent`` with ``data.version=1`` is ours; everything else on the
channel (``action_trigger``, receipts, ``asr``, our own echoed results) is ignored.
A request we cannot act on raises ``InvalidIntent``: when its ``intent_id`` can be
echoed the caller answers ``invalid_request``, otherwise it can only log it.  The
fields that only shape the wording (``question`` length, ``after_action``,
``conversation_id``) are read leniently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

INTENT_TYPE = "vision.intent"
RESULT_TYPE = "vision.intent.result"
VERSION = 1
ROUTES = ("cloud", "local")
MAX_QUESTION_CHARS = 200
MAX_MODEL_CHARS = 64
_INTENT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class InvalidIntent(ValueError):
    def __init__(self, intent_id: str | None, conversation_id: str, reason: str) -> None:
        super().__init__(reason)
        self.intent_id = intent_id
        self.conversation_id = conversation_id


@dataclass(frozen=True, slots=True)
class AfterAction:
    script_id: str
    receipt: str  # finished | dropped | timeout
    wait_ms: int | None


@dataclass(frozen=True, slots=True)
class IntentRequest:
    intent_id: str
    conversation_id: str
    route: str
    question: str
    fresh_frame: bool
    deadline_ms: int
    after_action: AfterAction | None
    received_ms: int  # vision-side Unix ms; the message's own ts is another machine's clock


def _after_action(value: Any) -> AfterAction | None:
    if not isinstance(value, dict):
        return None
    script_id, receipt, wait_ms = value.get("script_id"), value.get("receipt"), value.get("wait_ms")
    if not isinstance(script_id, str) or not isinstance(receipt, str):
        return None
    return AfterAction(script_id, receipt, wait_ms if type(wait_ms) is int else None)


def parse_intent(message: str | dict[str, Any], *, received_ms: int) -> IntentRequest | None:
    """The request in a ``reb_main`` message; None when the message is not a v1 vision.intent."""
    if isinstance(message, str):
        try:
            message = json.loads(message)
        except ValueError:
            return None
    if not isinstance(message, dict) or message.get("type") != INTENT_TYPE:
        return None
    data = message.get("data")
    if not isinstance(data, dict):
        raise InvalidIntent(None, "", "data must be an object")
    if data.get("version") != VERSION:
        return None
    conversation_id = data.get("conversation_id")
    conversation_id = conversation_id if isinstance(conversation_id, str) else ""
    intent_id = data.get("intent_id")
    if not isinstance(intent_id, str) or not intent_id:
        raise InvalidIntent(None, conversation_id, "intent_id must be a non-empty string")
    if not _INTENT_ID.match(intent_id):
        raise InvalidIntent(intent_id[:MAX_MODEL_CHARS], conversation_id, "intent_id must match [A-Za-z0-9_-]{1,64}")

    def reject(field: str) -> InvalidIntent:
        return InvalidIntent(intent_id, conversation_id, f"invalid {field}: {data.get(field)!r}")

    route, fresh, deadline, question = (data.get("route"), data.get("fresh_frame"), data.get("deadline_ms"),
                                        data.get("question", ""))
    if route not in ROUTES:
        raise reject("route")
    if type(fresh) is not bool:
        raise reject("fresh_frame")
    if type(deadline) is not int or deadline <= 0:
        raise reject("deadline_ms")
    if not isinstance(question, str):
        raise reject("question")
    return IntentRequest(intent_id, conversation_id, route, question.strip()[:MAX_QUESTION_CHARS], fresh,
                         deadline, _after_action(data.get("after_action")), int(received_ms))


def result_message(intent_id: str, conversation_id: str, *, status: str, route: str, model: str,
                   description: str, frame_after_request_ms: int | None, latency_ms: int | None,
                   error: str | None, now_ms: int) -> dict[str, Any]:
    return {"type": RESULT_TYPE, "ts": now_ms, "data": {
        "version": VERSION, "intent_id": intent_id, "conversation_id": conversation_id, "status": status,
        "route": route, "model": (model or "")[:MAX_MODEL_CHARS], "description": description,
        "frame_after_request_ms": frame_after_request_ms, "latency_ms": latency_ms, "error": error}}
