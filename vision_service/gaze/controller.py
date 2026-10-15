"""Who the robot looks at.

The brain sets intent through ``look_at`` / ``release``; this controller turns
it into one target per frame.  Without an intent the default policy is the
largest visible face (integer source-pixel area, ties keep the current target).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable

from vision_service.types import PeopleFrame, Person


@dataclass(frozen=True, slots=True)
class GazeDecision:
    person: Person | None
    mode: str  # "default" | "locked"
    state: str  # default: "tracking" | "idle"; locked: "tracking" | "waiting"
    subject_id: str | None
    request_id: str | None
    ambiguous: bool = False


@dataclass(slots=True)
class _Intent:
    kind: str  # "name" | "subject"
    value: str
    request_id: str | None
    started_ms: int
    until_ms: int | None
    name: str | None  # identity learned for a subject lock, used to re-acquire
    last_seen_ms: int
    subject_id: str | None = None


def _face_area(person: Person) -> int:
    return person.face.box.int_area() if person.face is not None else 0


def _body_area(person: Person) -> float:
    return person.body.area if person.body is not None else 0.0


class GazeController:
    def __init__(self, lost_timeout_ms: int = 5000, *, clock=None) -> None:
        self.lost_timeout_ms = max(500, int(lost_timeout_ms))
        self._clock = clock or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        self._intent: _Intent | None = None
        self._people: PeopleFrame | None = None
        self._current_subject: str | None = None
        self._last_decision = GazeDecision(None, "default", "idle", None, None)
        self._last_event: dict[str, Any] | None = None

    # ------------------------------------------------------------ commands
    def look_at(self, target: Any, *, request_id: str | None = None, duration_ms: int = 0,
                known_names: Iterable[str] | None = None) -> tuple[int, dict[str, Any]]:
        """Validate and apply an intent; answer from the most recent frame."""
        if not isinstance(target, dict) or len(target) != 1:
            return 400, {"ok": False, "error": "target_must_have_exactly_one_of_name_subject_id_largest"}
        if type(duration_ms) is not int or duration_ms < 0:
            return 400, {"ok": False, "error": "invalid_duration_ms"}
        (kind, value), = target.items()
        if kind == "largest":
            if value is not True:
                return 400, {"ok": False, "error": "largest_must_be_true"}
            return 200, self.release(request_id=request_id, reason="largest_requested")
        if kind not in {"name", "subject_id"} or not isinstance(value, str) or not value.strip():
            return 400, {"ok": False, "error": "invalid_target"}
        value = value.strip()
        if kind == "name" and known_names is not None and value not in set(known_names):
            return 404, {"ok": False, "error": "unknown_name", "name": value}
        now = self._clock()
        with self._lock:
            people = self._people
            learned = None
            if kind == "subject_id" and people is not None:
                found = people.find(value)
                learned = found.name if found is not None and found.identity_state == "identified" else None
            self._intent = _Intent("name" if kind == "name" else "subject", value, request_id, now,
                                   now + duration_ms if duration_ms else None, learned, now)
            person, ambiguous = self._resolve(people) if people is not None else (None, False)
            self._intent.subject_id = person.subject_id if person else None
            state = "tracking" if person else "waiting"
            self._last_event = {"event": "look_at", "request_id": request_id, "target": {kind: value}, "at_ms": now}
        return 200, {"ok": True, "request_id": request_id, "state": state, "visible": person is not None,
                     "subject_id": person.subject_id if person else None, "ambiguous": ambiguous}

    def release(self, *, request_id: str | None = None, reason: str = "released") -> dict[str, Any]:
        with self._lock:
            previous = self._intent
            self._intent = None
            self._last_event = {"event": "release", "reason": reason, "request_id": request_id,
                                "released_request_id": previous.request_id if previous else None,
                                "at_ms": self._clock()}
        return {"ok": True, "request_id": request_id, "state": "default", "released": previous is not None}

    # ----------------------------------------------------------- per frame
    def update(self, people: PeopleFrame) -> GazeDecision:
        now = self._clock()
        with self._lock:
            self._people = people
            intent = self._intent
            if intent is not None and intent.until_ms is not None and now >= intent.until_ms:
                self._intent = intent = None
                self._last_event = {"event": "release", "reason": "duration_elapsed", "at_ms": now}
            if intent is not None:
                person, ambiguous = self._resolve(people)
                if person is not None:
                    intent.last_seen_ms = now
                    intent.subject_id = person.subject_id
                    if person.identity_state == "identified" and person.name:
                        intent.name = intent.name or person.name
                    self._current_subject = person.subject_id
                    decision = GazeDecision(person, "locked", "tracking", person.subject_id,
                                            intent.request_id, ambiguous)
                elif now - intent.last_seen_ms >= self.lost_timeout_ms:
                    self._intent = None
                    self._last_event = {"event": "release", "reason": "target_lost",
                                        "request_id": intent.request_id, "at_ms": now}
                    decision = self._default(people)
                else:
                    decision = GazeDecision(None, "locked", "waiting", intent.subject_id, intent.request_id)
            else:
                decision = self._default(people)
            self._last_decision = decision
            return decision

    def _default(self, people: PeopleFrame) -> GazeDecision:
        faces = [person for person in people.people if _face_area(person) > 0]
        if not faces:
            self._current_subject = None
            return GazeDecision(None, "default", "idle", None, None)
        largest = max(_face_area(person) for person in faces)
        tied = [person for person in faces if _face_area(person) == largest]
        chosen = next((person for person in tied if person.subject_id == self._current_subject),
                      min(tied, key=lambda person: person.subject_id))
        self._current_subject = chosen.subject_id
        return GazeDecision(chosen, "default", "tracking", chosen.subject_id, None)

    def _resolve(self, people: PeopleFrame) -> tuple[Person | None, bool]:
        intent = self._intent
        if intent is None:
            return None, False
        if intent.kind == "subject":
            found = people.find(intent.value) or (people.find(intent.subject_id) if intent.subject_id else None)
            if found is not None or not intent.name:
                return found, False
            name = intent.name
        else:
            name = intent.value
        matches = [person for person in people.people
                   if person.name == name and person.identity_state == "identified"]
        if not matches:
            return None, False
        current = next((person for person in matches if person.subject_id == intent.subject_id), None)
        best = current or max(matches, key=lambda person: (_face_area(person), _body_area(person)))
        return best, len(matches) > 1

    # -------------------------------------------------------------- status
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            intent = self._intent
            decision = self._last_decision
            return {
                "mode": decision.mode,
                "state": decision.state,
                "subject_id": decision.subject_id,
                "request_id": decision.request_id,
                "ambiguous": decision.ambiguous,
                "intent": None if intent is None else {
                    "target": {"name" if intent.kind == "name" else "subject_id": intent.value},
                    "request_id": intent.request_id, "started_ms": intent.started_ms,
                    "until_ms": intent.until_ms, "last_seen_ms": intent.last_seen_ms,
                },
                "last_event": dict(self._last_event) if self._last_event else None,
            }
