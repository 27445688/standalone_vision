"""Category-scoped visual tasks sharing one observation and actor resolver.

Face, Object and Gesture keep independent priorities and deadlines. Global
clear still pauses all, while each task resolves hands from its own actor.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any, Mapping
from types import MappingProxyType

from common.vision_protocol import TrackingPriorityGate, command_is_expired


@dataclass(frozen=True)
class InteractionDecision:
    accepted: bool
    reason: str
    command: dict[str, Any]
    revision: int
    at_ms: int


@dataclass(frozen=True)
class VisualTask:
    kind: str
    command: dict[str, Any]
    deadline_ms: int | None


TASK_KINDS = ("face", "object", "gesture")
OBJECT_CLEAR_ACTIONS = frozenset({"clear_object_tracking", "cancel_object_tracking", "stop_object_tracking",
    "resume_object_tracking", "resume_object_attention", "restore_object_tracking"})


def command_kind(command: Mapping[str, Any]) -> str | None:
    action = str(command.get("action") or "").strip().lower()
    if action in {"track_face", "track_object", "track_gesture"}:
        return action.removeprefix("track_")
    if action in OBJECT_CLEAR_ACTIONS:
        return "object"
    target = str(command.get("target") or "").strip().lower()
    return target if target in TASK_KINDS else None


class _EngineTrackingGate:
    """Read-only authorization view; only the interaction owner commits tasks.

    Legacy engines use a normal TrackingPriorityGate. Unified injects this view
    so engine standby/clear paths cannot retain or release a second reservation.
    """
    def __init__(self, owner, kind):
        self.owner = owner
        self.kind = kind

    def try_acquire(self, command):
        return copy.copy(self.owner._gates[self.kind]).try_acquire(command)

    def clear(self, command=None):
        # The router commits a successful command through the owner.
        pass

    def __getattr__(self, name):
        return getattr(self.owner._gates[self.kind], name)


class InteractionContext:
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        config = dict(config or {})
        self.enabled = bool(config.get("enabled", True))
        self.max_age_ms = max(100, int(config.get("max_observation_age_ms", 500)))
        self.dialogue_hold_ms = max(500, int(config.get("dialogue_hold_ms", 4000)))
        self.return_hold_ms = max(500, int(config.get("return_hold_ms", 3000)))
        self.mode = "idle"
        self.dialogue_partner: dict[str, Any] | None = None
        self._tasks: dict[str, VisualTask] = {}
        self.face_paused = False
        self.expired_kind: str | None = None
        self.expired_task: VisualTask | None = None
        self.failed_kind: str | None = None
        self._dialogue_until = 0
        self._observed_at = 0
        self._faces: list[dict] = []
        self._people: list[dict] = []
        self._entities: list[dict] = []
        self._revision = 0
        self._gates = {kind: TrackingPriorityGate() for kind in TASK_KINDS}
        self.last_reason = "initializing"

    @property
    def active_tasks(self) -> Mapping[str, VisualTask]:
        return MappingProxyType(dict(self._tasks))

    @property
    def active_task(self) -> VisualTask | None:
        """Compatibility summary only; category work uses task_for(kind)."""
        key = next(reversed(self._tasks), None)
        return self._tasks.get(key)

    def task_for(self, kind: str) -> VisualTask | None:
        return self._tasks.get(kind)

    @property
    def object_request_id(self):
        task = self.task_for("object")
        return task.command.get("request_id") if task else None

    def engine_gate(self, kind: str):
        if kind not in TASK_KINDS:
            raise ValueError(f"unsupported task kind: {kind}")
        return _EngineTrackingGate(self, kind)

    def end_task(self, kind: str, *, at_ms: int, command=None) -> VisualTask | None:
        task = self._tasks.pop(kind, None)
        self._gates[kind].clear(command)
        self._revision += 1
        self._return_to_dialogue(at_ms)
        return task

    def observe(self, *, entities=(), face_tracks=(), person_tracks=(), at_ms: int) -> None:
        self._observed_at = at_ms
        self._entities = list(entities)
        self._faces = [t for t in face_tracks if t.get("fresh", True)
                       and t.get("state", "tracked") in {"tracked", "tracking", "active"}]
        self._people = [t for t in person_tracks if t.get("fresh", True)
                        and str(t.get("label", t.get("class", ""))).lower() == "person"]
        if self.dialogue_partner is not None:
            entity_id = self.dialogue_partner.get("entity_id")
            match = next((e for e in self._entities if entity_id is not None
                          and e.get("entity_id") == entity_id and e.get("face_track_id") is not None), None)
            if match is not None:
                self.dialogue_partner = dict(match)

    def _partner(self, payload: Mapping[str, Any], at_ms: int) -> dict | None:
        if not 0 <= at_ms - self._observed_at <= self.max_age_ms:
            return None
        entity_id = payload.get("speaker_entity_id")
        face_id = payload.get("speaker_face_track_id")
        person_id = payload.get("speaker_person_track_id")
        explicit = any(v is not None for v in (entity_id, face_id, person_id))
        criteria = {key: value for key, value in (
            ("entity_id", entity_id), ("face_track_id", face_id), ("person_track_id", person_id)
        ) if value is not None}
        if criteria:
            # Conflicting supplied identifiers or duplicate ownership must not
            # silently resolve through whichever entity appears first.
            matches = [e for e in self._entities if any(
                str(e.get(key)) == str(value) for key, value in criteria.items())]
            if len(matches) == 1 and all(
                str(matches[0].get(key)) == str(value) for key, value in criteria.items()
            ):
                return dict(matches[0])
            if matches:
                return None
        if face_id is not None and entity_id is None and person_id is None:
            matches = [f for f in self._faces if str(f.get("track_id")) == str(face_id)]
            if len(matches) == 1:
                return {"face_track_id": matches[0]["track_id"], "name": matches[0].get("name")}
        if explicit:
            return None
        if len(self._faces) == 1 and len(self._people) <= 1:
            face = self._faces[0]
            entity = next((e for e in self._entities
                           if str(e.get("face_track_id")) == str(face.get("track_id"))), None)
            return dict(entity) if entity else {"face_track_id": face.get("track_id"), "name": face.get("name")}
        return None

    def note_asr(self, payload: Mapping[str, Any], *, at_ms: int) -> None:
        if not self.enabled or not str(payload.get("text") or "").strip() or self.mode == "paused":
            return
        partner = self._partner(payload, at_ms)
        if partner is None:
            self.last_reason = "speaker_ambiguous" if len(self._faces) > 1 else "speaker_unavailable"
            return
        if self.active_task is not None and self.dialogue_partner is not None:
            identity = "entity_id" if self.dialogue_partner.get("entity_id") is not None else "face_track_id"
            if str(partner.get(identity)) != str(self.dialogue_partner.get(identity)):
                self.last_reason = "other_speaker_during_task"
                return
        self.dialogue_partner = partner
        self._dialogue_until = at_ms + self.dialogue_hold_ms
        if self.mode not in {"object_task", "face_task", "gesture_task"}:
            self.mode = "dialogue"

    def prepare_command(self, command: Mapping[str, Any], *, at_ms: int) -> InteractionDecision:
        prepared = dict(command)
        action = str(prepared.get("action") or "").lower()
        if action in {"cancel_object_tracking", "stop_object_tracking"}:
            prepared["action"] = action = "clear_object_tracking"
            prepared["target"] = "object"
        reason = "accepted"
        if command_is_expired(prepared, at_ms=at_ms):
            reason = "command_expired"
        duration = prepared.get("tracking_duration_ms")
        if duration is not None and (type(duration) is not int or duration < 0):
            reason = "invalid_tracking_duration_ms"
        if action.startswith("track_"):
            kind = command_kind(prepared)
            if kind is None:
                reason = "unsupported_task_kind"
            else:
                trial_gate = copy.copy(self._gates[kind])
                accepted, fields = trial_gate.try_acquire(prepared)
                if not accepted:
                    reason = fields.get("reason", "lower_priority")
        reference = str(prepared.get("reference") or "").lower()
        explicit_speaker = any(prepared.get(k) is not None for k in (
            "speaker_entity_id", "speaker_face_track_id", "speaker_person_track_id"))
        partner = self._partner(prepared, at_ms)
        if partner is not None:
            prepared["_interaction_partner"] = partner
            prepared["actor_person_track_id"] = partner.get("person_track_id")
            if reference == "speaker" and prepared.get("track_id") is None:
                prepared["track_id"] = partner.get("face_track_id")
                if prepared["track_id"] is None:
                    reason = "speaker_face_unavailable"
            prepared["speaker_confirmed"] = True
        elif explicit_speaker or reference == "speaker":
            reason = "speaker_ambiguous" if len(self._faces) > 1 else "speaker_unavailable"
        elif reference in {"held_by_hand", "pointing"} and max(len(self._faces), len(self._people)) > 1:
            reason = "actor_ambiguous"
        prepared["_tracking_started_at_ms"] = at_ms
        return InteractionDecision(reason == "accepted", reason, prepared, self._revision, at_ms)

    def commit_command(self, decision: InteractionDecision) -> bool:
        if not decision.accepted or decision.revision != self._revision:
            return False
        command = decision.command
        action = str(command.get("action") or "").lower()
        target = str(command.get("target") or "").lower()
        kind = command_kind(command)
        partner = command.get("_interaction_partner")
        if isinstance(partner, dict):
            self.dialogue_partner = dict(partner)
        self._revision += 1
        self.last_reason = "accepted"
        if action in {"track_face", "track_object", "track_gesture", "track_visual"}:
            if kind is None:
                return False
            accepted, _fields = self._gates[kind].try_acquire(command)
            if not accepted:
                return False
            duration = 3000 if command.get("intent") == "identify_face" else command.get("tracking_duration_ms")
            self._tasks.pop(kind, None)
            self._tasks[kind] = VisualTask(kind, dict(command), decision.at_ms + duration if duration else None)
            self.mode = f"{kind}_task"
            if kind == "face":
                self.face_paused = False
                self._dialogue_until = decision.at_ms + self.dialogue_hold_ms
        elif action == "clear_tracking" and target in {"", "visual", "all"}:
            self._tasks.clear()
            for gate in self._gates.values():
                gate.clear(command)
            self.mode = "paused"
            self.face_paused = True
            self.dialogue_partner = None
        elif action in OBJECT_CLEAR_ACTIONS or (action == "clear_tracking" and target == "object"):
            self.end_task("object", at_ms=decision.at_ms, command=command)
        elif action == "clear_tracking" and target == "face":
            self.dialogue_partner = None
            self.face_paused = True
            self.end_task("face", at_ms=decision.at_ms, command=command)
        elif action == "clear_tracking" and target == "gesture":
            self.end_task("gesture", at_ms=decision.at_ms, command=command)
        return True

    def _return_to_dialogue(self, at_ms: int) -> None:
        task = self.active_task
        self.mode = f"{task.kind}_task" if task else ("returning_dialogue" if self.dialogue_partner else "idle")
        self._dialogue_until = at_ms + self.return_hold_ms

    def tick(self, *, at_ms: int) -> bool:
        self.expired_kind = None
        self.expired_task = None
        for kind, task in self._tasks.items():
            if task.deadline_ms is not None and at_ms >= task.deadline_ms:
                self.expired_kind = kind
                self.expired_task = task
                self.end_task(kind, at_ms=at_ms)
                return True
        if not self._tasks and self.mode in {"dialogue", "returning_dialogue"} and at_ms >= self._dialogue_until:
            self.mode = "idle"
        return False

    def select_face(self, fallback: dict | None, *, face_tracks, at_ms: int) -> dict | None:
        if not self.enabled:
            return fallback
        if self.face_paused or self.mode == "paused":
            return None
        # The face selector owns the largest visible face. Dialogue binding
        # still owns the actor's hands; it must not replace the selected gaze.
        return fallback

    @staticmethod
    def _hand_center(hand) -> tuple[float, float] | None:
        points = hand.raw.get("landmarks") or []
        if points and isinstance(points[0], dict):
            return float(points[0]["x"]), float(points[0]["y"])
        box = hand.raw.get("bbox_norm")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            return (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2
        return None

    def filter_gesture(self, gesture, *, at_ms: int, kind: str | None = None):
        if not self.enabled:
            return gesture
        if self.mode == "paused":
            return replace(gesture, raw={}, event={"state": "stop", "active_finger_length_ratio": 0.0},
                           hands=[], pointing_ray=None, pointing_pose_valid=False)
        single_person = max(len(self._people), len(self._faces)) <= 1
        task = self.task_for(kind) if kind is not None else self.active_task
        task_bound = task is not None and bool(
            task.command.get("_interaction_partner")
            or task.command.get("actor_person_track_id") is not None)
        if single_person and not task_bound:
            return gesture
        partner = self.dialogue_partner or {}
        if task is not None:
            saved = task.command.get("_interaction_partner") or {}
            key = "entity_id" if saved.get("entity_id") is not None else "face_track_id"
            if saved.get(key) is not None:
                partner = self._partner({"speaker_" + key: saved[key]}, at_ms) or {}
            else:
                partner = {"person_track_id": task.command.get("actor_person_track_id")}
        actor = partner.get("person_track_id")
        if single_person and actor is None and partner:
            return gesture
        allowed = []
        if actor is not None and 0 <= at_ms - self._observed_at <= self.max_age_ms:
            for hand in gesture.hands:
                center = self._hand_center(hand)
                if center is None or not hand.is_fresh(at_ms):
                    continue
                owners = []
                for person in self._people:
                    box = person.get("bbox_norm")
                    if box and box[0] <= center[0] <= box[2] and box[1] <= center[1] <= box[3]:
                        owners.append(person.get("track_id"))
                if len(owners) == 1 and str(owners[0]) == str(actor):
                    allowed.append(hand)
        if not allowed:
            return replace(gesture, raw={}, event={"state": "stop", "active_finger_length_ratio": 0.0},
                           hands=[], pointing_ray=None, pointing_pose_valid=False)
        primary = allowed[0]
        return replace(gesture, raw=primary.raw, event=primary.event, hands=allowed,
                       pointing_ray=primary.pointing_ray, pointing_pose_valid=primary.pointing_pose_valid,
                       observed_frame_id=primary.observed_frame_id, captured_at_ms=primary.captured_at_ms)
