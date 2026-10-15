"""Apply each visual command only to its category owner."""
from __future__ import annotations

import time
import json
from typing import Any

from common.vision_protocol import COMMAND_BUSINESS_FIELDS, command_is_expired
from common.command_queue import is_management
from unified_runtime.interaction_context import TASK_KINDS, OBJECT_CLEAR_ACTIONS, command_kind


REJECTED = {"rejected", "failed", "ignored", "command_ignored"}


def route_command(command: dict[str, Any], *, context, face_engine, object_engine,
                  face_attention, object_attention, gesture_pipeline, registration_api,
                  at_ms: int | None = None, result_sink=None) -> bool:
    now = int(time.time() * 1000) if at_ms is None else at_ms
    command = dict(command)
    context.failed_kind = None
    def report(state, reason):
        if result_sink is not None:
            result_sink(command, state, reason)
    rejected_reason = "command_rejected"
    if is_management(command):
        # Management has its own lifecycle and queue; it must not rebind an
        # interlocutor or place an unrelated perception engine in standby.
        if command_is_expired(command, at_ms=now):
            events = [{**command, "state": "failed", "error": "command_expired"}]
        else:
            try:
                if command.get("action") == "delete_face":
                    registration_api.record_events([{**command, "state": "started"}])
                events = face_engine.apply_command(command)
            except Exception as exc:
                events = [{**command, "state": "failed", "error": str(exc)}]
        registration_api.record_events(events)
        return not any(event.get("state") in REJECTED for event in events)
    if command.get("action") == "track_visual":
        query = command.get("name") or command.get("query")
        is_face = bool(query and query in face_engine.library.person_names())
        command.update(action="track_face" if is_face else "track_object",
                       target="face" if is_face else "object")
    tracking_request = str(command.get("action") or "").startswith("track_")
    signature = json.dumps({key: command[key] for key in COMMAND_BUSINESS_FIELDS if key in command},
                           sort_keys=True, ensure_ascii=False)
    kind = command_kind(command)
    previous_task = context.task_for(kind) if kind is not None else None
    request_id = command.get("request_id") or command.get("command_id")
    if tracking_request and request_id is not None and any(
        task_kind != kind and str(task.command.get("request_id") or task.command.get("command_id")) == str(request_id)
        for task_kind, task in context.active_tasks.items()
    ):
        # RuntimeStatus and callers identify one operation by request_id.
        # Parallel categories need distinct IDs, not colliding status entries.
        context.last_reason = "request_id_conflict"
        report("rejected", "request_id_conflict")
        return False
    if tracking_request and previous_task is not None and request_id is not None and str(
        previous_task.command.get("request_id") or previous_task.command.get("command_id")
    ) == str(request_id):
        if previous_task.command.get("_request_signature") == signature:
            context.last_reason = "idempotent"
            return True
        context.last_reason = "request_id_conflict"
        report("rejected", "request_id_conflict")
        return False
    if tracking_request:
        command["_request_signature"] = signature
    decision = context.prepare_command(command, at_ms=now)
    if not decision.accepted:
        registration_api.record_events([{**command, "state": "failed", "error": decision.reason}])
        context.last_reason = decision.reason
        report("rejected", decision.reason)
        return False
    command = decision.command
    action, target = command.get("action", ""), command.get("target", "")
    tracking = action in {"track_face", "track_object", "track_gesture", "track_visual"}
    global_clear = action == "clear_tracking" and target in {"", "visual", "all"}
    scopes = TASK_KINDS if global_clear else ((kind,) if kind is not None else ())
    if not scopes or (not tracking and action != "clear_tracking" and action not in OBJECT_CLEAR_ACTIONS):
        context.last_reason = "unsupported_command"
        report("rejected", "unsupported_command")
        return False

    def apply_face(payload=None) -> bool:
        nonlocal rejected_reason
        prepared = face_attention.prepare_command(command if payload is None else payload)
        if action == "delete_face":
            registration_api.record_events([{**prepared, "state": "started"}])
        events = face_engine.apply_command(prepared)
        registration_api.record_events(events)
        accepted = not any(event.get("state") in REJECTED for event in events)
        if not accepted:
            rejected_reason = next((event.get("error") or event.get("reason") or event.get("state")
                                    for event in events if event.get("state") in REJECTED), rejected_reason)
        face_attention.apply_command(prepared, accepted=accepted, at_ms=now)
        return accepted

    def apply_object(payload=None) -> bool:
        nonlocal rejected_reason
        prepared = object_attention.prepare_command(command if payload is None else payload)
        events = object_engine.apply_command(prepared)
        accepted = not any(event.get("state") in REJECTED for event in events)
        if not accepted:
            rejected_reason = next((event.get("error") or event.get("reason") or event.get("state")
                                    for event in events if event.get("state") in REJECTED), rejected_reason)
        object_attention.apply_command(prepared, accepted=accepted)
        return accepted

    def apply_scope(scope, payload=None):
        if scope == "face":
            return apply_face(payload)
        if scope == "object":
            return apply_object(payload)
        gesture_pipeline.apply_command(command if payload is None else payload)
        return True

    try:
        accepted = True
        for scope in scopes:
            # A global clear must attempt every category even if one refuses.
            if not apply_scope(scope):
                accepted = False
        if accepted:
            if not context.commit_command(decision):
                raise RuntimeError("task_revision_changed")
            report("accepted" if tracking else "completed", "accepted" if tracking else "applied")
        elif global_clear:
            raise RuntimeError(rejected_reason)
        else:
            context.last_reason = rejected_reason
            report("rejected", rejected_reason)
        return accepted
    except Exception as exc:
        registration_api.record_events([{**command, "state": "failed", "error": str(exc)}])
        # An error can occur after a query changed. Only the attempted category
        # is rolled back; a global clear is the one operation affecting all.
        stop = {"action": "clear_tracking", "target": "all" if global_clear else kind}
        if command.get("issued_at_ms") is not None:
            stop["issued_at_ms"] = command["issued_at_ms"]
        # Cleanup is a local rollback, not a transport retry. Even if the
        # incoming TTL elapsed during failure, engine state must be revoked.
        engine_stop = {"action": "clear_tracking", "target": stop["target"]}
        for scope in scopes:
            try:
                apply_scope(scope, engine_stop)
            except Exception:
                pass
        context.commit_command(context.prepare_command(stop, at_ms=now))
        context.failed_kind = "all" if global_clear else kind
        context.last_reason = "command_failed"
        report("failed", str(exc))
        print(f"[COMMAND] failed action={action} error={exc}", flush=True)
        return False


def finish_timed_task(kind: str, *, face_engine, object_engine, face_attention, object_attention, gesture_pipeline=None) -> None:
    """Clear engine state only for the category already expired by its owner."""
    if kind == "face":
        face_engine.apply_command({"action": "clear_tracking", "target": "face"})
        face_attention.finish_task()
    elif kind == "gesture":
        if gesture_pipeline is not None:
            gesture_pipeline.apply_command({"action": "clear_tracking", "target": "gesture"})
    elif kind == "object":
        command = {"action": "clear_object_tracking", "target": "object"}
        object_engine.apply_command(command)
        object_attention.apply_command(command)


def bind_task_owner(context, *, face_engine, object_engine) -> None:
    """Unified engines consult their category view; standalone gates stay local."""
    face_engine.gate = context.engine_gate("face")
    object_engine.command_state.tracking_gate = context.engine_gate("object")
