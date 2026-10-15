"""Local HTTP registration/deletion commands with queryable engine results."""

from __future__ import annotations

import json
import copy
import queue
import threading
import time
import uuid
import os
import secrets
import hmac
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Callable
from urllib.parse import quote, unquote, urlsplit

from face_runtime.face_library import FaceLibrary, clean_face_id, clean_person_name
from unified_runtime.face_operation_store import FaceOperationStore


REGISTER_PATH = "/api/face/register"
DELETE_PATH = "/api/face/delete"
CANCEL_PATH = "/api/face/cancel"
ACTION_PATHS = {"register_face": REGISTER_PATH, "delete_face": DELETE_PATH, "cancel_register_face": CANCEL_PATH}


class FaceRegistrationHttpApi:
    """Queue face management on Unified's owner thread and expose results.

    The historical class/config names remain compatible with existing callers.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None,
        command_queue: queue.Queue[dict[str, Any]],
        *,
        default_samples: int = 18,
        face_library: FaceLibrary | None = None,
        state_path: Path | None = None,
        health_provider: Callable[[], Mapping[str, Any]] | None = None,
        vision_state_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        values = dict(config or {})
        self.enabled = bool(values.get("enabled", True))
        self.require_auth = bool(values.get("require_auth", False))
        self.auth_token_env = str(values.get("auth_token_env") or "VISION_FACE_API_TOKEN")
        token_path = Path(str(values.get("auth_token_file") or "face_api.token"))
        self.auth_token_file = token_path if token_path.is_absolute() else (
            (state_path.parent if state_path is not None else Path(__file__).resolve().parents[1] / "runtime_state")
            / token_path
        )
        self._auth_token = ""
        self.health_provider = health_provider
        self.vision_state_provider = vision_state_provider
        self.host = str(values.get("host") or "127.0.0.1").strip()
        self.port = max(0, min(65_535, int(values.get("port", 8766))))
        self.default_samples = max(
            1,
            min(100, int(values.get("default_samples", default_samples))),
        )
        self.max_status_entries = max(
            10, int(values.get("max_status_entries", 100))
        )
        self.terminal_display_ms = max(
            0, int(values.get("terminal_display_ms", 1_500))
        )
        self.command_queue = command_queue
        self._lock = threading.RLock()
        self.face_library = face_library
        self._store = FaceOperationStore(state_path)
        self._records = self._store.load()
        self._closed = False
        for face_id, record in self._records.items():
            changed = False
            for status in record["operations"].values():
                if status.get("state") in {"queued", "started", "progress"}:
                    status.update(state="failed", error="runtime_restarted", updated_at_ms=int(time.time()*1000))
                    changed = True
            if changed:
                self._store.save(face_id, record)
        self._display_face_id = max(
            (key for key, record in self._records.items() if "register_face" in record["operations"]),
            key=lambda key: self._records[key]["operations"]["register_face"].get("updated_at_ms", 0),
            default=None,
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        port = (
            int(self._server.server_address[1])
            if self._server is not None
            else self.port
        )
        return f"http://{display_host}:{port}{REGISTER_PATH}"

    @property
    def delete_url(self) -> str:
        return self.url[:-len(REGISTER_PATH)] + DELETE_PATH

    @property
    def cancel_url(self) -> str:
        return self.url[:-len(REGISTER_PATH)] + CANCEL_PATH

    def start(self) -> None:
        if not self.enabled or self._server is not None:
            return
        if self.require_auth:
            self._auth_token = os.environ.get(self.auth_token_env, "").strip()
            if not self._auth_token:
                self.auth_token_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with self.auth_token_file.open("x", encoding="utf-8") as handle:
                        handle.write(secrets.token_urlsafe(32) + "\n")
                except FileExistsError:
                    pass
                self._auth_token = self.auth_token_file.read_text(encoding="utf-8").strip()
            if len(self._auth_token) < 24:
                raise ValueError("Face API authentication token must contain at least 24 characters")
        api = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(5.0)

            def _authorized(self) -> bool:
                if not api.require_auth:
                    return True
                scheme, _, token = self.headers.get("Authorization", "").partition(" ")
                if scheme.lower() == "bearer" and hmac.compare_digest(
                    token.encode("utf-8"), api._auth_token.encode("utf-8")
                ):
                    return True
                self._send(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"})
                return False

            def _send(self, status: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(
                    dict(payload),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
                path = urlsplit(self.path).path.rstrip("/") or "/"
                if path == "/health":
                    runtime = dict(api.health_provider()) if api.health_provider is not None else None
                    ready = runtime is None or bool(runtime.get("ready"))
                    self._send(
                        HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE,
                        {
                            "ok": ready,
                            "service": "face-registration",
                            "queue_size": api.command_queue.qsize(),
                            **({"runtime": runtime} if runtime is not None else {}),
                        },
                    )
                    return
                if not self._authorized():
                    return
                if path == "/api/vision/state":
                    if api.vision_state_provider is None:
                        self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "vision_state_unavailable"})
                    else:
                        self._send(HTTPStatus.OK, dict(api.vision_state_provider()))
                    return
                for action, base_path in ACTION_PATHS.items():
                    noun = {"register_face": "registrations", "delete_face": "deletions",
                            "cancel_register_face": "cancellations"}[action]
                    if path == base_path:
                        self._send(HTTPStatus.OK, {"ok": True, noun: api.list_statuses(action=action)})
                        return
                    prefix = base_path + "/"
                    if path.startswith(prefix):
                        face_id = unquote(path[len(prefix):]).strip()
                        status = api.get_status(face_id, action=action)
                        if status is None:
                            error = {"register_face": "registration_not_found", "delete_face": "deletion_not_found",
                                     "cancel_register_face": "cancellation_not_found"}[action]
                            self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": error,
                                                           "face_id": face_id, "request_id": face_id})
                        else:
                            self._send(HTTPStatus.OK, {"ok": True, **status})
                        return
                self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
                if not self._authorized():
                    return
                path = urlsplit(self.path).path.rstrip("/") or "/"
                if path not in ACTION_PATHS.values():
                    self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
                    return
                try:
                    content_length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    content_length = 0
                if content_length <= 0 or content_length > 16 * 1024:
                    self._send(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "invalid_content_length"},
                    )
                    return
                try:
                    payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                    return
                method = {REGISTER_PATH: api.enqueue, DELETE_PATH: api.enqueue_delete,
                          CANCEL_PATH: api.enqueue_cancel}[path]
                response_status, response = method(payload)
                self._send(response_status, response)

            def log_message(self, format: str, *args: Any) -> None:
                print(
                    f"[FACE_HTTP] {self.client_address[0]} {format % args}",
                    flush=True,
                )

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="face-registration-http",
            daemon=True,
        )
        self._thread.start()
        print(f"[FACE_HTTP] register={self.url} delete={self.delete_url}", flush=True)

    def close(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.shutdown()
            server.server_close()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._closed = True
            self._store.close()

    @staticmethod
    def _active(status: Mapping[str, Any] | None) -> bool:
        return bool(status and status.get("state") in {"queued", "started", "progress"})

    def _commit(self, face_id: str, record: dict[str, Any] | None) -> None:
        self._store.save(face_id, record)
        previous = self._records.get(face_id, {}).get("operations", {}).get("register_face")
        registration = record.get("operations", {}).get("register_face") if record else None
        if registration is not None and registration != previous:
            self._display_face_id = face_id
        if record is None:
            self._records.pop(face_id, None)
        else:
            self._records[face_id] = record

    @staticmethod
    def _public(record: Mapping[str, Any], status: Mapping[str, Any]) -> dict[str, Any]:
        result = {key: value for key, value in status.items() if not key.startswith("_") and key != "id"}
        result.update(face_id=record["face_id"], request_id=record["face_id"],
                      name=record.get("name"), registered=bool(record.get("registered")))
        return result

    def _identity(self, face_id: str | None, name: str | None) -> dict[str, Any]:
        if face_id is None and name:
            face_id = next((key for key, value in self._records.items() if value.get("name") == name), None)
            if face_id is None and self.face_library is not None:
                person = self.face_library.find_person(self.face_library.load_db(), name)
                if person is not None:
                    face_id = str(person.get("face_id") or person["id"])
        face_id = face_id or f"face_{uuid.uuid4().hex[:16]}"
        record = copy.deepcopy(self._records.get(face_id) or {
            "face_id": face_id, "name": None, "registered": False,
            "cycle": 0, "sequence": 0, "operations": {},
        })
        if name and record.get("name") and name != record["name"]:
            raise ValueError("face_id is already bound to another name")
        name = name or record.get("name")
        person = None
        if self.face_library is not None:
            person = self.face_library.resolve_face_id(face_id, name_hint=name)
            if person is not None:
                name = str(person["name"])
        if name and any(key != face_id and value.get("name") == name for key, value in self._records.items()):
            raise ValueError("name is already bound to another face_id")
        record["name"] = name
        # Reconcile an out-of-band gallery deletion/re-registration when idle.
        # A new ID still goes through the engine once to bind legacy gallery data.
        if self.face_library is not None and face_id in self._records and not any(
            self._active(value) for value in record["operations"].values()
        ):
            record["registered"] = bool(person and person.get("registration_state") != "registering"
                                        and self.face_library.image_files(self.face_library.person_dir(person)))
        return record

    def enqueue(self, payload: Any) -> tuple[int, dict[str, Any]]:
        return self._enqueue(payload, action="register_face")

    def enqueue_delete(self, payload: Any) -> tuple[int, dict[str, Any]]:
        return self._enqueue(payload, action="delete_face")

    def is_cancel_requested(self, face_id: str, operation_id: str | None) -> bool:
        """Read by the owner before starting work or committing its background index."""
        if operation_id is None:
            return False
        with self._lock:
            cancellation = self._records.get(str(face_id), {}).get("operations", {}).get("cancel_register_face")
            return bool(cancellation and cancellation.get("_cancel_face_operation_id") == operation_id
                        and cancellation.get("state") in {"queued", "started", "progress", "completed"})

    def enqueue_cancel(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "json_object_required"}
        try:
            face_id = clean_face_id(payload.get("face_id", payload.get("request_id")))
            if payload.get("face_id") is not None and payload.get("request_id") is not None:
                if face_id != clean_face_id(payload["request_id"]):
                    raise ValueError("face_id and request_id must match")
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_face_id", "detail": str(exc)}
        with self._lock:
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "service_stopped"}
            self._expire_queued()
            original = self._records.get(face_id)
            if original is None:
                return HTTPStatus.NOT_FOUND, {"ok": False, "error": "registration_not_found", "face_id": face_id}
            if payload.get("name") is not None and payload["name"] != original.get("name"):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "face_id_conflict"}
            record = copy.deepcopy(original)
            registration = record["operations"].get("register_face")
            existing = record["operations"].get("cancel_register_face")
            operation_id = ((registration or {}).get("_face_operation_id")
                            or (registration or {}).get("_registration_cancel_key"))
            if existing and existing.get("_cancel_face_operation_id") == operation_id and (
                self._active(existing) or existing.get("state") == "completed"
            ):
                return HTTPStatus.OK, {"ok": True, "idempotent": True, **self._public(record, existing)}
            if not self._active(registration) or operation_id is None:
                return HTTPStatus.CONFLICT, {"ok": False, "error": "registration_not_active", "face_id": face_id}
            now = int(time.time() * 1000)
            token = uuid.uuid4().hex
            record["sequence"] += 1
            status = {"action": "cancel_register_face", "state": "queued", "updated_at_ms": now,
                      "expires_at_ms": now + 120000, "status_url": CANCEL_PATH + "/" + quote(face_id, safe=""),
                      "_face_operation_id": token, "_cancel_face_operation_id": operation_id,
                      "_cycle": record["cycle"], "_sequence": record["sequence"]}
            command = {"type": "vision.command", "action": "cancel_register_face", "target": "face",
                       "source": "http", "priority": 90, "face_id": face_id, "request_id": face_id,
                       "name": record.get("name"), "_face_operation_id": token,
                       "_cancel_face_operation_id": operation_id, "issued_at_ms": now,
                       "ttl_ms": 120000, "expires_at_ms": now + 120000}
            record["operations"]["cancel_register_face"] = status
            registration["cancel_requested"] = True
            self._commit(face_id, record)
            try:
                self.command_queue.put_nowait(command)
            except queue.Full:
                self._commit(face_id, original)
                return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "command_queue_full"}
            return HTTPStatus.ACCEPTED, {"ok": True, **self._public(record, status)}

    def _enqueue(self, payload: Any, *, action: str) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "json_object_required"}
        try:
            raw_id = payload.get("face_id", payload.get("request_id"))
            face_id = clean_face_id(raw_id) if raw_id is not None else None
            if payload.get("face_id") is not None and payload.get("request_id") is not None:
                if clean_face_id(payload["face_id"]) != clean_face_id(payload["request_id"]):
                    raise ValueError("face_id and its request_id alias must match")
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_face_id", "detail": str(exc)}
        name = payload.get("name")
        if name is not None:
            try:
                if not isinstance(name, str):
                    raise ValueError("name must be a string")
                name = clean_person_name(name)
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_name", "detail": str(exc)}
        if face_id is None and name is None:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "face_id_or_name_required"}
        samples, track_id = None, None
        if action == "register_face":
            try:
                samples = int(payload.get("samples", self.default_samples))
                if not 1 <= samples <= 100:
                    raise ValueError()
            except (TypeError, ValueError, OverflowError):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_samples", "minimum": 1, "maximum": 100}
            if payload.get("track_id") is not None:
                try:
                    track_id = int(payload["track_id"])
                except (TypeError, ValueError, OverflowError):
                    return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_track_id"}

        with self._lock:
            if self._closed:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "service_stopped"}
            self._expire_queued()
            try:
                record = self._identity(face_id, name)
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "face_id_conflict", "detail": str(exc)}
            face_id, name = record["face_id"], record.get("name")
            if action == "register_face" and not name:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "name_required_for_registration"}
            operations = record["operations"]
            existing = operations.get(action)
            if self._active(existing):
                return HTTPStatus.OK, {"ok": True, "idempotent": True, **self._public(record, existing)}

            registration = operations.get("register_face")
            deletion = operations.get("delete_face")
            if action == "delete_face" and self._active(registration):
                return HTTPStatus.CONFLICT, {
                    "ok": False, "error": "registration_in_progress", "face_id": face_id,
                    "active": self._public(record, registration),
                }
            if action == "register_face":
                if self._active(deletion):
                    return HTTPStatus.CONFLICT, {"ok": False, "error": "deletion_in_progress", "face_id": face_id}
                # One camera registration session at a time. Deletions of
                # OTHER people remain allowed and execute on the same owner.
                for other_id, other in self._records.items():
                    active = other["operations"].get("register_face")
                    if other_id != face_id and self._active(active):
                        return HTTPStatus.CONFLICT, {
                            "ok": False, "error": "registration_in_progress",
                            "active": self._public(other, active),
                        }
            completed_repeat = bool(existing and (
                (action == "register_face" and existing["state"] == "completed" and record["registered"])
                or (action == "delete_face" and existing["state"] in {"completed", "not_found"}
                    and not record["registered"] and existing.get("_cycle") == record["cycle"])
            ))
            if completed_repeat:
                return HTTPStatus.OK, {"ok": True, "idempotent": True, **self._public(record, existing)}

            previous = copy.deepcopy(self._records.get(face_id))
            now = int(time.time() * 1000)
            token = uuid.uuid4().hex
            record["sequence"] += 1
            if action == "register_face":
                record["cycle"] += 1
            status = {
                "face_id": face_id, "request_id": face_id, "action": action,
                "state": "queued", "name": name, "updated_at_ms": now,
                "expires_at_ms": now + 120_000,
                "status_url": ACTION_PATHS[action] + "/" + quote(face_id, safe=""),
                "_face_operation_id": token, "_cycle": record["cycle"], "_sequence": record["sequence"],
            }
            command = {
                "type": "vision.command", "message_type": "vision.command",
                "action": action, "intent": action, "target": "face", "reference": "scene",
                "source": "http", "priority": 90, "face_id": face_id,
                "request_id": face_id, "command_id": face_id, "_face_operation_id": token,
                "issued_at_ms": now, "received_at_ms": now, "ttl_ms": 120_000, "expires_at_ms": now + 120_000,
            }
            if name:
                command["name"] = name
            if action == "register_face":
                command["samples"] = samples
                if track_id is not None:
                    command["track_id"] = track_id
                status.update(saved=0, target_samples=samples, track_id=track_id)
            operations[action] = status
            self._commit(face_id, record)
            try:
                self.command_queue.put_nowait(command)
            except queue.Full:
                self._commit(face_id, previous)
                return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "command_queue_full"}
            return HTTPStatus.ACCEPTED, {"ok": True, **self._public(record, status)}

    def record_events(self, events: Any) -> None:
        if not isinstance(events, (list, tuple)):
            return
        ranks = {"queued": 0, "started": 1, "progress": 2, "completed": 3,
                 "failed": 3, "cancelled": 3, "not_found": 3, "rejected": 3}
        with self._lock:
            for event in events:
                if not isinstance(event, Mapping):
                    continue
                action = str(event.get("action") or "").lower()
                if action not in ACTION_PATHS:
                    continue
                try:
                    face_id = clean_face_id(event.get("face_id") or event.get("request_id"))
                except ValueError:
                    continue
                token = event.get("_face_operation_id")
                if token is None and face_id not in self._records and event.get("name"):
                    # Legacy room commands used an operation request_id. Attach
                    # their result to the existing person, not a second binding.
                    face_id = next((key for key, value in self._records.items()
                                    if value.get("name") == event["name"]), face_id)
                record = copy.deepcopy(self._records.get(face_id) or {
                    "face_id": face_id, "name": event.get("name"), "registered": False,
                    "cycle": 0, "sequence": 0, "operations": {},
                })
                if event.get("name") and record.get("name") not in {None, event["name"]}:
                    continue
                if event.get("name"):
                    record["name"] = event["name"]
                previous = record["operations"].get(action)
                state = str(event.get("state") or "")
                legacy = token is None and event.get("request_id") != face_id
                if legacy and state == "started" and (
                    previous is None or not self._active(previous)
                    or previous.get("_legacy_request_id") != event.get("request_id")
                ):
                    previous = None
                    if action == "register_face":
                        record["cycle"] += 1
                if previous and (
                    token is not None or event.get("face_id") is not None
                ) and token != previous.get("_face_operation_id"):
                    continue
                if previous and previous.get("_legacy_request_id") and legacy:
                    if event.get("request_id") != previous["_legacy_request_id"]:
                        continue
                if previous:
                    old_state = previous.get("state")
                    if ranks.get(old_state, -1) > ranks.get(state, -1):
                        continue
                    if ranks.get(old_state) == 3 and old_state != state:
                        continue
                else:
                    record["sequence"] += 1
                    previous = {"_sequence": record["sequence"], "_cycle": record["cycle"],
                                "_face_operation_id": token}
                    if legacy:
                        previous["_legacy_request_id"] = event.get("request_id")
                merged = {**previous, **dict(event), "face_id": face_id, "request_id": face_id,
                          "updated_at_ms": int(time.time()*1000),
                          "status_url": ACTION_PATHS[action] + "/" + quote(face_id, safe="")}
                if action == "cancel_register_face" and state == "completed":
                    registration = record["operations"].get("register_face", {})
                    registration_key = registration.get("_face_operation_id") or registration.get("_registration_cancel_key")
                    if (registration.get("state") == "cancelled" and registration_key is not None
                            and registration_key == merged.get("_cancel_face_operation_id")):
                        merged["cancelled"] = True
                if action == "register_face":
                    merged["saved"] = max(int(previous.get("saved") or 0), int(merged.get("saved") or 0))
                    if state == "completed":
                        record["registered"] = True
                elif action == "delete_face" and (state in {"completed", "not_found"} or merged.get("deleted") is True) and merged.get("_cycle") == record["cycle"]:
                    record["registered"] = False
                record["operations"][action] = merged
                self._commit(face_id, record)

    def _expire_queued(self) -> None:
        now = int(time.time()*1000)
        for face_id, current in list(self._records.items()):
            if not any(status.get("state") == "queued" and int(status.get("expires_at_ms") or now + 1) <= now
                       for status in current["operations"].values()):
                continue
            record = copy.deepcopy(current)
            changed = False
            for status in record["operations"].values():
                if status.get("state") == "queued" and int(status.get("expires_at_ms") or now + 1) <= now:
                    status.update(state="failed", error="command_expired", updated_at_ms=now)
                    if status["action"] == "delete_face":
                        status["deleted"] = False
                    changed = True
            if changed:
                self._commit(face_id, record)

    def get_status(self, face_id: str, *, action: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            self._expire_queued()
            record = self._records.get(str(face_id))
            if record is None:
                return None
            status = (record["operations"].get(action) if action is not None else
                      max(record["operations"].values(), key=lambda value: value.get("_sequence", 0), default=None))
            return self._public(record, status) if status else None

    def list_statuses(self, *, action: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self._expire_queued()
            records = [self._public(record, status) for record in self._records.values()
                       for key, status in record["operations"].items() if action is None or key == action]
            records.sort(key=lambda value: (self._active(value), value.get("updated_at_ms", 0)), reverse=True)
            return records[:self.max_status_entries]

    def display_status(self, *, at_ms: int | None = None) -> dict[str, Any] | None:
        now = int(time.time()*1000) if at_ms is None else int(at_ms)
        with self._lock:
            record = self._records.get(self._display_face_id)
            status = record["operations"].get("register_face") if record else None
            if status and (self._active(status) or now - int(status.get("updated_at_ms") or 0) <= self.terminal_display_ms):
                return self._public(record, status)
        return None
