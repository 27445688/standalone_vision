"""Face registration, cancellation and deletion, owned by the main thread.

Ported from the v1 ``FaceEngine`` management code.  Samples are captured from
live face tracks into a staging session; the index is rebuilt by a background
worker and installed here only if the gallery did not change meanwhile.
Events use the v1 shape consumed by ``FaceManagementService.record_events``.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from vision_service.config import RegistrationConfig
from vision_service.gallery.index_worker import BackgroundFaceIndex
from vision_service.gallery.library import FaceLibrary, RegistrationSession, clean_face_id
from vision_service.perception.face_tracking import variance_of_laplacian

RESULT_DISPLAY_MS = 5000  # how long display() keeps showing a finished registration


def ensure_index(library: FaceLibrary, embedder: Callable[[Any], Any]) -> dict[str, Any] | None:
    """At startup: recover interrupted sessions and rebuild a missing or mismatched index.

    Switching face backends changes the embedding model, so its index is rebuilt
    from the shared sample images here instead of silently recognising nobody.
    """
    library.recover_interrupted_registrations()
    audit = library.audit(repair_orphans=False)
    samples = sum(len(library.image_files(library.person_dir(person)))
                  for person in library.load_db()["people"] if person.get("registration_state") != "registering")
    if samples and (not library.index_path.exists() or not audit.get("index_valid")
                    or not audit.get("model_labels_match")):
        return library.train(embedder, repair_orphans=True)
    return None


class RegistrationManager:
    def __init__(self, library: FaceLibrary, backend: Any, config: RegistrationConfig, *,
                 index_backend_factory: Callable[[], Any],
                 on_library_changed: Callable[[], Any],
                 cancel_requested: Callable[[str, str | None], bool] = lambda _face_id, _op: False,
                 clock: Callable[[], int] | None = None) -> None:
        self.library = library
        self.backend = backend
        self.config = config
        self.index_backend_factory = index_backend_factory
        self.on_library_changed = on_library_changed
        self.cancel_requested = cancel_requested
        self._clock = clock or (lambda: int(time.time() * 1000))
        self.session: RegistrationSession | None = None
        self.request_id: Any = None
        self.operation_id: str | None = None
        self.cancel_key: str | None = None
        self.started_at_ms = 0
        self.progress_at_ms = 0
        self._worker: BackgroundFaceIndex | None = None
        self._index_retries = 0
        self.last_result: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return self.session is not None

    # ------------------------------------------------------------- events
    def _event(self, action: str, state: str, request_id: Any, **fields: Any) -> dict[str, Any]:
        return {"action": action, "state": state, "request_id": request_id, **fields}

    def _command_event(self, command: dict[str, Any], state: str, **fields: Any) -> dict[str, Any]:
        meta = {"face_id": command.get("face_id"), "_face_operation_id": command.get("_face_operation_id")}
        return self._event(str(command.get("action")), state, command.get("request_id"), **{**meta, **fields})

    def _session_event(self, state: str, **fields: Any) -> dict[str, Any]:
        meta = {"face_id": getattr(self.session, "face_id", None) or self.request_id,
                "_face_operation_id": self.operation_id, "_registration_cancel_key": self.cancel_key}
        return self._event("register_face", state, self.request_id, **{**meta, **fields})

    # ----------------------------------------------------------- commands
    def apply(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        action = str(command.get("action") or "")
        expires = command.get("expires_at_ms")
        if isinstance(expires, int) and self._clock() >= expires:
            return [self._command_event(command, "failed", error="command_expired")]
        if action == "register_face":
            return self._register(command)
        if action == "cancel_register_face":
            return self._cancel(command)
        if action == "delete_face":
            return self._delete(command)
        return [self._command_event(command, "failed", error="unsupported_action")]

    def _register(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        name = str(command.get("name") or "").strip()
        if not name:
            return [self._command_event(command, "failed", error="name is required")]
        if self.session is not None:
            return [self._command_event(command, "failed", name=name, error="registration_in_progress")]
        try:
            self.library.recover_interrupted_registrations()
            face_id = clean_face_id(command["face_id"]) if command.get("face_id") is not None else None
            if face_id is not None:
                existing = self.library.resolve_face_id(face_id, name_hint=name)
                if existing is not None:
                    samples = self.library.image_files(self.library.person_dir(existing))
                    ready = existing.get("registration_state") == "completed" or (
                        existing.get("registration_state") is None
                        and str(existing["id"]) in self.library._read_labels())
                    if samples and ready:
                        self.library.ensure_person(name, face_id=face_id)
                        return [self._command_event(command, "completed", name=name, face_id=face_id,
                                                    saved=len(samples), target_samples=len(samples),
                                                    already_registered=True)]
            self.session = RegistrationSession(
                self.library, name, int(command.get("samples") or self.config.samples),
                self.config.sample_gap_s, self.config.min_face_width, self.config.min_blur,
                command.get("track_id"), face_id=face_id)
        except Exception as exc:
            return [self._command_event(command, "failed", name=name, error=str(exc))]
        self.request_id = command.get("request_id")
        self.started_at_ms = self.progress_at_ms = self._clock()
        self._index_retries = 0
        self.operation_id = command.get("_face_operation_id")
        self.cancel_key = self.operation_id or uuid.uuid4().hex
        return [self._session_event("started", name=name, target_samples=self.session.target_samples,
                                    track_id=self.session.track_id)]

    def _cancel(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        operation_id = command.get("_cancel_face_operation_id")
        if self.session is None:
            return [self._command_event(command, "completed" if operation_id else "ignored",
                                        cancelled=False, reason="no active registration")]
        if command.get("face_id") is not None and str(command["face_id"]) != str(self.session.face_id):
            return [self._command_event(command, "failed", error="registration_identity_mismatch")]
        if operation_id is not None and operation_id != (self.operation_id or self.cancel_key):
            return [self._command_event(command, "failed", error="registration_operation_changed")]
        name = self.session.name
        ended = self._finish("cancelled", cancelled_by=command.get("request_id"))
        failed = any(event["state"] == "failed" for event in ended)
        return ended + [self._command_event(command, "failed" if failed else "completed", name=name,
                                            cancelled=any(event["state"] == "cancelled" for event in ended),
                                            **({"error": "registration_cleanup_failed"} if failed else {}))]

    def _delete(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        name = str(command.get("name") or "").strip() or None
        result: dict[str, Any] = {}
        try:
            face_id = clean_face_id(command["face_id"]) if command.get("face_id") is not None else None
            if face_id:
                person = self.library.resolve_face_id(face_id, name_hint=name)
                if person is not None:
                    name = person["name"]
            if not face_id and not name:
                raise ValueError("face_id or name is required")
            if self.session is not None and ((face_id is not None and self.session.face_id == face_id)
                                             or (name is not None and self.session.name == name)):
                return [self._command_event(command, "failed", name=name, deleted=False,
                                            error="registration_in_progress")]
            events = [self._command_event(command, "started", name=name)]
            result = (self.library.delete_face_id(face_id, self.backend.embed_crop, name_hint=name)
                      if face_id else self.library.delete_person(name, self.backend.embed_crop))
            refresh = self.on_library_changed() if result.get("deleted") else None
            return events + [self._command_event(command, "completed" if result.get("deleted") else "not_found",
                                                 **result, refresh=refresh)]
        except Exception as exc:
            failure = {"name": name, **result, "error": str(exc)}
            if getattr(exc, "deleted", False):
                failure.update(deleted=True, cleanup_pending=True)
                self.on_library_changed()
            return [self._command_event(command, "failed", **failure)]

    # ---------------------------------------------------------- per frame
    def capture(self, frame_image: Any, face_tracks: list[Any], preferred_track_id: int | None) -> list[dict[str, Any]]:
        """Save one sample from the registering person's face when the session allows."""
        if self.session is None or self._worker is not None:
            return []
        live = [track for track in face_tracks if track.state == "tracked"]
        if self.session.track_id is not None:
            track = next((item for item in live if item.track_id == self.session.track_id), None)
        else:
            track = next((item for item in live if item.track_id == preferred_track_id), None)
            if track is not None:
                self.session.track_id = track.track_id
        if track is None:
            return []
        crop = self.backend.aligned_crop(frame_image, track.raw)
        saved, _reason = self.session.try_capture(crop, int(track.bbox[2] - track.bbox[0]),
                                                  variance_of_laplacian(crop), time.monotonic())
        events: list[dict[str, Any]] = []
        if saved:
            self.progress_at_ms = self._clock()
            events.append(self._session_event("progress", name=self.session.name, saved=self.session.saved,
                                              target_samples=self.session.target_samples,
                                              track_id=self.session.track_id))
        if self.session.complete:
            self._worker = BackgroundFaceIndex(self.library, self.index_backend_factory, self.session)
            events.append(self._session_event("progress", name=self.session.name, saved=self.session.saved,
                                              target_samples=self.session.target_samples, phase="indexing"))
        return events

    def poll(self) -> list[dict[str, Any]]:
        """Deadlines, cancellation and background index completion; runs even without frames."""
        session = self.session
        if session is not None:
            now = self._clock()
            if self.cancel_requested(session.face_id, self.operation_id or self.cancel_key):
                return self._finish("cancelled", reason="cancel_requested")
            if now - self.started_at_ms >= max(1000, self.config.timeout_ms):
                return self._finish("failed", error="registration_timeout")
            if self._worker is None and now - self.progress_at_ms >= max(1000, self.config.idle_timeout_ms):
                return self._finish("failed", error="registration_idle_timeout")
        worker = self._worker
        output = worker.poll() if worker is not None else None
        if output is None:
            return []
        self._worker = None
        if self.session is None:
            worker.cancel()
            return []
        try:
            result = worker.install(output)
            result["refresh"] = self.on_library_changed()
            event = self._session_event("completed", name=self.session.name, **result)
        except Exception as exc:
            if "face_library_changed" in str(exc) and self._index_retries < 2:
                self._index_retries += 1
                self._worker = BackgroundFaceIndex(self.library, self.index_backend_factory, self.session)
                return [self._session_event("progress", name=self.session.name, phase="indexing",
                                            retry=self._index_retries)]
            return self._finish("failed", error=str(exc), phase="indexing")
        self._remember("completed", self.session.name)
        self.session = None
        self.request_id = self.operation_id = None
        return [event]

    def _finish(self, state: str, **fields: Any) -> list[dict[str, Any]]:
        if self._worker is not None:
            self._worker.cancel()
            self._worker = None
        session = self.session
        if session is None:
            return []
        try:
            fields.update(session.cancel())
        except Exception as exc:
            fields.update(cleanup_pending=True, cleanup_error=str(exc))
            state = "failed"
        if fields.get("gallery_committed"):
            state = "completed"
            if "error" in fields:
                fields["cleanup_warning"] = fields.pop("error")
        event = self._session_event(state, name=session.name, **fields)
        self._remember(state, session.name, fields.get("error"))
        self.session = None
        self.request_id = self.operation_id = None
        return [event]

    def close(self) -> list[dict[str, Any]]:
        return self._finish("failed", error="runtime_stopped")

    def _remember(self, state: str, name: str, error: Any = None) -> None:
        self.last_result = {"name": name, "state": state, "error": error, "at_ms": self._clock()}

    def display(self) -> dict[str, Any] | None:
        """The active registration, else the last result for a few seconds (for the preview and /state)."""
        if self.session is not None:
            indexing = self._worker is not None
            return {"name": self.session.name, "state": "indexing" if indexing else "capturing",
                    "saved": self.session.saved, "target_samples": self.session.target_samples,
                    "indexing": indexing, "track_id": self.session.track_id}
        if self.last_result and self._clock() - self.last_result["at_ms"] < RESULT_DISPLAY_MS:
            return dict(self.last_result)
        return None
