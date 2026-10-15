"""Face inference engine without camera, window, room or gesture ownership."""

from __future__ import annotations

import time
import copy
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from common.frame_packet import FramePacket
from common.vision_protocol import TrackingPriorityGate, command_is_expired, make_perception_event
from face_runtime.face_library import FaceLibrary, RegistrationSession, clean_face_id
from face_runtime.main import (
    FaceTrack,
    FaceTrackManager,
    ModelUnavailable,
    bbox_iou,
    build_face_backend,
    choose_target,
    observation_from_face,
    published_track_payloads,
    resolve_current_face_reference,
    track_payload,
    update_identity,
    variance_of_laplacian,
)
from gesture_runtime.fusion import PointingConfirmation, clip_pointing_ray, ray_box_score, ray_target_intersection
from unified_runtime.gesture_pipeline import GestureFrame
from unified_runtime.face_index_worker import BackgroundFaceIndex


@dataclass(slots=True)
class FaceEngineResult:
    perception: dict[str, Any]
    tracks: list[dict[str, Any]]
    target: dict[str, Any] | None
    management: list[dict[str, Any]]
    raw_tracks: list[FaceTrack]


class FaceEngine:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        runtime_root: Path,
        avoidance_config: dict[str, Any],
        index_backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        builder = build_face_backend
        self._index_backend_factory = index_backend_factory or (lambda: builder(copy.deepcopy(config)))
        self.runtime_root = runtime_root
        self.backend = build_face_backend(config)
        library_root = Path(str(config.get("library", {}).get("root", "data/face_db")))
        if not library_root.is_absolute():
            library_root = runtime_root / library_root
        self.library = FaceLibrary(
            library_root,
            embedding_model=self.backend.embedding_model,
        )
        self.backend.load()
        self.library.recover_interrupted_registrations()
        audit = self.library.audit(repair_orphans=False)
        sample_count = sum(
            len(self.library.image_files(self.library.person_dir(item)))
            for item in self.library.load_db()["people"]
            if item.get("registration_state") != "registering"
        )
        if sample_count and (
            not self.library.index_path.exists()
            or not audit.get("index_valid")
            or not audit.get("model_labels_match")
        ):
            self.library.train(self.backend.embed_crop, repair_orphans=True)
        self.tracker = FaceTrackManager(dict(config.get("tracking", {})))
        self._library_revision = self.library.index_revision
        self.recognition = dict(config.get("recognition", {}))
        self.recognition.update(self.backend.recognition_overrides)
        self.recognition_interval = max(
            1, int(self.recognition.get("interval_frames", 3))
        )
        self.ttl_ms = max(100, int(config.get("output", {}).get("ttl_ms", 500)))
        self.avoidance_enabled = bool(avoidance_config.get("enabled", False))
        self.avoidance_threshold = max(
            0.0, min(1.0, float(avoidance_config.get("area_ratio_threshold", 0.45)))
        )
        pointing = dict(config.get("_shared_gesture_pointing", {}))
        self.pointing_confirmation = PointingConfirmation(
            int(pointing.get("confirm_frames", 3)),
            float(pointing.get("min_ray_score", 0.42)),
            float(pointing.get("min_score_margin", 0.08)),
        )
        self.gate = TrackingPriorityGate()
        self.target_mode = "idle"
        self.target_name: str | None = None
        self.target_track_id: int | None = None
        self.active_request_id: Any = None
        self.identification_requested = False
        self.identification_reference: str | None = None
        self.current_identification_reference = False
        self.speaker_identification_reference = False
        self.pointing_mode = False
        self.registration: RegistrationSession | None = None
        self.registration_request_id: Any = None
        self.registration_operation_id: str | None = None
        self.registration_config = dict(config.get("registration", {}))
        self.roi_config = dict(config.get("_unified_person_roi", {}))
        self._attention_track_id: int | None = None
        self._last_full_analysis_at_ms: int | None = None
        self._full_analysis_fallback_due = False
        self._index_worker: BackgroundFaceIndex | None = None

    def _cancel_index(self) -> None:
        worker = getattr(self, "_index_worker", None)
        if worker is not None:
            worker.cancel()
            self._index_worker = None

    def poll_background(self, *, at_ms: int | None = None) -> list[dict[str, Any]]:
        now = int(time.time() * 1000) if at_ms is None else int(at_ms)
        session = getattr(self, "registration", None)
        if session is not None:
            cancelled = getattr(self, "registration_cancel_requested", None)
            if callable(cancelled) and cancelled(session.face_id, self.registration_operation_id or getattr(self, "registration_cancel_key", None)):
                return self._finish_registration("cancelled", reason="cancel_requested")
            started = getattr(self, "registration_started_at_ms", None)
            progress = getattr(self, "registration_progress_at_ms", started)
            total_limit = max(1000, int(self.registration_config.get("timeout_ms", 120000)))
            idle_limit = max(1000, int(self.registration_config.get("idle_timeout_ms", 30000)))
            if started is not None and now - started >= total_limit:
                return self.fail_registration("registration_timeout")
            if (getattr(self, "_index_worker", None) is None and progress is not None
                    and now - progress >= idle_limit):
                return self.fail_registration("registration_idle_timeout")
        worker = getattr(self, "_index_worker", None)
        if worker is None:
            return []
        output = worker.poll()
        if output is None:
            return []
        self._index_worker = None
        if self.registration is None:
            worker.cancel()
            return []
        try:
            result = worker.install(output)
            result["refresh"] = self._refresh_library(force=True)
            event = self._registration_management("completed", name=self.registration.name, **result)
        except Exception as exc:
            if "face_library_changed" in str(exc) and getattr(self, "_index_retries", 0) < 2:
                self._index_retries = getattr(self, "_index_retries", 0) + 1
                self._index_worker = BackgroundFaceIndex(self.library, self._index_backend_factory, self.registration)
                return [self._registration_management("progress", name=self.registration.name,
                                                     phase="indexing", retry=self._index_retries)]
            return self._finish_registration("failed", error=str(exc), phase="indexing")
        self.registration = None
        self.registration_request_id = None
        self.registration_operation_id = None
        return [event]

    def close(self) -> list[dict[str, Any]]:
        return self.fail_registration("runtime_stopped")

    def _finish_registration(self, state: str, **fields: Any) -> list[dict[str, Any]]:
        self._cancel_index()
        session = getattr(self, "registration", None)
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
        event = self._registration_management(state, name=session.name, **fields)
        self.registration = None
        self.registration_request_id = None
        self.registration_operation_id = None
        return [event]

    def fail_registration(self, error: str) -> list[dict[str, Any]]:
        return self._finish_registration("failed", error=error)

    def set_attention_target(self, track_id: Any) -> None:
        """Remember the social target so a partially successful ROI cannot hide it."""
        self._attention_track_id = int(track_id) if track_id is not None else None

    @property
    def pointing_required(self) -> bool:
        return bool(self.pointing_mode or self.current_identification_reference)

    def _reset_track_identities(self) -> int:
        reset = 0
        for track in self.tracker.tracks.values():
            track.identity_name = None
            track.identity_candidate = None
            track.identity_score = None
            track.identity_margin = None
            track.identity_votes = 0
            track.identity_history.clear()
            track.last_recognition_frame = -1
            reset += 1
        return reset

    def _refresh_library(self, *, force: bool = False) -> dict[str, Any]:
        report = self.library.refresh_index(force=force)
        changed = self.library.index_revision != self._library_revision
        reset_tracks = self._reset_track_identities() if changed or force else 0
        self._library_revision = self.library.index_revision
        report["identity_tracks_reset"] = reset_tracks
        return report

    def _management(self, action: str, state: str, request_id: Any, **fields: Any) -> dict[str, Any]:
        return {
            "action": action,
            "state": state,
            "request_id": request_id,
            **fields,
        }

    def _command_management(self, command: dict[str, Any], state: str, **fields: Any) -> dict[str, Any]:
        metadata = {"face_id": command.get("face_id"), "_face_operation_id": command.get("_face_operation_id")}
        return self._management(str(command.get("action")), state,
                                command.get("request_id") or command.get("command_id"), **{**metadata, **fields})

    def _registration_management(self, state: str, **fields: Any) -> dict[str, Any]:
        metadata = {
            "face_id": getattr(self.registration, "face_id", None) or self.registration_request_id,
            "_face_operation_id": getattr(self, "registration_operation_id", None),
            "_registration_cancel_key": getattr(self, "registration_cancel_key", None),
        }
        return self._management("register_face", state, self.registration_request_id, **{**metadata, **fields})

    def apply_command(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        action = str(command.get("action") or "").strip().lower()
        request_id = command.get("request_id") or command.get("command_id")
        # Validate at the state owner as well as at transport ingress: a command
        # may have expired while queued. Legacy commands without a clock remain
        # accepted by command_is_expired.
        if action in {
            "clear_tracking", "track_face", "track_object", "track_gesture", "track_visual",
            "register_face", "cancel_register_face", "delete_face", "train_face",
            "reload_face", "refresh_face",
        } and command_is_expired(command):
            return [self._command_management(command, "failed", error="command_expired", reason="command_expired")]
        if action == "clear_tracking":
            self.target_mode, self.target_name, self.target_track_id = "idle", None, None
            self._attention_track_id = None
            self.active_request_id = request_id
            self.identification_requested = False
            self.identification_reference = None
            self.current_identification_reference = False
            self.speaker_identification_reference = False
            self.pointing_mode = False
            self.pointing_confirmation.reset()
            self.gate.clear(command)
            events.append(self._management(action, "completed", request_id, mode="idle"))
            return events

        if action in {"track_face", "track_object", "track_gesture", "track_visual"}:
            # Acquire only after this engine can accept the request. A failed
            # high-priority name/ID must not reserve attention indefinitely.
            name = None
            track_id = None
            if action in {"track_face", "track_visual"}:
                name = str(command.get("name") or command.get("target_name") or command.get("query") or "").strip() or None
                names = set(self.library.person_names())
                if action == "track_visual" and (not name or name not in names):
                    return [self._management(action, "ignored", request_id, name=name, reason="not a registered face")]
                if action == "track_face" and name and name not in names:
                    return [self._management(action, "failed", request_id, name=name, reason="unknown person")]
                try:
                    track_id = int(command["track_id"]) if command.get("track_id") is not None else None
                except (TypeError, ValueError, OverflowError):
                    return [self._management(action, "failed", request_id, reason="invalid track_id")]
            acquired, fields = self.gate.try_acquire(command)
            if not acquired:
                events.append(self._management(action, "rejected", request_id, **fields))
                return events
            if action not in {"track_face", "track_visual"}:
                self.target_mode, self.target_name, self.target_track_id = "idle", None, None
                self.active_request_id = request_id
                self.identification_requested = False
                self.identification_reference = None
                self.current_identification_reference = False
                self.speaker_identification_reference = False
                self.pointing_mode = False
                self.pointing_confirmation.reset()
                events.append(self._management(action, "completed", request_id, mode="standby", **fields))
                return events
            intent = str(command.get("intent") or "").strip().lower()
            reference = str(command.get("reference") or "scene").strip().lower()
            self.target_name = name
            self.target_track_id = track_id
            self.target_mode = "named" if name else "auto"
            self.active_request_id = request_id
            self.identification_requested = intent == "identify_face"
            self.identification_reference = reference if self.identification_requested else None
            self.current_identification_reference = bool(
                self.identification_requested and reference == "current" and track_id is None
            )
            self.speaker_identification_reference = bool(
                self.identification_requested and reference == "speaker"
            )
            self.pointing_mode = bool(
                command.get("gesture_required")
                or intent == "point_to_face"
                or (self.identification_requested and reference == "pointing")
            )
            self.pointing_confirmation.reset()
            events.append(self._management(action, "completed", request_id, mode=self.target_mode, target_name=name, track_id=track_id, **fields))
            return events

        if action == "register_face":
            name = str(command.get("name") or "").strip()
            if not name:
                return [self._command_management(command, "failed", error="name is required")]
            if command.get("_face_operation_id") and command_is_expired(command):
                return [self._command_management(command, "failed", name=name, error="command_expired")]
            if self.registration is not None and command.get("source") == "http":
                return [self._command_management(command, "failed", name=name, error="registration_in_progress")]
            if self.registration is not None:
                self._cancel_index()
                events.append(self._registration_management("cancelled", name=self.registration.name, **self.registration.cancel()))
                self.registration = None
            try:
                self.library.recover_interrupted_registrations()
                face_id = clean_face_id(command["face_id"]) if command.get("face_id") is not None else None
                if face_id is not None:
                    existing = self.library.resolve_face_id(face_id, name_hint=name)
                    if existing is not None:
                        samples = self.library.image_files(self.library.person_dir(existing))
                        ready = existing.get("registration_state") == "completed" or (
                            existing.get("registration_state") is None
                            and str(existing["id"]) in self.library._read_labels()
                        )
                        if samples and ready:
                            self.library.ensure_person(name, face_id=face_id)
                            return events + [self._command_management(command, "completed", name=name,
                                face_id=face_id, saved=len(samples), target_samples=len(samples), already_registered=True)]
                self.registration = RegistrationSession(
                    self.library, name,
                    int(command.get("samples") or self.registration_config.get("samples", 18)),
                    float(self.registration_config.get("sample_gap_s", 0.35)),
                    int(self.registration_config.get("min_face_width", 90)),
                    float(self.registration_config.get("min_blur", 45.0)),
                    command.get("track_id"), face_id=face_id,
                )
            except Exception as exc:
                events.append(self._command_management(command, "failed", name=name, error=str(exc)))
                return events
            self.registration_request_id = request_id
            self.registration_started_at_ms = int(time.time() * 1000)
            self.registration_progress_at_ms = self.registration_started_at_ms
            self._index_retries = 0
            self.registration_operation_id = command.get("_face_operation_id")
            self.registration_cancel_key = self.registration_operation_id or uuid.uuid4().hex
            events.append(self._registration_management("started", name=name, target_samples=self.registration.target_samples, track_id=self.registration.track_id))
        elif action == "cancel_register_face":
            target_id = command.get("face_id")
            operation_id = command.get("_cancel_face_operation_id")
            if self.registration is None:
                state = "completed" if operation_id else "ignored"
                events.append(self._command_management(command, state, cancelled=False, reason="no active registration"))
            elif target_id is not None and str(target_id) != str(getattr(self.registration, "face_id", "")):
                events.append(self._command_management(command, "failed", error="registration_identity_mismatch"))
            elif operation_id is not None and operation_id != (self.registration_operation_id or getattr(self, "registration_cancel_key", None)):
                events.append(self._command_management(command, "failed", error="registration_operation_changed"))
            else:
                name = self.registration.name
                ended = self._finish_registration("cancelled", cancelled_by=request_id)
                events.extend(ended)
                failed = any(event["state"] == "failed" for event in ended)
                events.append(self._command_management(command, "failed" if failed else "completed", name=name,
                                                       cancelled=any(event["state"] == "cancelled" for event in ended),
                                                       **({"error": "registration_cleanup_failed"} if failed else {})))
        elif action == "delete_face":
            name = str(command.get("name") or "").strip() or None
            if command_is_expired(command):
                return [self._command_management(command, "failed", name=name, deleted=False, error="command_expired")]
            result: dict[str, Any] = {}
            try:
                face_id = clean_face_id(command["face_id"]) if command.get("face_id") is not None else None
                if face_id:
                    person = self.library.resolve_face_id(face_id, name_hint=name)
                    if person is not None:
                        name = person["name"]
                if not face_id and not name:
                    raise ValueError("face_id or name is required")
                same_registration = self.registration is not None and (
                    (face_id is not None and getattr(self.registration, "face_id", None) == face_id)
                    or (name is not None and self.registration.name == name)
                )
                if same_registration:
                    return [self._command_management(command, "failed", name=name, deleted=False,
                                                     error="registration_in_progress")]
                result = (self.library.delete_face_id(face_id, self.backend.embed_crop, name_hint=name)
                          if face_id else self.library.delete_person(name, self.backend.embed_crop))
                refresh = self._refresh_library(force=True) if result.get("deleted") else None
                events.append(self._command_management(command, "completed" if result.get("deleted") else "not_found",
                                                       **result, refresh=refresh))
            except Exception as exc:
                failure = {"name": name, **result, "error": str(exc)}
                if getattr(exc, "deleted", False):
                    failure.update(deleted=True, cleanup_pending=True)
                    self._refresh_library(force=True)
                events.append(self._command_management(command, "failed", **failure))
        elif action == "train_face":
            result = self.library.train(self.backend.embed_crop, repair_orphans=True)
            events.append(self._management(action, "completed", request_id, **result, refresh=self._refresh_library(force=True)))
        elif action in {"reload_face", "refresh_face"}:
            refresh = self._refresh_library(force=True)
            state = "completed" if refresh.get("available") else "failed"
            events.append(self._management(action, state, request_id, **refresh))
        elif action == "audit_face":
            events.append(self._management(action, "completed", request_id, audit=self.library.audit(False)))
        return events

    @staticmethod
    def _normalised_box(value: Any) -> tuple[float, float, float, float] | None:
        if not isinstance(value, (list, tuple)) or len(value) < 4:
            return None
        try:
            values = [max(0.0, min(1.0, float(item))) for item in value[:4]]
        except (TypeError, ValueError):
            return None
        x1, y1, x2, y2 = values
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    @staticmethod
    def _translate_detection(
        face: Any,
        *,
        scale_x: float,
        scale_y: float,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ) -> Any:
        bbox = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(-1)[:4]
        translated_bbox = np.asarray(
            [
                bbox[0] * scale_x + offset_x,
                bbox[1] * scale_y + offset_y,
                bbox[2] * scale_x + offset_x,
                bbox[3] * scale_y + offset_y,
            ],
            dtype=np.float32,
        )
        kps = getattr(face, "kps", None)
        translated_kps = None
        if kps is not None:
            translated_kps = np.asarray(kps, dtype=np.float32).reshape(-1, 2).copy()
            translated_kps[:, 0] = translated_kps[:, 0] * scale_x + offset_x
            translated_kps[:, 1] = translated_kps[:, 1] * scale_y + offset_y
        return SimpleNamespace(
            bbox=translated_bbox,
            kps=translated_kps,
            det_score=float(getattr(face, "det_score", 0.0)),
            normed_embedding=getattr(face, "normed_embedding", None),
            raw=face,
        )

    def _detect_observations(
        self,
        source_packet: FramePacket,
        person_tracks: list[dict[str, Any]] | None,
        analysis_packet: FramePacket | None,
    ) -> tuple[list[Any], str]:
        detections: list[Any] = []
        roi_enabled = bool(self.roi_config.get("enabled", True))
        people = [
            item
            for item in (person_tracks or [])
            if str(item.get("label") or item.get("class") or "").lower() == "person"
            and item.get("fresh", True) is not False
            and self._normalised_box(item.get("bbox_norm")) is not None
        ]
        people.sort(
            key=lambda item: float(item.get("area_ratio") or 0.0),
            reverse=True,
        )
        defer_fallback = bool(
            self.roi_config.get("defer_full_analysis_fallback", False)
        )
        fallback_due = bool(
            getattr(self, "_full_analysis_fallback_due", False)
        )
        run_deferred_fallback = bool(
            roi_enabled and people and defer_fallback and fallback_due
        )
        if roi_enabled and people and not run_deferred_fallback:
            upper_ratio = max(0.25, min(0.75, float(self.roi_config.get("upper_body_ratio", 0.52))))
            expand_x = max(0.0, min(0.3, float(self.roi_config.get("expand_x_ratio", 0.10))))
            expand_top = max(0.0, min(0.2, float(self.roi_config.get("expand_top_ratio", 0.06))))
            for person in people[: max(1, int(self.roi_config.get("max_people", 8)))]:
                box = self._normalised_box(person.get("bbox_norm"))
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                person_width, person_height = x2 - x1, y2 - y1
                rx1 = max(0.0, x1 - person_width * expand_x)
                rx2 = min(1.0, x2 + person_width * expand_x)
                ry1 = max(0.0, y1 - person_height * expand_top)
                ry2 = min(1.0, y1 + person_height * upper_ratio)
                px1 = max(0, min(source_packet.width - 1, int(rx1 * source_packet.width)))
                py1 = max(0, min(source_packet.height - 1, int(ry1 * source_packet.height)))
                px2 = max(px1 + 1, min(source_packet.width, int(np.ceil(rx2 * source_packet.width))))
                py2 = max(py1 + 1, min(source_packet.height, int(np.ceil(ry2 * source_packet.height))))
                crop = source_packet.frame[py1:py2, px1:px2]
                if crop.size == 0 or min(crop.shape[:2]) < 32:
                    continue
                for face in self.backend.detect(crop):
                    detections.append(
                        self._translate_detection(
                            face,
                            scale_x=1.0,
                            scale_y=1.0,
                            offset_x=float(px1),
                            offset_y=float(py1),
                        )
                    )
        fallback_enabled = bool(
            self.roi_config.get("fallback_full_analysis", True)
        )
        source = "person_roi_source" if detections else "analysis_fallback"
        if (
            not detections
            and fallback_enabled
            and roi_enabled
            and people
            and defer_fallback
            and not run_deferred_fallback
        ):
            self._full_analysis_fallback_due = True
            source = "person_roi_miss"
        elif not detections and fallback_enabled:
            self._full_analysis_fallback_due = False
            fallback = analysis_packet or source_packet
            scale_x = source_packet.width / max(1, fallback.width)
            scale_y = source_packet.height / max(1, fallback.height)
            detections = [
                self._translate_detection(face, scale_x=scale_x, scale_y=scale_y)
                for face in self.backend.detect(fallback.frame)
            ]
            source = (
                "deferred_analysis_fallback"
                if run_deferred_fallback
                else "analysis_fallback"
            )
        else:
            self._full_analysis_fallback_due = False
        observations = [
            item
            for item in (observation_from_face(face) for face in detections)
            if item is not None
        ]
        # Overlapping person ROIs can detect the same face twice.
        deduplicated: list[Any] = []
        for observation in sorted(
            observations,
            key=lambda item: item.detection_confidence,
            reverse=True,
        ):
            if any(bbox_iou(observation.bbox, kept.bbox) >= 0.55 for kept in deduplicated):
                continue
            deduplicated.append(observation)
        return deduplicated, source

    def process(
        self,
        packet: FramePacket,
        gesture: GestureFrame,
        *,
        person_tracks: list[dict[str, Any]] | None = None,
        analysis_packet: FramePacket | None = None,
    ) -> FaceEngineResult:
        now = time.monotonic()
        management: list[dict[str, Any]] = []
        # register.bat runs a separate Face process that atomically replaces
        # the shared model-specific index.  Detect that replacement before
        # recognition so Unified adopts it without a process restart.
        self._refresh_library()
        try:
            observations, inference_source = self._detect_observations(
                packet,
                person_tracks,
                analysis_packet,
            )
        except Exception as exc:
            if self.backend.fallback_to_cpu(exc):
                observations, inference_source = self._detect_observations(
                    packet,
                    person_tracks,
                    analysis_packet,
                )
            else:
                print(f"[UNIFIED_FACE] inference_error={exc}", flush=True)
                observations = []
                inference_source = "error"
        tracks = self.tracker.update(
            observations,
            packet.frame_id,
            now,
            packet.width,
            packet.height,
        )
        for track in tracks:
            if track.state != "tracked" or track.embedding is None:
                continue
            if track.last_recognition_frame >= 0 and packet.frame_id - track.last_recognition_frame < self.recognition_interval:
                continue
            track.last_recognition_frame = packet.frame_id
            support_threshold = self.recognition.get("support_threshold")
            update_identity(
                track,
                self.library.match(
                    track.embedding,
                    threshold=float(self.recognition.get("similarity_threshold", 0.42)),
                    margin=float(self.recognition.get("min_margin", 0.04)),
                    support_threshold=float(support_threshold) if support_threshold is not None else None,
                    min_support=int(self.recognition.get("min_support", 1)),
                    top_samples=int(self.recognition.get("top_samples", 3)),
                ),
                self.recognition,
            )

        selected = choose_target(tracks, self.target_mode, self.target_name, self.target_track_id)
        pointing_hands = [
            (hand.hand_track_id, hand.pointing_ray)
            for hand in gesture.hands
            if hand.pointing_pose_valid and hand.pointing_ray is not None and hand.is_fresh(packet.captured_at_ms)
        ]
        if not pointing_hands and gesture.pointing_pose_valid and gesture.pointing_ray is not None and gesture.is_fresh(packet.captured_at_ms):
            pointing_hands = [("primary", gesture.pointing_ray)]
        evidence_by_hand = {
            hand.hand_track_id: hand.evidence_token or (hand.hand_track_id, packet.frame_id, packet.captured_at_ms)
            for hand in gesture.hands if hand.is_fresh(packet.captured_at_ms)
        }
        evidence_by_hand["primary"] = gesture.evidence_token or ("primary", packet.frame_id, packet.captured_at_ms)
        pointing_evidence = tuple(evidence_by_hand[key] for key, _ in pointing_hands)
        implicit_pointing = bool(
            self.current_identification_reference and pointing_hands
        )
        effective_pointing = bool(self.pointing_mode or implicit_pointing)
        pointing_candidate: FaceTrack | None = None
        pointing_hand_track_id: Any = None
        selected_pointing_ray: dict[str, Any] | None = None
        ranked: list[tuple[int, float]] = []
        ranked_details: list[dict[str, Any]] = []
        if effective_pointing:
            if pointing_hands:
                best_by_target: dict[int, tuple[float, Any, dict[str, Any]]] = {}
                for hand_track_id, hand_ray in pointing_hands:
                    for track in tracks:
                        if track.state != "tracked":
                            continue
                        if ray_target_intersection(
                            hand_ray,
                            {"bbox": track.bbox, "track_id": track.track_id},
                            (packet.width, packet.height),
                        ) is None:
                            continue
                        score = ray_box_score(
                            hand_ray,
                            track.bbox,
                            (packet.width, packet.height),
                        )
                        previous = best_by_target.get(track.track_id)
                        if previous is None or score > previous[0]:
                            best_by_target[track.track_id] = (
                                score,
                                hand_track_id,
                                hand_ray,
                            )
                ranked_details = [
                    {
                        "track_id": track_id,
                        "hand_track_id": detail[1],
                        "ray_score": detail[0],
                        "ray": detail[2],
                    }
                    for track_id, detail in best_by_target.items()
                ]
                ranked_details.sort(
                    key=lambda item: float(item["ray_score"]), reverse=True
                )
                ranked = [
                    (int(item["track_id"]), float(item["ray_score"]))
                    for item in ranked_details
                ]
                ranked.sort(key=lambda item: item[1], reverse=True)
                winner = max(ranked_details, key=lambda item: item["ray_score"], default=None)
                evidence = evidence_by_hand.get(winner["hand_track_id"]) if winner else pointing_evidence
                if self.pointing_confirmation.update_ranked(ranked, evidence_token=evidence):
                    pointing_candidate = next((track for track in tracks if track.track_id == self.pointing_confirmation.candidate_id), None)
                    selected_detail = next(
                        (
                            item
                            for item in ranked_details
                            if item["track_id"]
                            == self.pointing_confirmation.candidate_id
                        ),
                        None,
                    )
                    if selected_detail is not None:
                        pointing_hand_track_id = selected_detail["hand_track_id"]
                        selected_pointing_ray = selected_detail["ray"]
            else:
                self.pointing_confirmation.reset("waiting_for_point")
            selected = pointing_candidate
        else:
            self.pointing_confirmation.reset()

        if self.current_identification_reference:
            selected, identification_state, identification_reason, reference_confirmed = resolve_current_face_reference(
                tracks,
                selected,
                pointing_candidate=pointing_candidate,
                implicit_pointing=implicit_pointing,
                pointing_status=self.pointing_confirmation.status,
            )
        elif self.identification_requested and self.identification_reference == "current":
            reference_confirmed = selected is not None
            identification_state = (
                "identified"
                if selected is not None and selected.identity_name
                else ("unknown" if selected is not None else "ambiguous")
            )
            identification_reason = (
                "current_attention_reference"
                if selected is not None
                else "current_face_not_resolved"
            )
        elif self.speaker_identification_reference:
            live = [track for track in tracks if track.state == "tracked"]
            if self.target_track_id is not None:
                selected = next((track for track in live if track.track_id == self.target_track_id), None)
            else:
                selected = live[0] if len(live) == 1 else None
            if selected is not None:
                reference_confirmed = True
                identification_state = (
                    "identified" if selected.identity_name else "unknown"
                )
                identification_reason = (
                    "speaker_reference_current_attention"
                    if self.target_track_id is not None
                    else "speaker_reference_single_face"
                )
            else:
                reference_confirmed = False
                identification_state = "unknown" if not live else "ambiguous"
                identification_reason = (
                    "face_not_found" if not live else "speaker_face_not_resolved"
                )
        elif self.identification_requested and self.identification_reference == "pointing":
            selected = pointing_candidate
            reference_confirmed = bool(selected and selected.identity_name)
            identification_state = "identified" if reference_confirmed else ("unknown" if selected else "ambiguous")
            identification_reason = "pointing_reference_confirmed" if reference_confirmed else ("identity_unconfirmed" if selected else "pointing_target_not_confirmed")
        else:
            identification_state, identification_reason, reference_confirmed = "not_requested", None, False

        if selected is not None and self.target_track_id is None and self.target_mode == "named":
            self.target_track_id = selected.track_id
        tracks_payload = published_track_payloads(tracks, packet.width, packet.height, self.ttl_ms)
        selected_payload = track_payload(selected, packet.width, packet.height, self.ttl_ms) if selected else None
        if selected_payload is not None:
            selected_payload.update(
                {
                    "mode": self.target_mode,
                    "target_name": self.target_name,
                    "request_id": self.active_request_id,
                    "pointing_confirmed": bool(effective_pointing and pointing_candidate is selected),
                    "pointing_hand_track_id": pointing_hand_track_id,
                    "identification_reference_confirmed": reference_confirmed,
                }
            )
        pointing_ray = clip_pointing_ray(
            selected_pointing_ray,
            {"bbox": pointing_candidate.bbox, "track_id": pointing_candidate.track_id},
            (packet.width, packet.height),
        ) if pointing_candidate is not None else (
            pointing_hands[0][1] if len(pointing_hands) == 1 else None
        )
        pointing = {
            "requested": self.pointing_mode,
            "implicit_reference": implicit_pointing,
            "active": effective_pointing,
            "state": self.pointing_confirmation.status,
            "confirmed": pointing_candidate is not None,
            "track_id": pointing_candidate.track_id if pointing_candidate else None,
            "hand_track_id": pointing_hand_track_id,
            "ray": pointing_ray,
            "rays": [
                {"hand_track_id": hand_track_id, "ray": hand_ray}
                for hand_track_id, hand_ray in pointing_hands
            ],
            "candidates": [
                {
                    "track_id": item["track_id"],
                    "hand_track_id": item["hand_track_id"],
                    "ray_score": round(float(item["ray_score"]), 4),
                }
                for item in ranked_details[:5]
            ],
        }
        state = "tracking" if selected else (
            identification_state if self.identification_requested else (
                "ambiguous" if effective_pointing and self.pointing_confirmation.status == "ambiguous" else (
                    "waiting_for_point" if effective_pointing else ("searching" if self.target_mode == "named" else "idle")
                )
            )
        )
        largest = max(tracks_payload, key=lambda item: float(item.get("area_ratio") or 0.0), default=None)
        area_ratio = float((largest or {}).get("area_ratio") or 0.0)
        perception = make_perception_event(
            "face",
            camera_id=packet.camera_id,
            frame_id=packet.frame_id,
            tracks=tracks_payload,
            target=selected_payload,
            state=state,
            source="face",
            captured_at_ms=packet.captured_at_ms,
            ttl_ms=self.ttl_ms,
            expires_at_ms=packet.captured_at_ms + self.ttl_ms,
            detected=bool(tracks_payload),
            gesture=gesture.event,
            pointing=pointing,
            avoidance={
                "detected": bool(self.avoidance_enabled and area_ratio >= self.avoidance_threshold),
                "source": "face",
                "current_area_ratio": area_ratio,
                "threshold": self.avoidance_threshold,
                "bbox": (largest or {}).get("bbox") if self.avoidance_enabled and area_ratio >= self.avoidance_threshold else None,
            },
            inference_source=inference_source,
            source_frame_size=[packet.width, packet.height],
            analysis_frame_size=(
                [analysis_packet.width, analysis_packet.height]
                if analysis_packet is not None
                else [packet.width, packet.height]
            ),
        )
        if self.identification_requested:
            perception["identification"] = {
                "state": identification_state,
                "reason": identification_reason,
                "reference": (
                    "pointing"
                    if implicit_pointing or self.identification_reference == "pointing"
                    else (
                        "speaker"
                        if self.identification_reference == "speaker"
                        else "current"
                    )
                ),
                "track_id": selected.track_id if selected else None,
                "name": selected.identity_name if selected else None,
                "request_id": self.active_request_id,
            }

        if self.registration is not None and getattr(self, "_index_worker", None) is None:
            registration_track = next((item for item in tracks if item.state == "tracked" and self.registration.track_id is not None and item.track_id == self.registration.track_id), None)
            if self.registration.track_id is None:
                registration_track = selected or choose_target(tracks, "auto", None, None)
            if registration_track is not None:
                if self.registration.track_id is None:
                    self.registration.track_id = registration_track.track_id
                crop = self.backend.aligned_crop(packet.frame, registration_track.raw)
                saved, _reason = self.registration.try_capture(
                    crop,
                    int(registration_track.bbox[2] - registration_track.bbox[0]),
                    variance_of_laplacian(crop),
                    now,
                )
                if saved:
                    self.registration_progress_at_ms = int(time.time() * 1000)
                    management.append(self._registration_management("progress", name=self.registration.name, saved=self.registration.saved, target_samples=self.registration.target_samples, track_id=self.registration.track_id))
                if self.registration.complete:
                    self._index_worker = BackgroundFaceIndex(
                        self.library, self._index_backend_factory, self.registration,
                    )
                    management.append(self._registration_management(
                        "progress", name=self.registration.name, saved=self.registration.saved,
                        target_samples=self.registration.target_samples, phase="indexing",
                    ))
        return FaceEngineResult(perception, tracks_payload, selected_payload, management, tracks)
