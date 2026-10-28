"""Composition root and main loop.

``build`` wires real components from the two config files; ``VisionApp`` only
coordinates them, one frame per ``step``.  Tests construct ``VisionApp`` with
fakes.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from vision_service.config import Deployment, VisionConfig, project_path
from vision_service.description.service import DescriptionService
from vision_service.gallery.management import FaceManagementService
from vision_service.gallery.registration import RegistrationManager, ensure_index
from vision_service.gaze.controller import GazeController, GazeDecision
from vision_service.intent.protocol import InvalidIntent
from vision_service.ops.metrics import RollingMetrics
from vision_service.outputs.messages import legacy_face, legacy_gesture, people_message
from vision_service.types import PeopleFrame

logger = logging.getLogger(__name__)

MANAGEMENT_PER_STEP = 4
EXPRESSION_HOLD_MS = 1500  # the expression model runs at ~5 fps; keep its last answer between runs
FACE_EVENT_DETAILS = ("saved", "target_samples", "phase", "error", "reason", "deleted", "people", "samples")


@dataclass
class Components:
    source: Any
    pipeline: Any
    gaze: GazeController
    perception_out: Any
    description_out: Any
    description: DescriptionService
    management: FaceManagementService
    management_queue: queue.Queue
    registration: RegistrationManager
    library: Any
    expression: Any | None = None
    gesture: Any | None = None
    preview: Any | None = None
    api: Any | None = None
    intent: Any | None = None    # answers vision.intent from the brain (reb_main)
    main_out: Any | None = None  # the reb_main channel: reads requests, sends results


class VisionApp:
    def __init__(self, deployment: Deployment, config: VisionConfig, parts: Components) -> None:
        self.deployment = deployment
        self.config = config
        self.parts = parts
        self.camera_id = deployment.robot.camera_identity
        self.metrics = RollingMetrics()
        self._lock = threading.Lock()
        self._last_people: PeopleFrame | None = None
        self._last_decision: GazeDecision | None = None
        self._last_frame_ms: int | None = None
        self._loop_ms = int(time.time() * 1000)
        self._started_ms = self._loop_ms
        self._stream_lost_sent = True
        self._last_log = time.monotonic()
        self.processed = 0
        self.stop_requested = False
        self.last_error: str | None = None
        self._last_expression: dict[str, str] = {}  # gaze target -> expression, for the preview
        self._expression_memory: tuple[str, str, int] | None = None  # (subject_id, expression, frame ms)

    # ---------------------------------------------------------- main loop
    def step(self) -> bool:
        """Process at most one frame. Returns False when the loop should stop."""
        parts = self.parts
        self._loop_ms = int(time.time() * 1000)
        self._management()
        frame = parts.source.read(self.config.runtime.read_timeout_s)
        if frame is None:
            self._on_no_frame()
            if parts.preview is not None and not parts.preview.idle(self._waiting_lines()):
                self.stop_requested = True
            return not self.stop_requested
        try:
            people = parts.pipeline.process(frame)
        except Exception as exc:
            self.last_error = f"perception: {exc}"
            logger.exception("perception failed")
            return not self.stop_requested
        self.last_error = None
        if parts.intent is not None:
            parts.intent.offer(people)
        decision = parts.gaze.update(people)
        self._publish(people, decision)
        self._face_events(parts.registration.capture(
            frame.image, people.face_tracks,
            decision.person.face.track_id if decision.person and decision.person.face else None))
        parts.description.offer(people, looking_at=decision.subject_id, expressions=self._last_expression)
        parts.description.tick()
        with self._lock:
            self._last_people, self._last_decision = people, decision
            self._last_frame_ms = frame.timestamp_ms
        self._stream_lost_sent = False
        self.processed += 1
        if parts.preview is not None:
            started = time.perf_counter()
            if not parts.preview.show(people, decision, parts.registration.display(),
                                      parts.gesture.overlay() if parts.gesture is not None else None,
                                      parts.description.status(), self._last_expression):
                self.stop_requested = True
            people.timings_ms["preview"] = (time.perf_counter() - started) * 1000
        self.metrics.record(people.timings_ms)
        self._log_metrics()
        return not self.stop_requested

    def _management(self) -> None:
        parts = self.parts
        self._face_events(parts.registration.poll())
        for _ in range(MANAGEMENT_PER_STEP):
            try:
                command = parts.management_queue.get_nowait()
            except queue.Empty:
                break
            if (command.get("action") == "register_face" and command.get("_face_operation_id")
                    and parts.management.is_cancel_requested(command.get("face_id"), command["_face_operation_id"])):
                self._face_events([{**command, "state": "cancelled", "reason": "cancelled_before_start"}])
                continue
            try:
                events = parts.registration.apply(command)
            except Exception as exc:
                events = [{**command, "state": "failed", "error": str(exc)}]
            self._face_events(events)

    def _face_events(self, events: list[dict[str, Any]]) -> None:
        """Record face management events for the HTTP status API and print them to the console."""
        for event in events:
            details = {key: event[key] for key in FACE_EVENT_DETAILS if event.get(key) is not None}
            logger.info("face %s %s name=%s face_id=%s %s", event.get("action"), event.get("state"),
                        event.get("name"), event.get("face_id"), details or "")
        self.parts.management.record_events(events)

    def _publish(self, people: PeopleFrame, decision: GazeDecision) -> None:
        parts, frame = self.parts, people.frame
        ttl = self.config.output.people_ttl_ms
        expires = frame.timestamp_ms + ttl
        parts.perception_out.publish("people", people_message(people, decision, camera_id=self.camera_id, ttl_ms=ttl),
                                     expires_at_ms=expires)
        timings = people.timings_ms
        if self.config.output.legacy_face:
            started = time.perf_counter()
            expression = self._held_expression(decision.subject_id, self._expression(people, decision),
                                               frame.timestamp_ms)
            timings["expression"] = (time.perf_counter() - started) * 1000
            self._last_expression = {decision.subject_id: expression} if decision.subject_id and expression else {}
            face = legacy_face(decision.person, frame.width, frame.height, expression)
            parts.perception_out.publish("face", face, expires_at_ms=expires if face["tracks"] else None)
        if parts.gesture is not None and people.analysis_image is not None:
            started = time.perf_counter()
            message = parts.gesture.process(people.analysis_image)
            if message is not None:
                timings["gesture"] = (time.perf_counter() - started) * 1000
                parts.perception_out.publish("gesture", message)

    def _held_expression(self, subject_id: str | None, expression: str | None, now_ms: int) -> str | None:
        """The latest expression of the same gaze target, for frames between expression-model runs."""
        if subject_id and expression:
            self._expression_memory = (subject_id, expression, now_ms)
            return expression
        memory = self._expression_memory
        if subject_id and memory and memory[0] == subject_id and now_ms - memory[2] <= EXPRESSION_HOLD_MS:
            return memory[1]
        return None

    def _expression(self, people: PeopleFrame, decision: GazeDecision) -> str | None:
        expression = self.parts.expression
        person = decision.person
        if expression is None or person is None or person.face is None:
            return None
        enriched = expression.observe(
            frame=people.frame.image, raw_tracks=people.face_tracks,
            selected_track={"track_id": person.face.track_id, "fresh": True,
                            "detection_confidence": person.face.confidence},
            frame_id=people.frame.frame_id, captured_at_ms=people.frame.timestamp_ms,
            suspended=self.parts.registration.active)
        return (enriched or {}).get("expression")

    def _waiting_lines(self) -> list[str] | None:
        """Preview text while there is no video; None while the last frame is recent enough to keep showing."""
        now = int(time.time() * 1000)
        last = self._last_frame_ms
        if last is not None and now - last < self.config.output.stream_loss_grace_ms:
            return None
        source = self.parts.source.metrics()
        detail = source.get("detail") or ""
        if last is not None:
            return [f"画面中断：已 {(now - last) // 1000} 秒没有收到 {detail} 的画面", "画面恢复后自动继续"]
        waited = (now - self._started_ms) // 1000
        if source.get("kind") != "livekit":
            return [f"等待画面：{detail}（已等待 {waited} 秒）"]
        livekit = self.deployment.livekit
        if not source.get("connected"):
            return [f"正在连接 LiveKit {livekit.url}（已等待 {waited} 秒）", "请确认 LiveKit 服务已启动"]
        identity = detail.rsplit("/", 1)[-1]
        return [f"已连上 LiveKit {livekit.url}，房间 {livekit.room}",
                f"等待 {identity} 推流（已等待 {waited} 秒），画面到达后自动显示",
                f"推流：摄像头所在电脑运行 camera_sender --robot {self.deployment.robot_id}"]

    def _on_no_frame(self) -> None:
        """After the grace period without frames, revoke targets once."""
        last = self._last_frame_ms
        now = int(time.time() * 1000)
        if self._stream_lost_sent or (last is not None and now - last < self.config.output.stream_loss_grace_ms):
            return
        self._stream_lost_sent = True
        out = self.parts.perception_out
        out.publish("people", {"type": "vision.people", "version": 1, "camera_id": self.camera_id,
                               "frame_id": None, "timestamp_ms": now, "expires_at_ms": None, "frame_size": None,
                               "gaze": {"mode": "default", "state": "idle", "subject_id": None, "request_id": None},
                               "people": []})
        if self.config.output.legacy_face:
            out.publish("face", {"type": "vision.perception", "kind": "face", "tracks": []})
        if self.parts.gesture is not None:
            out.publish("gesture", legacy_gesture("stop", 0.0))
        logger.warning("no frames for %d ms; published empty state", self.config.output.stream_loss_grace_ms)

    def _log_metrics(self) -> None:
        if time.monotonic() - self._last_log < self.config.runtime.log_interval_s:
            return
        self._last_log = time.monotonic()
        snapshot = self.metrics.snapshot()
        source = self.parts.source.metrics()
        logger.info("perf loop_fps=%s source_fps=%s stages=%s people=%d description=%s",
                    snapshot["loop_fps"], source.get("source_fps"), snapshot["stages_ms"],
                    len(self._last_people.people) if self._last_people else 0,
                    self.parts.description.status().get("last_inference_ms"))
        self.metrics.reset()

    def run(self, max_frames: int = 0) -> None:
        while self.step():
            if max_frames and self.processed >= max_frames:
                break

    # ------------------------------------------------------- HTTP status
    def health(self) -> dict[str, Any]:
        now = int(time.time() * 1000)
        with self._lock:
            last_frame = self._last_frame_ms
        loop_age = now - self._loop_ms
        frame_age = None if last_frame is None else now - last_frame
        grace = self.config.output.stream_loss_grace_ms
        ready = loop_age <= 5000 and frame_age is not None and frame_age <= grace and self.last_error is None
        outputs = {"perception": self.parts.perception_out.snapshot(),
                   "description": self.parts.description_out.snapshot()}
        if self.parts.main_out is not None:
            outputs["main"] = self.parts.main_out.snapshot()
        return {"ok": ready, "ready": ready, "robot": self.deployment.robot_id, "loop_age_ms": loop_age,
                "frame_age_ms": frame_age, "error": self.last_error,
                "source": self.parts.source.metrics(), "outputs": outputs}

    def state(self) -> dict[str, Any]:
        from vision_service.outputs.messages import person_payload

        with self._lock:
            people = self._last_people
        frame = people.frame if people else None
        return {
            "robot": self.deployment.robot_id,
            "frame_id": frame.frame_id if frame else None,
            "timestamp_ms": frame.timestamp_ms if frame else None,
            "people": [person_payload(person, frame.width, frame.height) for person in people.people] if people else [],
            "gaze": self.parts.gaze.snapshot(),
            "description": self.parts.description.status(),
            "intent": self.parts.intent.status() if self.parts.intent is not None else {"enabled": False},
            "registration": self.parts.registration.display(),
            "metrics": self.metrics.snapshot(),
        }

    def outbox(self) -> dict[str, Any]:
        """Recently sent Room messages per channel, for the local viewer page."""
        channels = {}
        publishers = [("perception", self.parts.perception_out), ("description", self.parts.description_out)]
        if self.parts.main_out is not None:
            publishers.append(("main", self.parts.main_out))
        for channel, publisher in publishers:
            report = publisher.outbox() if callable(getattr(publisher, "outbox", None)) else {}
            channels[self.deployment.channels[channel]] = {"url": self.deployment.room_url(channel), **report}
        return {"robot": self.deployment.robot_id, "camera_id": self.camera_id,
                "now_ms": int(time.time() * 1000), "source": self.parts.source.metrics(), "channels": channels}

    def ask_intent(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """POST /api/vision/intent: a vision.intent from the local network, answered to the caller only."""
        intent = self.parts.intent
        if intent is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "intent_disabled"}
        done, answer = threading.Event(), {}

        def reply(message: dict[str, Any], _expires_at_ms: int | None) -> None:
            answer.update(message["data"])
            done.set()

        try:
            request = intent.submit(body, reply)
        except InvalidIntent as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_request", "detail": str(exc)}
        if not done.wait(request.deadline_ms / 1000 + 2):
            return HTTPStatus.GATEWAY_TIMEOUT, {"ok": False, "error": "no_result", "intent_id": request.intent_id}
        return HTTPStatus.OK, {"ok": answer.get("status") == "ok", **answer}

    def gallery_people(self) -> list[dict[str, Any]]:
        rows = []
        for person in self.parts.library.load_db().get("people", []):
            rows.append({"face_id": str(person.get("face_id") or person["id"]), "name": person.get("name"),
                         "samples": int(person.get("sample_count") or 0),
                         "registration_state": person.get("registration_state") or "completed"})
        return rows

    def close(self) -> None:
        parts = self.parts
        self._face_events(parts.registration.close())
        for item in (parts.api, parts.source, parts.description, parts.intent, parts.perception_out,
                     parts.description_out, parts.main_out, parts.gesture, parts.expression, parts.preview):
            closer = getattr(item, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:
                    logger.warning("close failed for %s: %s", type(item).__name__, exc)
        parts.management.close()


def build(deployment: Deployment, config: VisionConfig, *, source: str = "livekit", file: str | None = None,
          headless: bool = False, show_preview: bool = False) -> VisionApp:
    """Create real components. Model loading happens here, before any network output."""
    import cv2

    from vision_service.api.http_server import VisionApi
    from vision_service.description.cloud_client import CloudVLMClient
    from vision_service.description.vlm_client import LMStudioClient
    from vision_service.gallery.library import FaceLibrary
    from vision_service.io.frame_source import LiveKitFrameSource, OpenCVFrameSource
    from vision_service.intent.service import IntentService
    from vision_service.io.room_publisher import RoomPublisher
    from vision_service.perception.face_models import build_face_backend
    from vision_service.perception.face_stage import FaceStage
    from vision_service.perception.fusion import PersonFaceFusion
    from vision_service.perception.person_detector import PersonDetector
    from vision_service.perception.pipeline import PerceptionPipeline

    face_config = config.face
    backend = build_face_backend(face_config.backend, face_config.opencv_sface, face_config.insightface).load()
    library = FaceLibrary(project_path(config.gallery.root), embedding_model=backend.embedding_model)
    rebuilt = ensure_index(library, backend.embed_crop)
    if rebuilt:
        logger.info("rebuilt %s face index: people=%s samples=%s", backend.embedding_model,
                    rebuilt.get("people"), rebuilt.get("samples"))
    face_stage = FaceStage(face_config, backend, library)
    pipeline = PerceptionPipeline(config, PersonDetector(config.person_detector), face_stage,
                                  PersonFaceFusion(**vars(config.fusion)), cv2)

    expression = None
    if config.expression.get("enabled", False):
        from vision_service.perception.expression import FaceExpressionRuntime

        expression = FaceExpressionRuntime(config.expression, project_root=project_path("."))
        expression.start()
    gesture = None
    if config.gesture.enabled:
        from vision_service.perception.gesture import GestureStage

        gesture = GestureStage(config.gesture)

    state_dir = project_path(config.runtime.state_dir) / deployment.robot_id  # one instance per robot
    management_queue: queue.Queue = queue.Queue(maxsize=32)
    management = FaceManagementService(management_queue, default_samples=config.gallery.registration.samples,
                                       face_library=library, state_path=state_dir / "face_management.sqlite3")
    registration = RegistrationManager(
        library, backend, config.gallery.registration,
        index_backend_factory=lambda: build_face_backend(face_config.backend, face_config.opencv_sface,
                                                         face_config.insightface),
        on_library_changed=lambda: face_stage.refresh_library(force=True),
        cancel_requested=management.is_cancel_requested)

    perception_out = RoomPublisher(deployment.room_url("perception"), name="perception")
    description_out = RoomPublisher(deployment.room_url("description"), name="description")
    lm = deployment.lm_studio
    client = LMStudioClient(cv2, lm.url, lm.model, api_token=deployment.secret(lm.api_token_env),
                            timeout_s=config.description.request_timeout_s,
                            jpeg_quality=config.description.jpeg_quality) if config.description.enabled else None
    description = DescriptionService(config.description, client,
                                     lambda message: description_out.publish("visualllm", message),
                                     camera_id=deployment.robot.camera_identity)
    intent = main_out = None
    if config.intent.enabled:
        cloud_settings = deployment.cloud_vlm
        api_key = deployment.secret(cloud_settings.api_key_env)
        cloud = CloudVLMClient(cv2, cloud_settings.url, cloud_settings.model, api_key=api_key,
                               jpeg_quality=config.intent.cloud.jpeg_quality)
        local = client or LMStudioClient(cv2, lm.url, lm.model, api_token=deployment.secret(lm.api_token_env),
                                         timeout_s=config.description.request_timeout_s,
                                         jpeg_quality=config.description.jpeg_quality)
        intent = IntentService(config.intent, cloud=cloud, local=local, cv2_module=cv2,
                               publish=lambda message, expires: main_out.publish("vision.intent.result", message,
                                                                                 expires_at_ms=expires))
        main_out = RoomPublisher(deployment.room_url("main"), name="main", on_message=intent.receive)
        logger.info("vision.intent on %s: cloud model %s (%s %s), local model %s", deployment.channels["main"],
                    cloud_settings.model, cloud_settings.api_key_env,
                    "is set" if api_key else "is NOT set, cloud requests use the local model", lm.model)

    if source == "livekit":
        kit = deployment.livekit
        frames = LiveKitFrameSource(cv2, url=kit.url, room=kit.room, source_identity=deployment.robot.camera_identity,
                                    api_key=deployment.secret(kit.api_key_env, "devkey"),
                                    api_secret=deployment.secret(kit.api_secret_env, "secret"))
    elif source == "camera":
        camera = deployment.camera
        frames = OpenCVFrameSource(cv2, camera.device_index, width=camera.width, height=camera.height, fps=camera.fps)
    elif source == "file" and file:
        frames = OpenCVFrameSource(cv2, file)
    else:
        raise ValueError("source must be livekit, camera, or file with --file")

    preview = None
    if (config.preview.enabled or show_preview) and not headless:
        from vision_service.ops.preview import Preview

        preview = Preview(cv2, config.preview.max_width)

    gaze = GazeController(config.gaze.lost_timeout_ms)
    parts = Components(frames, pipeline, gaze, perception_out, description_out, description, management,
                       management_queue, registration, library, expression, gesture, preview,
                       intent=intent, main_out=main_out)
    app = VisionApp(deployment, config, parts)
    parts.api = VisionApi(gaze=gaze, management=management, known_names=library.person_names,
                          gallery_people=app.gallery_people, state=app.state, health=app.health,
                          outbox=app.outbox, intent=app.ask_intent)
    parts.api.start(deployment.http.host, deployment.robot.http_port)
    perception_out.start()
    description_out.start()
    if main_out is not None:
        main_out.start()
    return app
