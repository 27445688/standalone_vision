"""Single-stream unified Face/Object/Gesture runtime."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import replace
from contextlib import ExitStack
from types import SimpleNamespace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from common.frame_packet import FramePacket, SharedFrameCache
from common.livekit_video_source import LiveKitVideoSource
from common.preview_window import StreamPreview
from common.room_command_subscriber import RoomCommandSubscriber
from common.room_event_publisher import RoomEventPublisher
from common.shared_config import load_shared_config
from unified_runtime.face_engine import FaceEngine
from unified_runtime.face_attention import FaceAttentionSelector
from unified_runtime.face_expression import FaceExpressionRuntime
from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from unified_runtime.gesture_pipeline import (
    GestureFrame,
    GestureHandFrame,
    SharedGesturePipeline,
)
from unified_runtime.object_engine import ObjectEngine
from unified_runtime.object_attention import ObjectAttentionSelector
from unified_runtime.output_projection import compact_face, compact_gesture, compact_object
from unified_runtime.person_face_fusion import PersonFaceFusion
from unified_runtime.renderer import UnifiedRenderer
from unified_runtime.scheduler import (
    AdaptiveRateGate,
    GlobalInferenceScheduler,
    GpuMetrics,
    RuntimeMetrics,
)
from unified_runtime.runtime_health import RuntimeHealth
from unified_runtime.interaction_context import InteractionContext, OBJECT_CLEAR_ACTIONS, command_kind
from unified_runtime.command_router import route_command, finish_timed_task, bind_task_owner
from unified_runtime.runtime_status import RuntimeStatus
from unified_runtime.output_projection import with_perception_metadata


def _drain_commands(control_queue, management_queue):
    for pending, limit in ((control_queue, 32), (management_queue, 4)):
        for _ in range(limit):
            try:
                yield pending.get_nowait()
            except queue.Empty:
                break


def _publish_coordinate(
    publisher: Any,
    payload: dict[str, Any],
    *,
    expires_at_ms: int | None,
    latency_started_monotonic: float,
) -> None:
    """Publish a coordinate update while keeping older test/double signatures usable."""

    method = publisher.publish_coordinates
    try:
        supports_latency = "latency_started_monotonic" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        supports_latency = True
    kwargs = {"expires_at_ms": expires_at_ms}
    if supports_latency and payload.get("tracks"):
        kwargs["latency_started_monotonic"] = latency_started_monotonic
    method(payload, **kwargs)


def _load(path: Path) -> dict[str, Any]:
    value = load_shared_config(path)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a JSON object: {path}")
    return value


def _empty_result(packet: FramePacket) -> Any:
    return SimpleNamespace(perception={"tracks": [], "captured_at_ms": packet.captured_at_ms,
                                      "expires_at_ms": packet.captured_at_ms + 500},
                           tracks=[], target=None, management=[], raw_tracks=[], preview_tracks=[])


def _process_engine(name: str, engine, packet: FramePacket, gesture: GestureFrame,
                    health: RuntimeHealth, **kwargs):
    try:
        result = engine.process(packet, gesture, **kwargs)
        failed = result.perception.get("inference_source") == "error"
        health.mark(name, error="inference_failed" if failed else None)
        return result, failed
    except Exception as exc:
        health.mark(name, error=str(exc))
        print(f"[INFERENCE] stage={name} failed: {exc}", flush=True)
        empty = _empty_result(packet)
        empty.perception.update(inference_source="error", state="unavailable", error=str(exc))
        if name == "face":
            empty.management = engine.fail_registration(str(exc))
        return empty, True


def _face_focus_perception(perception: dict[str, Any], selected: dict | None) -> dict[str, Any]:
    """Project final gaze without mutating the engine's command/registration evidence."""
    target = dict(selected) if selected is not None else None
    result = {**perception, "target": target, "selection_policy": "largest_face"}
    if perception.get("inference_source") != "error":
        result["state"] = "tracking" if target is not None else "searching"
    identification = perception.get("identification")
    if isinstance(identification, dict):
        track_id = target.get("track_id") if target else None
        name = target.get("name") if target else None
        reference = identification.get("reference")
        same_reference = track_id is not None and str(track_id) == str(identification.get("track_id"))
        constrained_reference = reference in {"speaker", "pointing"}
        if constrained_reference and not same_reference:
            state, reason = "ambiguous", "largest_face_reference_mismatch"
        else:
            state = "identified" if name else "unknown"
            reason = "largest_face_identity" if name else ("identity_unconfirmed" if target else "face_not_found")
        result["identification"] = {
            **identification, "state": state, "reason": reason,
            "track_id": track_id, "name": name,
            "reference": reference if constrained_reference else "largest_face",
            "reference_confirmed": bool(target) and (same_reference or not constrained_reference),
        }
    if target is not None:
        for field in ("pointing_confirmed", "identification_reference_confirmed"):
            target.pop(field, None)
    pointing = perception.get("pointing")
    if isinstance(pointing, dict) and (target is None or str(pointing.get("track_id")) != str(target.get("track_id"))):
        result["pointing"] = {**pointing, "confirmed": False, "track_id": None}
    return result


def _resolve(base: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (base / path).resolve()


def _apply_links(
    perception: dict[str, Any],
    links: dict[str, dict[str, Any]],
) -> None:
    tracks = perception.get("tracks")
    if isinstance(tracks, list):
        for track in tracks:
            if isinstance(track, dict):
                link = links.get(str(track.get("track_id")))
                if link:
                    track.update(link)
    target = perception.get("target")
    if isinstance(target, dict):
        link = links.get(str(target.get("track_id")))
        if link:
            target.update(link)


def _stamp_source_frame(perception: dict[str, Any], packet: FramePacket) -> None:
    perception["frame_width"] = packet.width
    perception["frame_height"] = packet.height
    perception["frame_size"] = [packet.width, packet.height]
    perception["unified_frame_id"] = packet.frame_id


def _scale_pixel_payload(value: Any, scale_x: float, scale_y: float) -> Any:
    """Return a source-coordinate copy without mutating shared engine inputs.

    deepcopy preserves aliases within the copied graph. Visit each coordinate
    object once, even when gesture/pointing fields reference the same ray.
    """
    result = copy.deepcopy(value)
    visited: set[int] = set()
    scaled: set[int] = set()

    def coordinates(node: Any, x_keys: tuple[str, ...], y_keys: tuple[str, ...]) -> None:
        if not isinstance(node, dict) or id(node) in scaled:
            return
        if not all(key in node for key in (*x_keys, *y_keys)):
            return
        scaled.add(id(node))
        for key in x_keys:
            node[key] = int(round(float(node[key]) * scale_x))
        for key in y_keys:
            node[key] = int(round(float(node[key]) * scale_y))

    def visit(node: Any) -> None:
        if not isinstance(node, (dict, list)) or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, list):
            for item in node:
                visit(item)
            return
        coordinates(node.get("bbox"), ("x1", "x2"), ("y1", "y2"))
        for key in ("tip_px", "end_px", "hit_px"):
            coordinates(node.get(key), ("x",), ("y",))
        for nested in node.values():
            visit(nested)

    visit(result)
    return result


def _gesture_for_source(
    gesture: GestureFrame,
    analysis: FramePacket,
    source: FramePacket,
) -> GestureFrame:
    has_ray = bool(
        gesture.pointing_ray is not None
        or any(hand.pointing_ray is not None for hand in gesture.hands)
    )
    if not has_ray or (
        analysis.width == source.width and analysis.height == source.height
    ):
        return gesture
    scale_x = source.width / max(1, analysis.width)
    scale_y = source.height / max(1, analysis.height)
    ray = _scale_pixel_payload(gesture.pointing_ray, scale_x, scale_y)
    event = dict(gesture.event)
    event["ray"] = ray
    scaled_hands: list[GestureHandFrame] = []
    for hand in gesture.hands:
        hand_ray = _scale_pixel_payload(hand.pointing_ray, scale_x, scale_y)
        hand_event = dict(hand.event)
        hand_event["ray"] = hand_ray
        scaled_hands.append(
            replace(hand,
                event=hand_event,
                pointing_ray=hand_ray,
            )
        )
    return replace(gesture,
        event=event,
        pointing_ray=ray,
        hands=scaled_hands,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified single-stream vision runtime")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--livekit-url", default=None)
    parser.add_argument("--livekit-room", default=None)
    parser.add_argument("--livekit-source-identity", default=None)
    parser.add_argument("--livekit-track-name", default=None)
    parser.add_argument("--livekit-receiver-identity", default=None)
    parser.add_argument("--room-output-url", default=None)
    parser.add_argument("--room-command-url", default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--disable-gesture", action="store_true")
    parser.add_argument("--disable-open-vocab", action="store_true")
    parser.add_argument("--check-models", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = _load(config_path)
    enabled = config.get("enabled")
    if type(enabled) is not bool:
        raise ValueError("unified_runtime/config.json enabled must be JSON true or false")
    if not enabled and not args.check_models:
        print("[UNIFIED] disabled in unified_runtime/config.json", flush=True)
        return
    camera = dict(config.get("camera", {}))
    communication = dict(config.get("communication", {}))
    engines = dict(config.get("engines", {}))
    processing = dict(config.get("processing", {}))
    scheduling = dict(processing.get("scheduling", {}))
    analysis_config = dict(processing.get("analysis", {}))
    face_roi_config = dict(processing.get("face_person_roi", {}))
    camera_id = str(camera.get("id") or "reb_vision")
    livekit_url = str(args.livekit_url or camera.get("url") or "").strip()
    livekit_room = str(args.livekit_room or camera.get("room") or "robot-test").strip()
    livekit_source_identity = str(
        args.livekit_source_identity
        or camera.get("source_identity")
        or "camera-a"
    ).strip()
    livekit_track_name = str(
        args.livekit_track_name or camera.get("track_name") or "native-source"
    ).strip()
    livekit_receiver_identity = str(
        args.livekit_receiver_identity or camera.get("receiver_identity") or ""
    ).strip()
    if not livekit_url.lower().startswith(("ws://", "wss://")) and not args.check_models:
        raise ValueError(f"camera.url must be a LiveKit ws/wss URL: {livekit_url!r}")
    if not livekit_room and not args.check_models:
        raise ValueError("camera.room must not be empty")
    if not livekit_source_identity and not args.check_models:
        raise ValueError("camera.source_identity must not be empty")
    output_url = str(args.room_output_url or communication.get("room_output_url") or "").strip()
    command_url = str(args.room_command_url or communication.get("room_command_url") or "").strip()
    face_config = _load(_resolve(config_path.parent, engines.get("face_config", "../face_runtime/config.json")))
    object_config = _load(_resolve(config_path.parent, engines.get("object_config", "../object_runtime/config.json")))
    gesture_config = _load(_resolve(config_path.parent, engines.get("gesture_config", "../gesture_runtime/config.json")))
    avoidance = _load(_resolve(config_path.parent, engines.get("avoidance_config", "../avoidance.json")))
    pointing = dict(gesture_config.get("pointing", {}))
    face_config["_shared_gesture_pointing"] = pointing
    object_config["_shared_gesture_pointing"] = pointing
    face_config["_unified_person_roi"] = face_roi_config

    face_engine: FaceEngine | None = None
    object_engine: ObjectEngine | None = None
    gesture_pipeline: SharedGesturePipeline | None = None
    face_registration_api: FaceRegistrationHttpApi | None = None
    face_expression: FaceExpressionRuntime | None = None
    resources = ExitStack()
    health = RuntimeHealth(int(config.get("health", {}).get("stale_ms", 5000)),
                           required=("input", "inference") + (("output",) if output_url else ())
                           + (("commands",) if command_url else ()))
    interaction = InteractionContext(config.get("interaction", {}))
    runtime_status = RuntimeStatus(max_age_ms=interaction.max_age_ms)
    metadata_enabled = int(config.get("output", {}).get("protocol_version", 1)) == 2
    try:
        face_engine = FaceEngine(
            face_config,
            runtime_root=PROJECT_ROOT / "face_runtime",
            avoidance_config=dict(avoidance.get("face", {})),
        )
        object_engine = ObjectEngine(
            object_config,
            runtime_root=PROJECT_ROOT / "object_runtime",
            avoidance_config=dict(avoidance.get("object", {})),
            disable_open_vocab=args.disable_open_vocab,
        )
        resources.callback(object_engine.close)
        gesture_pipeline = SharedGesturePipeline(
            gesture_config,
            model_root=PROJECT_ROOT / "gesture_runtime",
            disabled=args.disable_gesture,
        )
        resources.callback(gesture_pipeline.close)
        face_expression = FaceExpressionRuntime(
            config.get("face_expression", {}),
            project_root=PROJECT_ROOT,
        )
        resources.callback(face_expression.close)
        if args.check_models:
            if face_expression.enabled and not face_expression.available:
                raise RuntimeError(
                    "Face expression model preflight failed: "
                    f"{face_expression.last_error}"
                )
            print(
                "[UNIFIED_CHECK] ready "
                f"face={face_engine.backend.backend_id}/{face_engine.backend.accelerator} "
                f"expression={face_expression.model_path.name if face_expression.enabled else 'disabled'} "
                f"object_device={object_engine.device} "
                f"gesture={gesture_pipeline.enabled} "
                f"source_resolution=publisher_owned",
                flush=True,
            )
            return

        bind_task_owner(interaction, face_engine=face_engine, object_engine=object_engine)
        command_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        management_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        asr_activity_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
        face_registration_api = FaceRegistrationHttpApi(
            config.get("face_registration_api", {}),
            management_queue,
            vision_state_provider=runtime_status.snapshot,
            default_samples=int(
                face_config.get("registration", {}).get("samples", 18)
            ),
            face_library=face_engine.library,
            state_path=PROJECT_ROOT / "runtime_state" / "face_management.sqlite3",
            health_provider=lambda: {**health.snapshot(), "interaction": {
                "mode": interaction.mode, "reason": interaction.last_reason,
                "request_id": interaction.object_request_id}},
        )
        face_engine.registration_cancel_requested = face_registration_api.is_cancel_requested
        resources.callback(face_registration_api.close)
        resources.callback(lambda: face_registration_api.record_events(face_engine.close()))
        subscriber = RoomCommandSubscriber(
            command_url,
            target_type="visual",
            source="unified",
            command_queue=command_queue,
            management_queue=management_queue,
            source_clock_offset_ms=communication.get("command_clock_offset_ms"),
            on_command_result=runtime_status.record_admission,
            allow_asr=True,
            asr_activity_queue=asr_activity_queue,
        )
        resources.callback(subscriber.close)
        face_attention = FaceAttentionSelector(config.get("face_attention", {}))
        object_attention = ObjectAttentionSelector(
            config.get("object_attention", {}),
            cv2_module=cv2,
        )
        output_config = dict(config.get("output", {}))
        state_root = PROJECT_ROOT / "runtime_state" / "reliable"
        # One transport owns all outputs. Coordinates keep one slot per kind
        # and an internal observation deadline; Person remains internal.
        publisher = RoomEventPublisher(
            output_url,
            "vision.perception",
            "unified",
            reliable_spool_path=state_root / "unified_embedded.sqlite3",
            queue_size=int(output_config.get("publish_queue_size", 128)),
            exact_payloads=True,
            output_protocol_version=2 if metadata_enabled else 1,
            camera_id=camera_id,
        )
        resources.callback(publisher.close)
        publisher.start()
        subscriber.start()
        face_registration_api.start()
        face_expression.start()
        api_key_env = str(camera.get("api_key_env") or "LIVEKIT_API_KEY")
        api_secret_env = str(camera.get("api_secret_env") or "LIVEKIT_API_SECRET")
        capture = LiveKitVideoSource(
            cv2,
            livekit_url,
            livekit_room,
            livekit_source_identity,
            track_name=livekit_track_name,
            receiver_identity=livekit_receiver_identity,
            api_key=os.environ.get(api_key_env, "devkey"),
            api_secret=os.environ.get(api_secret_env, "secret"),
            fps=int(camera.get("fps", 30)),
            read_timeout_s=float(camera.get("read_timeout_s", 1.0)),
        )
        resources.callback(capture.release)
        preview_config = dict(config.get("preview", {}))
        preview_enabled = bool(preview_config.get("enabled", True)) and not args.headless
        preview = StreamPreview(cv2, "Unified Vision Runtime", preview_enabled, 0, 0, 20, 40)
        resources.callback(preview.close)
        renderer = UnifiedRenderer(
            cv2,
            show_gesture_label=bool(
                preview_config.get("show_gesture_label", False)
            ),
        )
        fusion = PersonFaceFusion(**{
            key: value
            for key, value in dict(config.get("fusion", {})).items()
            if key in {
                "minimum_score",
                "ambiguity_margin",
                "upper_body_limit",
                "identity_hold_frames",
                "identity_hold_ms",
                "entity_rebind_iou",
                "entity_rebind_margin",
            }
        })
        inference_scheduler = GlobalInferenceScheduler(
            float(scheduling.get("global_utilization_share", 0.85)),
            dict(
                scheduling.get(
                    "stage_weights",
                    {"face": 0.25, "object": 0.45, "gesture": 0.30},
                )
            ),
            default_stage_ms=dict(
                scheduling.get(
                    "default_stage_ms",
                    {"face": 48.0, "object": 42.0, "gesture": 15.0},
                )
            ),
            priority=tuple(
                scheduling.get("priority", ["object", "gesture", "face"])
            ),
            max_stages_per_frame=int(
                scheduling.get("max_stages_per_frame", 1)
            ),
            gate_factory=AdaptiveRateGate,
        )
        fallback_source_fps = max(
            1.0, float(scheduling.get("fallback_source_fps", camera.get("fps", 30)))
        )
        analysis_width = max(1, int(analysis_config.get("max_width", 1280)))
        analysis_height = max(1, int(analysis_config.get("max_height", 720)))
        preview_width = max(1, int(preview_config.get("max_width", analysis_width)))
        preview_height = max(1, int(preview_config.get("max_height", analysis_height)))
        runtime_metrics = RuntimeMetrics()
        gpu_metrics = GpuMetrics()
        resources.callback(gpu_metrics.close)
        stream_online = False
        last_frame_monotonic = 0.0
        stream_loss_grace_s = max(
            float(camera.get("stream_loss_grace_s", 3.0)),
            float(camera.get("read_timeout_s", 1.0)) * 2.0,
        )
        last_wait_log = 0.0
        log_interval = max(0.5, float(output_config.get("log_interval_s", 5.0)))
        processed_frames = 0
        latest_face_result: Any = None
        latest_selected_face_track_id: Any = None
        latest_selected_face_expression: str | None = None
        latest_selected_object_track_id: Any = None
        latest_object_result: Any = None
        latest_entities: list[dict[str, Any]] = []
        preview_state_lock = threading.Lock()
        preview_state: dict[str, Any] = {
            "stream_fps": None,
            "coordinate_latency_ms": {},
            "face_tracks": [],
            "selected_face_track_id": None,
            "selected_face_expression": None,
            "object_tracks": [],
            "selected_object_track_id": None,
            "selected_object_expires_at_ms": 0,
            "entities": [],
            "gesture": SimpleNamespace(hands=[], raw={}, pointing_ray=None),
            "face_registration": None,
        }

        def render_preview_frame(source_frame: Any) -> Any:
            height, width = source_frame.shape[:2]
            scale = min(
                1.0,
                preview_width / max(1, width),
                preview_height / max(1, height),
            )
            target = (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            )
            if target == (width, height):
                display = source_frame.copy()
            else:
                display = cv2.resize(
                    source_frame,
                    target,
                    interpolation=getattr(cv2, "INTER_AREA", 3),
                )
            with preview_state_lock:
                state = dict(preview_state)
            selected_object_track_id = state["selected_object_track_id"]
            if int(state["selected_object_expires_at_ms"] or 0) <= int(
                time.time() * 1000
            ):
                selected_object_track_id = None
            return renderer.render(
                display,
                stream_fps=state["stream_fps"],
                coordinate_latency_ms=state["coordinate_latency_ms"],
                face_tracks=state["face_tracks"],
                selected_face_track_id=state["selected_face_track_id"],
                selected_face_expression=state["selected_face_expression"],
                object_tracks=state["object_tracks"],
                selected_object_track_id=selected_object_track_id,
                entities=state["entities"],
                gesture=state["gesture"],
                face_registration=state["face_registration"],
            )

        live_preview = False
        latest_frame_provider = getattr(capture, "peek_latest_frame", None)
        if (
            preview.enabled
            and callable(latest_frame_provider)
            and hasattr(preview, "start_live")
        ):
            live_preview = (
                preview.start_live(
                    latest_frame_provider,
                    render_preview_frame,
                    max_fps=float(
                        preview_config.get("max_fps", camera.get("fps", 30))
                    ),
                )
                is True
            )
        stop = False

        def stop_handler(*_args: Any) -> None:
            nonlocal stop
            stop = True

        for signal_name in ("SIGINT", "SIGTERM"):
            signal_value = getattr(signal, signal_name, None)
            if signal_value is not None:
                try:
                    signal.signal(signal_value, stop_handler)
                except (ValueError, OSError):
                    pass

        print(
            f"[UNIFIED] livekit={livekit_url} room={livekit_room} "
            f"source_identity={livekit_source_identity} track_filter=disabled "
            f"output={output_url} command={command_url} "
            f"source_resolution=publisher_owned analysis<={analysis_width}x{analysis_height} "
            f"rates=global_frame_budget preview={str(preview_enabled).lower()} "
            f"preview_live={str(live_preview).lower()}",
            flush=True,
        )
        try:
            while not stop:
                now_ms = int(time.time() * 1000)
                health.mark("loop", at_ms=now_ms)
                face_registration_api.record_events(face_engine.poll_background())
                if publisher.enabled:
                    health.mark("output", error=None if publisher.connected else "disconnected")
                if subscriber.enabled:
                    health.mark("commands", error=None if subscriber.connected else "disconnected")
                while interaction.tick(at_ms=now_ms):
                    expiring_task = interaction.expired_task
                    finish_timed_task(interaction.expired_kind, face_engine=face_engine, object_engine=object_engine,
                                      face_attention=face_attention, object_attention=object_attention,
                                      gesture_pipeline=gesture_pipeline)
                    if expiring_task is not None:
                        runtime_status.finish_task(expiring_task.command.get("request_id"), "completed", "tracking_duration_elapsed")
                    if interaction.expired_kind == "gesture":
                        publisher.publish_gesture({"type": "vision.perception", "kind": "gesture",
                                                   "gesture": {"state": "stop", "active_finger_length_ratio": 0.0}}, expires_at_ms=None)
                    else:
                        publisher.publish_coordinates({"type": "vision.perception", "kind": interaction.expired_kind, "tracks": []}, expires_at_ms=None)
                while True:
                    try:
                        activity = asr_activity_queue.get_nowait()
                    except queue.Empty:
                        break
                    interaction.note_asr(activity, at_ms=int(activity.get("received_at_ms") or now_ms))
                    face_attention.note_asr(
                        activity,
                        at_ms=int(activity.get("received_at_ms") or time.time() * 1000),
                    )
                # Bounded batches leave time for frame processing and timeout
                # polling. Tracking replacement never evicts management work.
                for command in _drain_commands(command_queue, management_queue):
                    if (command.get("action") == "register_face" and command.get("_face_operation_id")
                            and face_registration_api.is_cancel_requested(command.get("face_id"), command["_face_operation_id"])):
                        face_registration_api.record_events([{**command, "state": "cancelled", "reason": "cancelled_before_start"}])
                        continue
                    previous_tasks = interaction.active_tasks
                    accepted = route_command(
                        command, context=interaction, face_engine=face_engine, object_engine=object_engine,
                        face_attention=face_attention, object_attention=object_attention,
                        gesture_pipeline=gesture_pipeline, registration_api=face_registration_api,
                        result_sink=runtime_status.record_command,
                    )
                    for previous_kind, previous_task in previous_tasks.items():
                        if interaction.task_for(previous_kind) is previous_task:
                            continue
                        if previous_kind == "gesture":
                            publisher.publish_gesture({"type": "vision.perception", "kind": "gesture",
                                                       "gesture": {"state": "stop", "active_finger_length_ratio": 0.0}}, expires_at_ms=None)
                        runtime_status.finish_task(previous_task.command.get("request_id"), "cancelled",
                                                   "replaced" if interaction.task_for(previous_kind) is not None else "cancelled")
                    action, target = command.get("action", ""), command.get("target", "")
                    failed_kind = interaction.failed_kind if not accepted else None
                    changes_tracking = action.startswith("track_") or action == "clear_tracking" or action in OBJECT_CLEAR_ACTIONS
                    if (accepted and interaction.last_reason != "idempotent" and changes_tracking) or failed_kind:
                        if failed_kind:
                            affected = ("face", "object") if failed_kind == "all" else (failed_kind,)
                        elif action.startswith("track_"):
                            affected = tuple(kind for kind, task in interaction.active_tasks.items()
                                             if previous_tasks.get(kind) is not task)
                        elif action == "clear_tracking" and target in {"", "all", "visual"}:
                            affected = ("face", "object")
                        else:
                            affected = (command_kind(command),)
                        for kind in affected:
                            if kind in {"face", "object"}:
                                publisher.publish_coordinates({"type": "vision.perception", "kind": kind, "tracks": []}, expires_at_ms=None)
                        if interaction.mode == "paused" or (action == "clear_tracking" and target == "gesture"):
                            publisher.publish_gesture({"type": "vision.perception", "kind": "gesture",
                                                       "gesture": {"state": "stop", "active_finger_length_ratio": 0.0}}, expires_at_ms=None)
                runtime_status.observe(context=interaction)

                ok, frame = capture.read()
                if not ok or frame is None:
                    # A single read timeout is normal on a busy Wi-Fi/room
                    # server. Keep the existing window alive until the stream
                    # has been absent for the configured grace period.
                    if (
                        stream_online
                        and last_frame_monotonic > 0
                        and time.monotonic() - last_frame_monotonic >= stream_loss_grace_s
                    ):
                        stream_online = False
                        preview.hide()
                    if time.monotonic() - last_wait_log >= 5.0:
                        print(
                            f"[UNIFIED] waiting for LiveKit source="
                            f"{livekit_source_identity}",
                            flush=True,
                        )
                        last_wait_log = time.monotonic()
                    continue
                frame_started_monotonic = time.perf_counter()
                observed_at = getattr(capture, "last_frame_observed_at_ms", None)
                metadata = getattr(capture, "last_frame_metadata", {})
                packet = FramePacket(
                    camera_id=camera_id,
                    frame_id=capture.last_frame_sequence,
                    captured_at_ms=observed_at if type(observed_at) is int else (capture.last_frame_received_at_ms or int(time.time() * 1000)),
                    frame=frame,
                    **(metadata if isinstance(metadata, dict) else {}),
                )
                health.mark("input", at_ms=packet.received_at_ms or packet.captured_at_ms)
                stage_failed = False
                def project(payload, deadline):
                    return with_perception_metadata(payload, packet, expires_at_ms=deadline) if metadata_enabled else payload
                processed_frames += 1
                if not stream_online:
                    stream_online = True
                    if live_preview:
                        preview.resume()
                    last_frame_monotonic = time.monotonic()
                    runtime_metrics.reset_window()
                else:
                    last_frame_monotonic = time.monotonic()
                cache = SharedFrameCache(packet, cv2)
                analysis_packet = cache.fit(analysis_width, analysis_height)
                if cache.resize_ms > 0:
                    runtime_metrics.record("shared_resize", cache.resize_ms / 1000.0)
                capture_snapshot = capture.metrics_snapshot()
                source_rate = float(capture_snapshot.get("source_fps") or 0.0)
                if source_rate <= 0.0:
                    source_rate = fallback_source_fps
                cadence_now = time.monotonic()
                stage_plan = inference_scheduler.plan(source_rate, cadence_now)
                gesture_due = "gesture" in stage_plan
                face_due = "face" in stage_plan
                object_due = "object" in stage_plan
                stage_started = time.perf_counter()
                gesture = gesture_pipeline.process(
                    analysis_packet,
                    pointing_required=face_engine.pointing_required or object_engine.pointing_required,
                    run_inference=gesture_due,
                )
                gesture_elapsed = time.perf_counter() - stage_started
                if gesture.updated:
                    runtime_metrics.record("gesture", gesture_elapsed)
                if gesture_due:
                    inference_scheduler.mark("gesture", gesture_elapsed)

                engine_gesture = interaction.filter_gesture(gesture, at_ms=packet.captured_at_ms, kind="gesture")

                scale_x = packet.width / max(1, analysis_packet.width)
                scale_y = packet.height / max(1, analysis_packet.height)
                object_result = None
                object_decision = None
                if object_due:
                    stage_started = time.perf_counter()
                    object_result, object_failed = _process_engine(
                        "object", object_engine, analysis_packet,
                        interaction.filter_gesture(gesture, at_ms=packet.captured_at_ms, kind="object"), health,
                    )
                    stage_failed = stage_failed or object_failed
                    object_result.perception = _scale_pixel_payload(
                        object_result.perception, scale_x, scale_y
                    )
                    object_result.tracks = object_result.perception.get("tracks", [])
                    object_result.target = object_result.perception.get("target")
                    _stamp_source_frame(object_result.perception, packet)
                    latest_object_result = object_result
                    runtime_status.observe(context=interaction, object_perception=object_result.perception, at_ms=packet.captured_at_ms)
                    object_decision = object_attention.select(
                        object_result.perception,
                        frame=analysis_packet.frame,
                        at_ms=packet.captured_at_ms,
                    )
                    latest_selected_object_track_id = (
                        object_decision.track.get("track_id")
                        if isinstance(object_decision.track, dict) else None
                    )
                    object_elapsed = time.perf_counter() - stage_started
                    runtime_metrics.record("object", object_elapsed)
                    inference_scheduler.mark("object", object_elapsed)
                    # Publish this channel as soon as its own observation is
                    # ready, including empty state; Face never gates Object.
                    object_deadline = object_result.perception["expires_at_ms"] if object_decision.track is not None else None
                    _publish_coordinate(
                        publisher,
                        project(compact_object(object_result.perception, object_decision.track), object_deadline),
                        expires_at_ms=object_deadline,
                        latency_started_monotonic=frame_started_monotonic,
                    )

                if face_due:
                    face_object_result = object_result or latest_object_result
                    person_tracks = (
                        face_object_result.tracks
                        if face_object_result is not None
                        and int(
                            face_object_result.perception.get("expires_at_ms") or 0
                        )
                        > packet.captured_at_ms
                        else []
                    )
                    source_gesture = _gesture_for_source(
                        interaction.filter_gesture(gesture, at_ms=packet.captured_at_ms, kind="face"), analysis_packet, packet)
                    stage_started = time.perf_counter()
                    face_result, face_failed = _process_engine(
                        "face", face_engine, packet, source_gesture, health,
                        person_tracks=person_tracks,
                        analysis_packet=analysis_packet,
                    )
                    stage_failed = stage_failed or face_failed
                    face_registration_api.record_events(face_result.management)
                    fusion_started = time.perf_counter()
                    fusion_result = fusion.update(
                        packet,
                        face_result.tracks,
                        person_tracks,
                    )
                    runtime_metrics.record("fusion", time.perf_counter() - fusion_started)
                    _apply_links(face_result.perception, fusion_result.face_links)
                    if face_object_result is not None:
                        _apply_links(
                            face_object_result.perception,
                            fusion_result.person_links,
                        )
                    _stamp_source_frame(face_result.perception, packet)
                    latest_face_result = face_result
                    latest_entities = fusion_result.entities
                    interaction.observe(entities=latest_entities, face_tracks=face_result.tracks,
                                        person_tracks=person_tracks, at_ms=packet.captured_at_ms)
                    face_decision = face_attention.select(
                        face_result.perception,
                        at_ms=int(time.time() * 1000),
                    )
                    focus_face = interaction.select_face(face_decision.track, face_tracks=face_result.tracks,
                                                         at_ms=packet.captured_at_ms)
                    face_engine.set_attention_target(focus_face.get("track_id") if focus_face is not None else None)
                    selected_face_track = face_expression.observe(
                        frame=packet.frame,
                        raw_tracks=face_result.raw_tracks,
                        selected_track=focus_face,
                        frame_id=packet.frame_id,
                        captured_at_ms=packet.captured_at_ms,
                        suspended=face_engine.registration is not None,
                    )
                    focus_perception = _face_focus_perception(face_result.perception, selected_face_track)
                    runtime_status.observe(context=interaction, entities=latest_entities,
                                           face_perception=focus_perception, at_ms=packet.captured_at_ms)
                    _publish_coordinate(
                        publisher,
                        project(compact_face(focus_perception, selected_face_track), face_result.perception["expires_at_ms"]),
                        expires_at_ms=face_result.perception["expires_at_ms"],
                        latency_started_monotonic=frame_started_monotonic,
                    )
                    latest_selected_face_track_id = (
                        selected_face_track.get("track_id")
                        if isinstance(selected_face_track, dict)
                        else None
                    )
                    latest_selected_face_expression = (
                        selected_face_track.get("expression")
                        if isinstance(selected_face_track, dict)
                        else None
                    )
                    face_elapsed = time.perf_counter() - stage_started
                    runtime_metrics.record("face", face_elapsed)
                    inference_scheduler.mark("face", face_elapsed)
                gesture_perception = gesture_pipeline.perception(
                    analysis_packet, engine_gesture
                )
                if gesture_perception is not None:
                    gesture_deadline = int(gesture_perception["captured_at_ms"]) + int(config.get("output", {}).get("gesture_ttl_ms", 500))
                    projected_gesture = project(compact_gesture(gesture_perception), gesture_deadline)
                    publisher.publish_gesture(projected_gesture, expires_at_ms=gesture_deadline,
                                              evidence_id=packet.frame_id)
                if object_due or face_due:
                    health.mark("inference", error="stage_failed" if stage_failed else None)
                    runtime_metrics.record("observation_age", max(0.0, time.time() - packet.captured_at_ms / 1000.0))
                if preview.enabled:
                    preview_packet = cache.fit(preview_width, preview_height)
                    preview_gesture = _gesture_for_source(
                        gesture, analysis_packet, preview_packet
                    )
                    object_preview_tracks = (
                        (latest_object_result.preview_tracks
                         if latest_object_result.preview_tracks is not None
                         else latest_object_result.perception.get("tracks", []))
                        if latest_object_result is not None
                        else []
                    )
                    object_preview_expires_at_ms = (
                        int(latest_object_result.perception.get("expires_at_ms") or 0)
                        if latest_object_result is not None
                        else 0
                    )
                    with preview_state_lock:
                        preview_state.update(
                            stream_fps=(
                            float(capture_snapshot.get("source_fps") or 0.0)
                            if capture_snapshot.get("source_fps")
                            else None
                            ),
                            coordinate_latency_ms=dict(
                                publisher.coordinate_latency_ms
                            ),
                            face_tracks=(
                                latest_face_result.perception.get("tracks", [])
                                if latest_face_result is not None
                                else []
                            ),
                            selected_face_track_id=latest_selected_face_track_id,
                            selected_face_expression=latest_selected_face_expression,
                            object_tracks=object_preview_tracks,
                            selected_object_track_id=latest_selected_object_track_id,
                            selected_object_expires_at_ms=object_preview_expires_at_ms,
                            entities=latest_entities,
                            gesture=preview_gesture,
                            face_registration=face_registration_api.display_status(),
                        )
                    key = (
                        preview.poll_key()
                        if live_preview
                        else preview.show(render_preview_frame(preview_packet.frame))
                    )
                else:
                    key = -1
                if key in (ord("q"), ord("Q"), 27):
                    break
                runtime_metrics.loop_frames += 1
                now = time.monotonic()
                elapsed = now - runtime_metrics.started_at
                if elapsed >= log_interval:
                    capture_metrics = capture.metrics_snapshot()
                    stage_metrics = runtime_metrics.snapshot(elapsed)
                    face_tracks = (
                        len(latest_face_result.tracks)
                        if latest_face_result is not None
                        else 0
                    )
                    object_tracks = (
                        len(latest_object_result.tracks)
                        if latest_object_result is not None
                        else 0
                    )
                    print(
                        "[UNIFIED_PERF] "
                        + json.dumps(
                            {
                                **stage_metrics,
                                "capture_transport": capture.decoder_name,
                                "source_fps": round(float(capture_metrics["source_fps"]), 2),
                                "source_frame": [packet.width, packet.height],
                                "analysis_frame": [analysis_packet.width, analysis_packet.height],
                                "decode_ms": round(float(capture_metrics["decode_ms"]), 2),
                                "read_wait_ms": round(float(capture_metrics["read_wait_ms"]), 2),
                                "dropped_stale": int(capture_metrics["consumer_dropped_frames"]),
                                "face_tracks": face_tracks,
                                "object_tracks": object_tracks,
                                "person_entities": len(latest_entities),
                                "face_expression": {
                                    "available": face_expression.available,
                                    "runs": face_expression.inference_runs,
                                    "average_ms": round(
                                        face_expression.average_inference_ms,
                                        2,
                                    ),
                                    "error": face_expression.last_error,
                                },
                                "face_inference_source": (
                                    latest_face_result.perception.get("inference_source")
                                    if latest_face_result is not None
                                    else None
                                ),
                                "adaptive_target_fps": {
                                    name: round(value, 2)
                                    for name, value in inference_scheduler.target_fps.items()
                                },
                                "frame_inference_budget": {
                                    "budget_ms": round(
                                        inference_scheduler.last_budget_ms, 2
                                    ),
                                    "estimated_ms": round(
                                        inference_scheduler.last_estimated_ms, 2
                                    ),
                                    "plan": list(inference_scheduler.last_plan),
                                },
                                "output_queue": publisher.pending_count,
                                "reliable_queue": publisher.pending_reliable_count,
                                "gpu": gpu_metrics.snapshot(),
                                "preview": preview.enabled,
                            },
                            ensure_ascii=True,
                        ),
                        flush=True,
                    )
                    runtime_metrics.reset_window()
                if args.max_frames > 0 and processed_frames >= args.max_frames:
                    break
        finally:
            for task in interaction.active_tasks.values():
                runtime_status.finish_task(task.command.get("request_id"), "failed", "runtime_stopped")
            health.stop()
    finally:
        resources.close()
        if face_engine is not None and face_registration_api is None:
            face_engine.close()


if __name__ == "__main__":
    main()
