from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
STANDALONE_ROOT = ROOT.parent
if str(STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(STANDALONE_ROOT))

from common.preview_window import StreamPreview
from gesture_runtime.fusion import (
    GestureCommandLifecycle,
    GestureEngine,
    PointingConfirmation,
    SingleFingerCommandDetector,
    clip_pointing_ray,
    finger_tip_norm,
    hand_bbox_norm,
    is_confirmed_index_pointing,
    ray_target_intersection,
    should_suppress_gesture_command,
    should_run_gesture_inference,
)
from common.room_command_subscriber import RoomCommandSubscriber
from common.room_event_publisher import RoomEventPublisher
from common.shared_config import load_shared_config
from common.video_source import WebSocketImageSource
from common.vision_protocol import PERCEPTION_MESSAGE_TYPE, make_perception_event
from object_runtime.class_catalog import load_class_catalog
from object_runtime.command_state import ObjectCommandState
from object_runtime.debug_renderer import ObjectDebugRenderer
from object_runtime.detector import (
    OpenVocabularyTargetManager as ModularOpenVocabularyTargetManager,
    ResidentObjectDetector,
    parse_ultralytics_detections as modular_parse_ultralytics_detections,
    resolve_inference_device,
)
from object_runtime.perception_builder import (
    build_avoidance_event,
    candidate_track_payload as build_candidate_track_payload,
    build_gesture_event,
    build_gesture_perception,
    build_object_perception_event,
    build_pointing_event,
    build_target_track_payload,
)
from object_runtime.reference_resolver import ResidentQueryFallbackPolicy
from object_runtime.identification import (
    AsyncObjectIdentifier,
    IdentificationRequest,
    candidate_roi_norm,
    held_reference_candidates,
    resolve_reference_candidate,
)
from object_runtime.target_selector import (
    TargetSelector,
    compute_pointing_ray as modular_compute_pointing_ray,
    normalized_offset as modular_normalized_offset,
    ray_box_score as modular_ray_box_score,
    ray_mask_weighted_score as modular_ray_mask_weighted_score,
    transform_mask_polygon as modular_transform_mask_polygon,
)


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"configuration file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a JSON object: {path}")
    return payload


def open_camera(source: int | str, width: int, height: int, fps: int):
    return WebSocketImageSource(cv2, str(source), width, height, fps)




def run_geometry_self_test() -> None:
    """Exercise mask extraction, tracker transform, and pointing fusion."""

    frame_size = (1000, 1000)
    source_polygon = np.array(
        [[400.0, 450.0], [600.0, 450.0], [600.0, 550.0], [400.0, 550.0]],
        dtype=np.float32,
    )
    fake_result = SimpleNamespace(
        names={0: "query object"},
        boxes=[
            SimpleNamespace(
                conf=np.array([0.9]),
                xyxy=np.array([[300.0, 300.0, 700.0, 700.0]]),
                cls=np.array([0]),
                id=None,
            )
        ],
        masks=SimpleNamespace(xy=[source_polygon]),
    )
    parsed = modular_parse_ultralytics_detections(
        fake_result,
        "query object",
        "yoloe",
        frame_size,
        900001,
    )
    assert len(parsed) == 1 and len(parsed[0].get("mask_polygon", [])) == 4

    transformed = modular_transform_mask_polygon(
        parsed[0]["mask_polygon"],
        (300, 300, 700, 700),
        (400, 200, 800, 600),
        frame_size,
    )
    assert transformed is not None
    assert np.allclose(transformed[0], (500.0, 350.0), atol=1e-6)
    assert modular_transform_mask_polygon(
        parsed[0]["mask_polygon"],
        (300, 300, 300, 700),
        (400, 200, 800, 600),
        frame_size,
    ) is None

    ray = {
        "origin": {"x": 0.1, "y": 0.5},
        "direction": {"x": 1.0, "y": 0.0},
        "tip_px": {"x": 100, "y": 500},
    }
    bbox_only_score = modular_ray_box_score(ray, parsed[0], frame_size)
    hit_score, hit = modular_ray_mask_weighted_score(ray, parsed[0], frame_size)
    assert hit is True and hit_score >= bbox_only_score

    miss_candidate = dict(parsed[0])
    miss_candidate["mask_polygon"] = [
        (400.0, 320.0),
        (600.0, 320.0),
        (600.0, 380.0),
        (400.0, 380.0),
    ]
    miss_score, miss = modular_ray_mask_weighted_score(
        ray,
        miss_candidate,
        frame_size,
    )
    assert miss is False and miss_score <= bbox_only_score

    resident_candidate = dict(parsed[0])
    resident_candidate.pop("mask_polygon", None)
    resident_score, resident_hit = modular_ray_mask_weighted_score(
        ray,
        resident_candidate,
        frame_size,
    )
    assert resident_hit is None and resident_score == bbox_only_score

    class _EmptyDetectionModel:
        @staticmethod
        def predict(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [SimpleNamespace(names={}, boxes=[])]

    class _MovingTracker:
        @staticmethod
        def update(_frame: np.ndarray) -> tuple[bool, tuple[float, float, float, float]]:
            return True, (310.0, 300.0, 400.0, 400.0)

    manager = ModularOpenVocabularyTargetManager(
        {"enabled": True, "relocate_interval_frames": 8},
        frame_size,
    )
    manager.query = "query object"
    manager.model = _EmptyDetectionModel()
    manager.applied_query = manager.query
    manager.last_candidate = dict(parsed[0])
    manager.tracker = _MovingTracker()
    manager.last_relocalize_frame = 0
    continued = manager.update(
        np.zeros((16, 16, 3), dtype=np.uint8),
        8,
    )
    assert continued is not None
    assert continued["source"] == "yoloe_tracker"
    assert continued["bbox"] == (310, 300, 710, 700)
    print(
        "[GEOMETRY_SELF_TEST] "
        + json.dumps(
            {
                "mask_extraction": "ok",
                "tracker_affine": "ok",
                "bbox_score": bbox_only_score,
                "mask_hit_score": hit_score,
                "mask_miss_score": miss_score,
                "resident_bbox_unchanged": True,
                "relocalize_miss_tracker_continuity": True,
            },
            ensure_ascii=True,
        ),
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Windows object tracking")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--stream-url", default=None, help="WebSocket image stream URL")
    parser.add_argument("--room-output-url", default=None, help="reb_visualdata perception room URL")
    parser.add_argument("--room-command-url", default=None, help="Robot room URL for commands and ASR (normally reb_main)")
    parser.add_argument("--headless", action="store_true", help="Disable the OpenCV preview window")
    parser.add_argument("--disable-gesture", action="store_true", help="Disable MediaPipe gesture inference")
    parser.add_argument("--disable-open-vocab", action="store_true", help="Disable on-demand YOLOE grounding")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration/dependencies without opening a stream")
    parser.add_argument(
        "--geometry-self-test",
        action="store_true",
        help="Validate mask/ray geometry without loading a model or opening a stream",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Load YOLO26, encode one YOLOE text prompt, and initialize MediaPipe without frame inference",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Object class to follow, for example: bottle or 'cell phone'.",
    )
    return parser.parse_args()


def read_target_commands(command_queue: queue.Queue[dict[str, Any]]) -> None:
    while True:
        try:
            command = input().strip()
        except EOFError:
            return
        if not command:
            continue
        value = command.strip()
        lowered = value.lower()
        if lowered in {"auto", "clear", "stop"}:
            command_queue.put(
                {
                    "type": "vision.command",
                    "message_type": "vision.command",
                    "action": "clear_tracking",
                    "intent": "clear_tracking",
                    "target": "object",
                    "source": "manual",
                    "priority": 90,
                    "request_id": f"manual_{time.time_ns()}",
                }
            )
            continue
        if lowered.startswith("target "):
            value = value.split(maxsplit=1)[1].strip()
        if value:
            command_queue.put(
                {
                    "type": "vision.command",
                    "message_type": "vision.command",
                    "action": "track_object",
                    "intent": "track_object",
                    "target": "object",
                    "query": value,
                    "source": "manual",
                    "priority": 90,
                    "request_id": f"manual_{time.time_ns()}",
                }
            )


def main() -> None:
    args = parse_args()
    if args.geometry_self_test:
        run_geometry_self_test()
        return
    import torch
    from ultralytics import YOLO

    config = load_config(Path(args.config))
    avoidance_root = load_shared_config(STANDALONE_ROOT / "avoidance.json")
    gesture_config = load_config(STANDALONE_ROOT / "gesture_runtime" / "config.json")
    avoidance_config = avoidance_root.get("object", {})
    preview_config = config.get("preview", {})
    if not isinstance(preview_config, dict):
        raise ValueError("object_runtime/config.json preview must be a JSON object")
    preview_config_enabled = preview_config.get("enabled", True)
    if type(preview_config_enabled) is not bool:
        raise ValueError(
            "object_runtime/config.json preview.enabled must be JSON true or false"
        )
    camera_config = config["camera"]
    width = int(camera_config["width"])
    height = int(camera_config["height"])
    communication = config.get("communication", {})
    stream_url = args.stream_url or camera_config.get("url") or ""
    video_source = str(stream_url).strip()
    if not video_source.lower().startswith(("ws://", "wss://")):
        raise ValueError(f"camera.url must be a WebSocket image room URL: {video_source!r}")
    command_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)

    room_output_url = args.room_output_url or communication.get(
        "room_output_url",
        "ws://192.168.1.19:8090/robot/room/reb_visualdata",
    )
    room_command_url = args.room_command_url or communication.get(
        "room_command_url",
        "ws://192.168.1.19:8090/robot/room/reb_main",
    )
    publisher = RoomEventPublisher(
        room_output_url,
        PERCEPTION_MESSAGE_TYPE,
        "object",
        reliable_spool_path=STANDALONE_ROOT / "runtime_state" / "reliable" / "object.sqlite3",
    )
    command_subscriber = RoomCommandSubscriber(room_command_url, "object", "object", command_queue)
    allowed_classes = {
        str(name).strip().lower()
        for name in config["tracking"].get("allowed_classes", [])
        if str(name).strip()
    }
    single_finger_config = gesture_config.get("single_finger_command", {})

    model_config = config.get("model", {})
    configured_device = model_config.get("device", "auto")
    cuda_available = bool(torch.cuda.is_available())
    inference_device = resolve_inference_device(
        configured_device,
        cuda_available,
    )
    if inference_device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    print(
        f"[OBJECT_DEVICE] configured={configured_device!r} "
        f"resolved={inference_device} cuda_available={cuda_available}",
        flush=True,
    )
    resident_model_path = str(model_config.get("path") or "model/yolo26n.pt")
    resident_path = Path(resident_model_path)
    if not resident_path.is_absolute():
        resident_path = ROOT / resident_path
    resident_download_name = str(
        model_config.get("download_name")
        or Path(resident_model_path).name
        or "yolo26n.pt"
    )
    resident_ref = str(resident_path) if resident_path.exists() else resident_download_name
    try:
        model = YOLO(resident_ref, verbose=False)
        try:
            model.to(inference_device)
        except Exception as exc:
            if not inference_device.startswith("cuda"):
                raise
            print(
                f"[OBJECT_DEVICE] accelerator_fallback from={inference_device} "
                f"to=cpu reason={str(exc)!r}",
                flush=True,
            )
            inference_device = "cpu"
            model.to(inference_device)
    except Exception as exc:
        print(
            f"[OBJECT] YOLO26n unavailable path={resident_model_path!r} "
            f"download_name={resident_download_name!r}: {exc}",
            flush=True,
        )
        command_subscriber.close()
        publisher.close()
        raise RuntimeError(
            "YOLO26n is required for the object runtime; "
            f"place {resident_download_name} at {resident_model_path}"
        ) from exc
    model_names = model.names
    model_name_sequence = [
        str(name).strip().lower()
        for name in (
            [model_names[index] for index in sorted(model_names)]
            if isinstance(model_names, dict)
            else model_names
        )
    ]
    supported_classes = {
        name for name in model_name_sequence if name
    }
    dataset_config = config.get("dataset", {})
    dataset_path = Path(dataset_config.get("path") or "datasets/coco80.json")
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    class_catalog = load_class_catalog(dataset_path)
    class_catalog.validate_model_names(model_name_sequence)
    print(
        f"[OBJECT_DATASET] name={class_catalog.name!r} "
        f"classes={len(class_catalog.names)} path={dataset_path}",
        flush=True,
    )
    configured_aliases = config["tracking"].get("class_aliases", {})
    class_aliases = dict(class_catalog.chinese_aliases)
    class_aliases.update(
        {
            str(alias).strip().lower(): str(class_name).strip().lower()
            for alias, class_name in configured_aliases.items()
            if str(alias).strip() and str(class_name).strip()
        }
    )
    active_classes = allowed_classes or supported_classes
    open_vocab_config = dict(config.get("open_vocab", {}))
    held_reference_min_score = min(
        1.0,
        max(0.0, float(open_vocab_config.get("held_reference_min_score", 0.15))),
    )
    if args.disable_open_vocab:
        open_vocab_config["enabled"] = False
    if args.check_models:
        check_gesture: GestureEngine | None = None
        try:
            if bool(open_vocab_config.get("enabled", True)) and not args.disable_open_vocab:
                check_open_vocab = ModularOpenVocabularyTargetManager(
                    open_vocab_config,
                    (width, height),
                    inference_device,
                )
                check_open_vocab.set_query("cup")
                if not check_open_vocab._ensure_model():
                    raise RuntimeError(check_open_vocab.last_error or "YOLOE failed to load")
                if not check_open_vocab._set_text_query():
                    raise RuntimeError(
                        check_open_vocab.last_error or "YOLOE text embedding failed"
                    )
                print("[CHECK_MODELS] resident=ready yoloe=ready text_prompt='cup'", flush=True)
            else:
                print("[CHECK_MODELS] resident=ready yoloe=disabled", flush=True)

            if bool(gesture_config.get("enabled", True)) and not args.disable_gesture:
                gesture_model_path = STANDALONE_ROOT / "gesture_runtime" / gesture_config["model"]
                if not gesture_model_path.is_file():
                    raise FileNotFoundError(
                        f"MediaPipe gesture model is missing: {gesture_model_path}"
                    )
                if sys.platform == "darwin":
                    # MediaPipe 0.10.x may abort the whole process while creating
                    # its Metal graph in a headless macOS session, before Python can
                    # catch an exception.  The production target is Windows, where
                    # this branch is not taken and the real VIDEO engine is opened.
                    print(
                        "[CHECK_MODELS] gesture=asset_ready initialization=skipped "
                        "platform=darwin reason=headless_metal_unsafe",
                        flush=True,
                    )
                else:
                    check_gesture = GestureEngine(
                        gesture_model_path,
                        int(gesture_config.get("smoothing_window", 5)),
                        float(gesture_config.get("min_hand_detection_confidence", 0.5)),
                        float(gesture_config.get("min_hand_presence_confidence", 0.5)),
                        float(gesture_config.get("min_tracking_confidence", 0.5)),
                        int(gesture_config.get("num_hands", 2)),
                    )
                    print(
                        "[CHECK_MODELS] gesture=ready mode=VIDEO frame_inference=skipped",
                        flush=True,
                    )
            else:
                print(
                    "[CHECK_MODELS] gesture=disabled",
                    flush=True,
                )
        finally:
            if check_gesture is not None:
                check_gesture.close()
            command_subscriber.close()
            publisher.close()
        return
    if args.dry_run:
        print(
            f"[DRY_RUN] resident_model={resident_model_path} "
            f"open_vocab={open_vocab_config.get('path', 'model/yoloe-26n-seg.pt')} "
            f"stream={video_source} output={room_output_url} commands={room_command_url}",
            flush=True,
        )
        command_subscriber.close()
        publisher.close()
        return
    publisher.start()
    command_subscriber.start()
    open_vocab_manager = ModularOpenVocabularyTargetManager(
        open_vocab_config,
        (width, height),
        inference_device,
    )
    gesture_engine = None
    if bool(gesture_config.get("enabled", True)) and not args.disable_gesture:
        try:
            gesture_engine = GestureEngine(
                STANDALONE_ROOT / "gesture_runtime" / gesture_config["model"],
                int(gesture_config.get("smoothing_window", 5)),
                float(gesture_config.get("min_hand_detection_confidence", 0.5)),
                float(gesture_config.get("min_hand_presence_confidence", 0.5)),
                float(gesture_config.get("min_tracking_confidence", 0.5)),
                int(gesture_config.get("num_hands", 2)),
            )
        except Exception as exc:
            command_subscriber.close()
            publisher.close()
            raise RuntimeError(
                f"MediaPipe gesture runtime failed to initialize: {exc}"
            ) from exc
    single_finger_detector = SingleFingerCommandDetector(single_finger_config)
    capture = open_camera(video_source, width, height, int(camera_config["fps"]))
    track_cache: dict[str, dict[str, Any]] = {}
    active_track_id: Optional[int] = None
    active_target_source: Optional[str] = None
    last_log_time = 0.0
    last_stream_wait_log = 0.0
    stream_online = False
    log_interval = float(config["output"]["log_interval_s"])
    perception_ttl_ms = max(100, int(config["output"].get("ttl_ms", 500)))
    track_hold_s = float(config["tracking"].get("track_hold_s", 0.6))
    tracker_config = str(config["tracking"].get("tracker", "bytetrack.yaml"))
    minimum_area_ratio = float(config["tracking"].get("minimum_area_ratio", 0.002))
    avoidance_area_ratio_threshold = min(
        1.0,
        max(0.0, float(avoidance_config.get("area_ratio_threshold", 0.7))),
    )
    avoidance_excluded_classes = {
        str(name).strip().lower()
        for name in avoidance_config.get("excluded_classes", ["person"])
        if str(name).strip()
    }
    window_name = "Standalone Object Runtime"
    preview = StreamPreview(
        cv2,
        window_name,
        preview_config_enabled and not args.headless,
        width,
        height,
        700,
        40,
    )
    debug_renderer = ObjectDebugRenderer(cv2)
    resident_detector = ResidentObjectDetector(
        model,
        config["tracking"],
        active_classes,
        inference_device,
    )
    target_selector = TargetSelector(config["tracking"])
    frame_index = 0
    current_gesture: dict[str, Any] = {
        "name": "no_hand",
        "score": 0.0,
        "fingertips": [],
        "landmarks": [],
        "handedness": "unknown",
        "handedness_score": 0.0,
    }
    gesture_command_request_id: Any = None
    gesture_lifecycle = GestureCommandLifecycle(
        float(single_finger_config.get("heartbeat_interval_s", 0.5)),
        float(single_finger_config.get("neutral_rearm_s", 0.25)),
    )
    configured_target = args.target
    if configured_target is None:
        configured_target = config["tracking"].get("target_class")
    configured_target_name = str(configured_target or "").strip().lower() or None
    reference_config = config["tracking"].get("reference_resolution", {})
    command_state = ObjectCommandState(
        supported_classes=supported_classes,
        class_aliases=class_aliases,
        force_open_vocab=bool(open_vocab_config.get("force_for_asr", False)),
        configured_target=configured_target_name,
        auto_motion_default=bool(
            config["tracking"].get("auto_motion_enabled", False)
        ),
        fuzzy_match_enabled=bool(reference_config.get("fuzzy_enabled", True)),
        fuzzy_min_score=float(reference_config.get("fuzzy_min_score", 0.9)),
        fuzzy_min_margin=float(reference_config.get("fuzzy_min_margin", 0.08)),
    )
    if configured_target_name and command_state.requested_target_class is None:
        print(
            f"[TARGET] unknown class={configured_target_name!r}; "
            "starting in idle mode"
        )
    requested_target_class = command_state.requested_target_class
    auto_motion_enabled = command_state.auto_motion_enabled
    requested_query = command_state.requested_query
    requested_model_query = command_state.requested_model_query
    pointing_mode = command_state.pointing_mode
    identification_requested = command_state.identification_requested
    reference = command_state.reference
    category_hint = command_state.category_hint
    active_request_id = command_state.active_request_id
    identification_epoch = 0
    identification_track_id: Any = None
    confirmed_identification_payload: dict[str, Any] | None = None
    identification_config = dict(config.get("identification", {}))
    object_identifier = AsyncObjectIdentifier(
        None,
        consensus_frames=int(identification_config.get("consensus_frames", 3)),
        consensus_margin=float(identification_config.get("consensus_margin", 0.08)),
    )
    resident_fallback = ResidentQueryFallbackPolicy(
        open_vocab_config,
        float(config["tracking"].get("confidence", 0.3)),
    )
    resident_fallback.reset(
        requested_target_class,
        requested_query or requested_target_class,
        now=time.monotonic(),
    )
    fallback_diagnostics = resident_fallback.last_diagnostics
    pointing_confirmation = PointingConfirmation(
        int(gesture_config.get("pointing", {}).get("confirm_frames", 3)),
        float(gesture_config.get("pointing", {}).get("min_ray_score", 0.42)),
        float(gesture_config.get("pointing", {}).get("min_score_margin", 0.08)),
    )
    auto_pointing = bool(gesture_config.get("pointing", {}).get("auto_enable", False))
    command_thread = threading.Thread(
        target=read_target_commands,
        args=(command_queue,),
        name="object-target-command",
        daemon=True,
    )
    command_thread.start()

    camera_id = str(
        camera_config.get("id")
        or camera_config.get("camera_id")
        or "reb_vision"
    )

    def publish_management(
        state: str,
        *,
        event_kind: str = "management",
        **details: Any,
    ) -> None:
        publisher.publish_reliable(
            make_perception_event(
                "object",
                camera_id=camera_id,
                frame_id=None,
                tracks=[],
                state=state,
                source="object",
                event_kind=event_kind,
                **details,
            )
        )

    print(f"[OBJECT] source={capture.label} model={config['model']['path']}")
    print(f"[ROOM_WS] enabled={publisher.enabled} url={publisher.url or '-'}")
    print(f"[ROOM_CMD] enabled={command_subscriber.enabled} url={command_subscriber.url or '-'} runtime=object")
    print(
        f"[OBJECT] tracker={tracker_config} classes="
        f"{'all model classes' if not allowed_classes else sorted(active_classes)} "
        f"count={len(active_classes)}"
    )
    print(f"[GESTURE] enabled={gesture_engine is not None}")
    print(
        f"[TARGET] mode={('named_target' if requested_target_class else ('auto_motion' if auto_motion_enabled else 'idle'))} "
        f"class={requested_target_class or '-'}"
    )
    print("[TARGET] local commands: target bottle | target cell phone | clear")
    print("[OBJECT] press Q or ESC to exit")
    publish_management(
        "waiting_for_stream",
        event_kind="runtime_status",
        runtime_status={"state": "waiting_for_stream", "stream": capture.label},
    )

    def process_target_commands() -> None:
        nonlocal requested_target_class, requested_query, requested_model_query
        nonlocal pointing_mode
        nonlocal auto_motion_enabled
        nonlocal active_request_id
        nonlocal gesture_command_request_id
        nonlocal fallback_diagnostics
        nonlocal identification_requested, reference, category_hint, identification_epoch, identification_track_id, confirmed_identification_payload

        while True:
            try:
                target_message = command_queue.get_nowait()
            except queue.Empty:
                return

            decision = command_state.apply(target_message)
            if decision.action == "clear_tracking":
                held_before_clear = single_finger_detector.held_pose
                gesture_lifecycle.block_if_held(
                    held_before_clear,
                    bool(single_finger_detector.last_result.get("valid")),
                )
                single_finger_detector.reset_confirmation()
            if not decision.accepted:
                publish_management(
                    "command_ignored",
                    command_status={
                        "action": decision.action,
                        "request_id": decision.request_id,
                        "reason": decision.reason,
                        **decision.status_fields,
                    },
                )
                if decision.reason == "lower_priority":
                    print(
                        f"[TARGET] ignored lower_priority="
                        f"{decision.status_fields['incoming_priority']} "
                        f"active_priority={decision.status_fields['active_priority']} "
                        f"request_id={decision.request_id}",
                        flush=True,
                    )
                continue

            requested_target_class = command_state.requested_target_class
            requested_query = command_state.requested_query
            requested_model_query = command_state.requested_model_query
            pointing_mode = command_state.pointing_mode
            identification_requested = command_state.identification_requested
            reference = command_state.reference
            category_hint = command_state.category_hint
            auto_motion_enabled = command_state.auto_motion_enabled
            active_request_id = command_state.active_request_id
            gesture_command_request_id = command_state.gesture_command_request_id
            identification_epoch += 1
            object_identifier.reset()
            identification_track_id = None
            confirmed_identification_payload = None
            resident_fallback.reset(
                requested_target_class,
                requested_query or requested_target_class,
                now=time.monotonic(),
            )
            fallback_diagnostics = resident_fallback.last_diagnostics
            if decision.reset_tracking:
                target_selector.reset()
                pointing_confirmation.reset()
            if decision.clear_open_vocab:
                open_vocab_manager.clear()
            if decision.open_vocab_query:
                open_vocab_manager.set_query(decision.open_vocab_query)
            if decision.action == "clear_tracking":
                print("[TARGET] cleared mode=idle", flush=True)
            elif decision.mode not in {"standby"}:
                print(
                    f"[TARGET] mode={decision.mode} query={requested_query or '-'} "
                    f"model_prompt={requested_target_class or requested_model_query or '-'}",
                    flush=True,
                )
            publish_management(
                "command_accepted",
                command_status={
                    "action": decision.action,
                    "request_id": decision.request_id,
                    "mode": decision.mode,
                    **decision.status_fields,
                },
            )

    try:
        while True:
            process_target_commands()
            ok, frame = capture.read()
            if not ok or frame is None:
                if stream_online:
                    preview.hide()
                    publish_management(
                        "stream_offline",
                        event_kind="runtime_status",
                        runtime_status={
                            "state": "stream_offline",
                            "stream": capture.label,
                        },
                    )
                now_monotonic = time.monotonic()
                if now_monotonic - last_stream_wait_log >= 5.0:
                    print(f"[OBJECT] waiting for stream source={capture.label}")
                    last_stream_wait_log = now_monotonic
                stream_online = False
                time.sleep(0.05)
                continue
            frame_received_at_ms = (
                capture.last_frame_received_at_ms or int(time.time() * 1000)
            )
            if not stream_online:
                print(f"[OBJECT] stream online source={capture.label}")
                stream_online = True
                publish_management(
                    "stream_online",
                    event_kind="runtime_status",
                    runtime_status={
                        "state": "stream_online",
                        "stream": capture.label,
                    },
                )

            frame_h, frame_w = frame.shape[:2]
            frame_index += 1

            # All local gesture deadlines use the same monotonic sample time as
            # object tracking.  Room timestamps are assigned only at publish.
            now = time.monotonic()
            gesture_updated = False
            if gesture_engine and should_run_gesture_inference(
                frame_index,
                int(gesture_config.get("interval", 2)),
                pointing_mode or auto_pointing,
            ):
                try:
                    current_gesture = gesture_engine.infer(frame)
                    gesture_updated = True
                except Exception as exc:
                    print(f"[GESTURE] inference_error={exc}")
                    current_gesture = {
                        "name": "no_hand",
                        "score": 0.0,
                        "fingertips": [],
                        "landmarks": [],
                        "handedness": "unknown",
                        "handedness_score": 0.0,
                    }
                    gesture_updated = True

            if gesture_updated:
                single_finger_detector.update(
                    current_gesture,
                    now=now,
                    frame_size=(frame_w, frame_h),
                )
            observed_hands = current_gesture.get("hands")
            if not isinstance(observed_hands, list):
                observed_hands = [current_gesture]
            hand_references = [(hand.get("hand_track_id", "primary"), box)
                for hand in observed_hands
                if (box := hand_bbox_norm(hand.get("landmarks", []))) is not None]
            held_reference_waiting = (
                reference == "held_by_hand" and not hand_references
            )

            # Internal hold/release/heartbeat deadlines must not jump when the
            # host clock is corrected.  Outbound events still receive epoch
            # timestamps from ``make_perception_event``.
            minimum_area = frame_w * frame_h * minimum_area_ratio
            display_detections, current_detections = resident_detector.detect(
                frame,
                frame_index=frame_index,
                now=now,
                track_cache=track_cache,
            )

            for cache_key, cached in list(track_cache.items()):
                age = now - float(cached["last_seen"])
                if int(cached.get("last_seen_frame", -1)) == frame_index:
                    continue
                if age > track_hold_s:
                    del track_cache[cache_key]

            # An exact COCO request always starts on resident YOLO26n.  YOLOE
            # is added only when that request cannot be stably satisfied or a
            # configured visually-confusable class persists.  Both detectors
            # remain independent; no resident label is rewritten.
            fallback_decision = resident_fallback.observe(
                current_detections,
                now=now,
            )
            fallback_diagnostics = fallback_decision.diagnostics
            if (
                fallback_decision.should_escalate
                and requested_model_query is None
                and command_state.activate_open_vocab_fallback(
                    fallback_decision.model_prompt
                )
            ):
                requested_model_query = command_state.requested_model_query
                open_vocab_manager.set_query(requested_model_query)
                print(
                    f"[YOLO_FALLBACK] class={requested_target_class!r} "
                    f"prompt={requested_model_query!r} "
                    f"reason={fallback_decision.diagnostics.get('escalation_reason')}",
                    flush=True,
                )

            # Open-vocabulary grounding is demand-driven.  YOLOE performs a
            # fresh localization only at the configured interval; an OpenCV
            # tracker supplies the intermediate frames and keeps the query
            # target independent from the resident YOLO26 tracker IDs.
            open_vocab_manager.frame_size = (frame_w, frame_h)
            open_candidate = open_vocab_manager.update(
                frame,
                frame_index,
                reference_bbox=(
                    target_selector.previous_target.get("bbox")
                    if target_selector.previous_target
                    else None
                ),
                hand_references=(
                    hand_references
                    if reference == "held_by_hand"
                    else None
                ),
                held_reference_required=reference == "held_by_hand",
            )
            if open_candidate is not None:
                open_candidate["last_seen"] = now
                open_candidate["motion_offset"] = modular_normalized_offset(
                    open_candidate["center"],
                    (
                        target_selector.previous_target.get("center")
                        if target_selector.previous_target
                        else None
                    ),
                    (frame_w, frame_h),
                )
                open_candidate["cache_key"] = f"id:{open_candidate.get('track_id')}"
                display_detections.append(open_candidate)
                current_detections.append(open_candidate)
                track_cache[open_candidate["cache_key"]] = open_candidate.copy()

            gesture_name = str(current_gesture.get("name") or "no_hand")
            gesture_score = float(current_gesture.get("score") or 0.0)
            commands = gesture_config.get("commands", {})
            command = commands.get(gesture_name, {}) if gesture_score >= float(gesture_config.get("min_score", 0.5)) else {}
            action = str(command.get("action") or "")

            index_pointing_active = is_confirmed_index_pointing(
                single_finger_detector.active,
                single_finger_detector.active_finger,
            )
            pointing_ray = (
                modular_compute_pointing_ray(current_gesture, (frame_w, frame_h))
                if index_pointing_active
                else None
            )
            pointing_candidate: dict[str, Any] | None = None
            ranked_pointing: list[tuple[Any, float]] = []
            if (pointing_mode or auto_pointing) and pointing_ray is not None:
                ray_candidates = [
                    candidate
                    for candidate in current_detections
                    if str(candidate.get("class") or "").lower() not in {"person", "hand"}
                ]
                # A textual query narrows the association to the YOLOE target
                # when available; otherwise the ray chooses among resident
                # detections in the same frame.
                if requested_model_query:
                    queried = [
                        candidate
                        for candidate in ray_candidates
                        if candidate.get("source", "").startswith("yoloe")
                    ]
                    ray_candidates = queried
                elif requested_target_class:
                    ray_candidates = [
                        candidate
                        for candidate in ray_candidates
                        if str(candidate.get("class") or "").lower()
                        == requested_target_class
                    ]
                hit_candidates: list[dict[str, Any]] = []
                for candidate in ray_candidates:
                    hit = ray_target_intersection(
                        pointing_ray,
                        candidate,
                        (frame_w, frame_h),
                    )
                    if hit is None:
                        candidate["ray_hit"] = False
                        candidate.pop("ray_hit_source", None)
                        candidate.pop("ray_hit_distance_norm", None)
                        continue
                    ray_score, mask_hit = modular_ray_mask_weighted_score(
                        pointing_ray,
                        candidate,
                        (frame_w, frame_h),
                    )
                    candidate["ray_score"] = ray_score
                    candidate["ray_hit"] = True
                    candidate["ray_hit_source"] = hit["source"]
                    candidate["ray_hit_distance_norm"] = hit["distance_norm"]
                    if mask_hit is not None:
                        candidate["ray_mask_hit"] = mask_hit
                    hit_candidates.append(candidate)
                if hit_candidates:
                    hit_candidates.sort(
                        key=lambda item: (
                            float(item.get("ray_score", 0.0)),
                            float(item.get("stable_confidence", item.get("confidence", 0.0))),
                        ),
                        reverse=True,
                    )
                    ranked_pointing = [
                        (
                            candidate.get("track_id"),
                            float(candidate.get("ray_score", 0.0)),
                        )
                        for candidate in hit_candidates
                    ]
                    if pointing_confirmation.update_ranked(ranked_pointing):
                        pointing_candidate = next(
                            (
                                candidate
                                for candidate in hit_candidates
                                if candidate.get("track_id")
                                == pointing_confirmation.candidate_id
                            ),
                            None,
                        )
                else:
                    pointing_confirmation.reset("no_candidate")
            else:
                pointing_confirmation.reset(
                    "waiting_for_point" if pointing_mode else "idle"
                )

            pointing_ray = (
                clip_pointing_ray(
                    pointing_ray,
                    pointing_candidate,
                    (frame_w, frame_h),
                )
                if pointing_candidate is not None
                else pointing_ray
            )

            selection_detections = current_detections
            selection_open_candidate = open_candidate
            if reference == "held_by_hand":
                # A held-object command must not let a same-class object on the
                # table win merely because its detector confidence is higher.
                if held_reference_waiting:
                    # Do not let TargetSelector's normal hold/reassociation
                    # policy emit a stale scene target while the hand reference
                    # is unavailable.
                    selection_detections = []
                    selection_open_candidate = None
                    target_selector.reset()
                else:
                    selection_detections = held_reference_candidates(current_detections,
                        hand_references=hand_references, minimum_score=held_reference_min_score,
                        frame_size=(frame_w, frame_h))
                    selection_open_candidate = next((item for item in selection_detections
                        if open_candidate is not None and item.get("track_id") == open_candidate.get("track_id")), None)
                    if target_selector.active_track_id is not None and not any(
                        item.get("track_id") == target_selector.active_track_id for item in selection_detections
                    ):
                        target_selector.reset()
                if pointing_candidate is not None:
                    pointing_candidate = next((item for item in selection_detections
                        if item.get("track_id") == pointing_candidate.get("track_id")), None)
                    if pointing_candidate is None:
                        pointing_confirmation.reset("no_held_candidate")
            elif identification_track_id is not None:
                selection_detections = [
                    candidate
                    for candidate in current_detections
                    if str(candidate.get("track_id")) == str(identification_track_id)
                ]

            identification_payload: dict[str, Any] | None = None
            identification_activated = False
            if identification_requested:
                reference_resolution = resolve_reference_candidate(
                    reference,
                    current_detections,
                    hand_references=hand_references,
                    minimum_held_score=(
                        held_reference_min_score
                        if reference == "held_by_hand"
                        else 0.0
                    ),
                    current_track_id=identification_track_id
                    or target_selector.active_track_id,
                    pointing_candidate=pointing_candidate,
                    frame_size=(frame_w, frame_h),
                )
                identification_payload = reference_resolution.to_dict()
                candidate = reference_resolution.candidate
                if candidate is not None and reference_resolution.state == "resolved":
                    identification_track_id = candidate.get("track_id")
                    roi = candidate_roi_norm(candidate, (frame_w, frame_h))
                    crop = None
                    if roi is not None:
                        rx1, ry1, rx2, ry2 = roi
                        x1 = int(round(rx1 * max(1, frame_w - 1)))
                        y1 = int(round(ry1 * max(1, frame_h - 1)))
                        x2 = int(round(rx2 * max(1, frame_w - 1)))
                        y2 = int(round(ry2 * max(1, frame_h - 1)))
                        x1, x2 = sorted((max(0, min(frame_w, x1)), max(0, min(frame_w, x2))))
                        y1, y2 = sorted((max(0, min(frame_h, y1)), max(0, min(frame_h, y2))))
                        if x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2].copy()
                    if crop is None or crop.size == 0:
                        identification_payload.update(
                            {
                                "state": "unknown",
                                "reason": "reference_roi_empty",
                            }
                        )
                        crop = None
                    if crop is None:
                        candidate = None
                if candidate is not None and reference_resolution.state == "resolved":
                    request = IdentificationRequest(
                        request_id=str(active_request_id or f"identify_{camera_id}"),
                        frame_id=frame_index,
                        track_id=candidate.get("track_id"),
                        object_uid=f"{camera_id}:{candidate.get('track_id')}",
                        command_epoch=identification_epoch,
                        expires_at_ms=int(time.time() * 1000) + 2_000,
                        image=crop,
                        query=category_hint or "",
                    )
                    result = object_identifier.submit(request)
                    if result is None:
                        result = object_identifier.poll(now_ms=int(time.time() * 1000))
                    if result is not None:
                        result_is_current = object_identifier.accept_result(
                            result,
                            current_epoch=identification_epoch,
                            current_request_id=str(active_request_id or f"identify_{camera_id}"),
                            current_track_id=identification_track_id,
                            current_object_uid=(
                                f"{camera_id}:{identification_track_id}"
                                if identification_track_id is not None
                                else None
                            ),
                            now_ms=int(time.time() * 1000),
                        )
                        if result_is_current:
                            identification_payload.update(result.to_dict())
                        else:
                            identification_payload.update(
                                {
                                    "state": "unknown",
                                    "reason": "stale_result_rejected",
                                    "request_id": result.request_id,
                                    "frame_id": result.frame_id,
                                    "track_id": result.track_id,
                                    "object_uid": result.object_uid,
                                    "command_epoch": result.command_epoch,
                                    "expires_at_ms": result.expires_at_ms,
                                }
                            )
                        if (
                            result_is_current
                            and result.state == "identified"
                            and command_state.activate_identified_label(result.label)
                        ):
                            identification_payload["next_action"] = "track_confirmed_label"
                            identification_activated = True
                            identification_requested = False
                            requested_query = command_state.requested_query
                            requested_model_query = command_state.requested_model_query
                            category_hint = command_state.category_hint
                            open_vocab_manager.set_query(requested_model_query)
                            confirmed_identification_payload = dict(identification_payload)
                            # Keep this frame evidence-only.  The next frame
                            # starts the ordinary YOLOE query with the same
                            # request/reference instead of selecting a box
                            # from the semantic backend directly.

            selection = target_selector.select(
                current_detections=selection_detections,
                track_cache=track_cache,
                frame_size=(frame_w, frame_h),
                now=now,
                minimum_area=minimum_area,
                requested_target_class=requested_target_class,
                requested_model_query=requested_model_query,
                pointing_mode=pointing_mode,
                auto_motion_enabled=auto_motion_enabled,
                open_candidate=selection_open_candidate,
                pointing_candidate=pointing_candidate,
            )
            target = selection.target
            if pointing_mode and pointing_candidate is None:
                # A previously confirmed object must not survive a new
                # ambiguous/missing ray association for the same command.
                target = None
                target_selector.reset()
                selection.diagnostics.update(
                    {
                        "state": pointing_confirmation.status,
                        "reason": "pointing_target_not_confirmed",
                    }
                )
            if held_reference_waiting:
                selection.diagnostics.update(
                    {
                        "state": "waiting_for_hand",
                        "reason": "hand_reference_missing",
                        "reference": "held_by_hand",
                    }
                )
            # An identification request is evidence-gathering only.  The
            # attention arbiter may execute it after a later semantic result
            # carries ``identification.state=identified``; a raw YOLO box is
            # never an answer to the question.
            if identification_requested or identification_activated:
                target = None
            for log_message in selection.log_messages:
                print(log_message)
            active_track_id = target_selector.active_track_id
            active_target_source = target_selector.active_target_source

            # Gesture and object perception are parallel signals.  Suppressing
            # the gesture whenever an object exists would make ray-to-object
            # fusion impossible, so both are emitted in the same frame.
            # An upright index is a pointing ray only when ASR explicitly
            # requested a pointing reference.  ``auto_enable`` remains an
            # optional candidate-association aid and must not steal the
            # independent CROSS_EYES command.
            gesture_suppressed_by_pointing = bool(
                should_suppress_gesture_command(
                    pointing_mode,
                    single_finger_detector.active,
                )
            )
            gesture_step = gesture_lifecycle.step(
                now=now,
                gesture_updated=gesture_updated,
                detector_active=single_finger_detector.command_active,
                detector_valid=single_finger_detector.held_pose,
                active_finger=single_finger_detector.active_finger,
                suppressed_by_pointing=gesture_suppressed_by_pointing,
                held_pose=single_finger_detector.held_pose,
                neutral_detected=not single_finger_detector.held_pose,
            )
            if gesture_step.due:
                if gesture_step.state == "stop":
                    print(
                        "[GESTURE_COMMAND] "
                        + json.dumps(
                            {
                                "command": single_finger_detector.command,
                                "state": "stop",
                                "finger": gesture_step.finger,
                                "reason": gesture_step.stop_reason,
                            },
                            ensure_ascii=True,
                        )
                    )
                else:
                    print(
                        "[GESTURE_COMMAND] "
                        + json.dumps(
                            {
                                "command": single_finger_detector.command,
                                "state": gesture_step.state,
                                "finger": gesture_step.finger,
                                "score": single_finger_detector.active_score,
                            },
                            ensure_ascii=True,
                        )
                    )

            avoidance_event, avoidance_candidate, avoidance_bbox = (
                build_avoidance_event(
                    display_detections,
                    frame_w,
                    frame_h,
                    avoidance_excluded_classes,
                    avoidance_area_ratio_threshold,
                )
            )
            # Headless mode keeps the published data identical but skips all
            # preview-only drawing work on the inference host.
            if preview.enabled:
                debug_renderer.render(
                    frame,
                    detections=display_detections,
                    target=target,
                    active_track_id=active_track_id,
                    avoidance_candidate=avoidance_candidate,
                    avoidance_bbox=avoidance_bbox,
                    gesture=current_gesture,
                    pointing_ray=pointing_ray,
                    gesture_name=gesture_name,
                    gesture_score=gesture_score,
                    action=action,
                )
            gesture_event = build_gesture_event(
                current_gesture,
                gesture_name=gesture_name,
                gesture_score=gesture_score,
                command=single_finger_detector.command,
                detector_active=single_finger_detector.command_active,
                detector_finger=single_finger_detector.active_finger,
                lifecycle_step=gesture_step,
                suppressed_by_pointing=gesture_suppressed_by_pointing,
                pointing_pose_valid=index_pointing_active,
                pointing_ray=pointing_ray,
                frame_size=(frame_w, frame_h),
            )

            if gesture_step.due:
                gesture_perception = build_gesture_perception(
                    camera_id,
                    frame_index,
                    current_gesture,
                    gesture_event,
                    single_finger_detector.command,
                    single_finger_detector.active_score,
                    gesture_command_request_id,
                )
                publisher.publish_perception(gesture_perception, reliable=True)

            pointing_event = build_pointing_event(
                requested=pointing_mode,
                requested_query=requested_query,
                requested_target_class=requested_target_class,
                requested_model_query=requested_model_query,
                confirm_frames=pointing_confirmation.confirm_frames,
                required_frames=pointing_confirmation.required_frames,
                pose_valid=index_pointing_active,
                ray=pointing_ray,
                candidate=pointing_candidate,
            )
            pointing_event.update(
                {
                    "state": pointing_confirmation.status,
                    "min_ray_score": pointing_confirmation.min_score,
                    "min_score_margin": pointing_confirmation.min_score_margin,
                    "score_margin": (
                        round(ranked_pointing[0][1] - ranked_pointing[1][1], 4)
                        if len(ranked_pointing) > 1
                        else None
                    ),
                    "candidates": [
                        {
                            "track_id": candidate_id,
                            "ray_score": round(score, 4),
                            "hit": True,
                        }
                        for candidate_id, score in ranked_pointing[:5]
                    ],
                }
            )

            rich_tracks: list[dict[str, Any]] = []
            for candidate in current_detections:
                if candidate.get("track_id") is None:
                    continue
                track_payload = build_candidate_track_payload(
                    candidate,
                    frame_w,
                    frame_h,
                )
                if candidate.get("raw_class") is not None:
                    track_payload["raw_label"] = candidate["raw_class"]
                if candidate.get("query_label") is not None:
                    track_payload["query_label"] = candidate["query_label"]
                if candidate.get("grounded_label") is not None:
                    track_payload["grounded_label"] = candidate["grounded_label"]
                rich_tracks.append(track_payload)

            if target is not None:
                current_center = target["center"]
                offset = modular_normalized_offset(
                    current_center,
                    target_selector.previous_center,
                    (frame_w, frame_h),
                )

                target_track = build_target_track_payload(
                    target,
                    frame_w,
                    frame_h,
                    request_id=active_request_id,
                    requested_query=requested_query,
                    requested_target_class=requested_target_class,
                    requested_model_query=requested_model_query,
                    pointing_mode=pointing_mode,
                    pointing_candidate=pointing_candidate,
                )
                if target.get("raw_class") is not None:
                    target_track["raw_label"] = target["raw_class"]
                if target.get("query_label") is not None:
                    target_track["query_label"] = target["query_label"]
                if target.get("grounded_label") is not None:
                    target_track["grounded_label"] = target["grounded_label"]
                if confirmed_identification_payload is not None:
                    target_track["identification"] = dict(
                        confirmed_identification_payload
                    )
                    target_track["identification_reference_confirmed"] = True
                if (
                    target_track.get("pointing_confirmed")
                    and isinstance((pointing_ray or {}).get("end_norm"), dict)
                ):
                    target_track["pointing_endpoint_norm"] = dict(
                        pointing_ray["end_norm"]
                    )
                if reference == "held_by_hand":
                    target_track["held_reference_confirmed"] = bool(held_reference_candidates(
                        [target], hand_references=hand_references,
                        minimum_score=held_reference_min_score, frame_size=(frame_w, frame_h)))
                perception = build_object_perception_event(
                    camera_id=camera_id,
                    frame_id=frame_index,
                    tracks=rich_tracks,
                    target=target_track,
                    state="tracking" if target.get("fresh", True) else "hold",
                    query=requested_query or requested_target_class,
                    model_prompt=requested_model_query or requested_target_class,
                    gesture=gesture_event,
                    pointing=pointing_event,
                    avoidance=avoidance_event,
                    identification=identification_payload or confirmed_identification_payload,
                    reference=reference,
                    captured_at_ms=frame_received_at_ms,
                    ttl_ms=perception_ttl_ms,
                )
                perception["selection"] = selection.diagnostics
                perception["resident_fallback"] = fallback_diagnostics
                if requested_model_query:
                    perception["open_vocab"] = open_vocab_manager.last_diagnostics
                publisher.publish_perception(perception)

                if now - last_log_time >= log_interval:
                    output_payload = {
                        "state": "tracking" if target.get("fresh", True) else "hold",
                        "mode": command_state.mode,
                        "source": active_target_source,
                        "requested_class": requested_target_class,
                        "query": requested_query,
                        "model_prompt": requested_model_query,
                        "match_score": target_track["match_score"],
                        "ray_score": target_track["ray_score"],
                        "class": target["class"],
                        "raw_class": target.get("raw_class", target["class"]),
                        "track_id": target.get("track_id"),
                        "x": current_center[0],
                        "y": current_center[1],
                        "normalized_x": round(current_center[0] / max(frame_w, 1), 4),
                        "normalized_y": round(current_center[1] / max(frame_h, 1), 4),
                        "confidence": round(
                            float(target.get("stable_confidence", target["confidence"])),
                            4,
                        ),
                        "raw_confidence": round(float(target["confidence"]), 4),
                        "offset": round(offset, 4),
                        "motion_offset": round(float(target.get("motion_offset", 0.0)), 4),
                    }
                    print(f"[OBJECT] {json.dumps(output_payload, ensure_ascii=True)}")
                    last_log_time = now
                target_selector.record_output(target)
            else:
                target_selector.record_output(None)
                ambiguous = (
                    selection.diagnostics.get("state") == "ambiguous"
                    or pointing_confirmation.status == "ambiguous"
                    or (
                        requested_model_query
                        and open_vocab_manager.last_diagnostics.get("state")
                        == "ambiguous"
                    )
                )
                perception = build_object_perception_event(
                    camera_id=camera_id,
                    frame_id=frame_index,
                    tracks=rich_tracks,
                    target=None,
                    state=(
                        str(identification_payload.get("state"))
                        if identification_requested
                        and identification_payload is not None
                        and str(identification_payload.get("state"))
                        in {"ambiguous", "unknown"}
                        else (
                            "ambiguous"
                            if ambiguous
                            else (
                                "locating"
                                if requested_target_class or requested_model_query
                                else ("waiting_for_point" if pointing_mode else "idle")
                            )
                        )
                    ),
                    query=requested_query or requested_target_class,
                    model_prompt=requested_model_query or requested_target_class,
                    gesture=gesture_event,
                    pointing=pointing_event,
                    avoidance=avoidance_event,
                    identification=identification_payload or confirmed_identification_payload,
                    reference=reference,
                    captured_at_ms=frame_received_at_ms,
                    ttl_ms=perception_ttl_ms,
                    model_error=open_vocab_manager.last_error if requested_model_query else None,
                )
                perception["selection"] = selection.diagnostics
                perception["resident_fallback"] = fallback_diagnostics
                if requested_model_query:
                    perception["open_vocab"] = open_vocab_manager.last_diagnostics
                publisher.publish_perception(perception)
                if now - last_log_time >= log_interval:
                    last_log_time = now

            key = preview.show(frame)
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        capture.release()
        command_subscriber.close()
        publisher.close()
        object_identifier.close()
        if gesture_engine is not None:
            gesture_engine.close()
        preview.close()


if __name__ == "__main__":
    main()
