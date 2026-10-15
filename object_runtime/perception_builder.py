from __future__ import annotations

import time
from typing import Any

from common.vision_protocol import make_perception_event
from gesture_runtime.fusion import (
    GestureCommandStep,
    finger_tip_norm,
    hand_bbox_norm,
    hand_size_metrics,
)


_MISSING = object()


def bbox_payload(
    bbox: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> dict[str, int | float]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(frame_width, int(x1)))
    y1 = max(0, min(frame_height, int(y1)))
    x2 = max(x1, min(frame_width, int(x2)))
    y2 = max(y1, min(frame_height, int(y2)))
    area = max(0, x2 - x1) * max(0, y2 - y1)
    box_width = max(0, x2 - x1)
    box_height = max(0, y2 - y1)
    frame_area = max(1, frame_width * frame_height)
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "area_ratio": round(area / frame_area, 4),
        "width_ratio": round(box_width / max(1, frame_width), 6),
        "height_ratio": round(box_height / max(1, frame_height), 6),
    }


def candidate_track_payload(
    candidate: dict[str, Any],
    frame_width: int,
    frame_height: int,
    *,
    include_motion_center: bool = False,
) -> dict[str, Any]:
    x1, y1, x2, y2 = candidate["bbox"]
    center_x, center_y = candidate["center"]
    payload = {
        "track_id": candidate.get("track_id"),
        "label": candidate.get("class"),
        "confidence": round(
            float(candidate.get("stable_confidence", candidate.get("confidence", 0.0))),
            4,
        ),
        "source": candidate.get("source", "yolo26"),
        "state": "tracking" if candidate.get("fresh", True) else "hold",
        "fresh": bool(candidate.get("fresh", True)),
        "bbox": bbox_payload(candidate["bbox"], frame_width, frame_height),
        "bbox_norm": [
            round(x1 / max(1, frame_width), 6),
            round(y1 / max(1, frame_height), 6),
            round(x2 / max(1, frame_width), 6),
            round(y2 / max(1, frame_height), 6),
        ],
        "center_norm": {
            "x": round(center_x / max(1, frame_width), 6),
            "y": round(center_y / max(1, frame_height), 6),
        },
        "area_ratio": round(max(0, x2 - x1) * max(0, y2 - y1) / max(1, frame_width * frame_height), 6),
        "width_ratio": round(max(0, x2 - x1) / max(1, frame_width), 6),
        "height_ratio": round(max(0, y2 - y1) / max(1, frame_height), 6),
    }
    payload["error_x_norm"] = round(payload["center_norm"]["x"] - 0.5, 6)
    payload["error_y_norm"] = round(payload["center_norm"]["y"] - 0.5, 6)
    motion_center = candidate.get("motion_center")
    if (include_motion_center and candidate.get("fresh", True) and isinstance(motion_center, (list, tuple))
            and len(motion_center) == 2):
        # Internal measurement in the full analysis frame. Normalization is
        # invariant when main maps the smoothed output bbox to source pixels.
        payload["motion_center_norm"] = {
            "x": round(float(motion_center[0]) / max(1, frame_width), 6),
            "y": round(float(motion_center[1]) / max(1, frame_height), 6),
        }
    for key in (
        "query",
        "query_match_score",
        "ray_score",
        "ray_hit",
        "ray_hit_source",
        "ray_hit_distance_norm",
        "ray_mask_hit",
        "mask_source",
    ):
        if candidate.get(key) is not None:
            payload[key] = candidate[key]
    return payload


def build_gesture_event(
    gesture: dict[str, Any],
    *,
    gesture_name: str,
    gesture_score: float,
    command: str,
    detector_active: bool,
    detector_finger: str | None,
    lifecycle_step: GestureCommandStep,
    suppressed_by_pointing: bool,
    pointing_pose_valid: bool,
    pointing_ray: dict[str, Any] | None,
    frame_size: tuple[int, int],
) -> dict[str, Any]:
    finger = lifecycle_step.finger or detector_finger
    tip_norm = finger_tip_norm(gesture, finger)
    return {
        "detected": bool(gesture.get("landmarks")),
        "state": lifecycle_step.state
        or ("active" if detector_active else "idle"),
        "name": gesture_name,
        "score": round(float(gesture_score), 4),
        "finger": finger,
        "handedness": gesture.get("handedness", "unknown"),
        "handedness_score": gesture.get("handedness_score", 0.0),
        "command": command,
        "actionable": lifecycle_step.actionable,
        "suppressed_by_pointing": bool(suppressed_by_pointing),
        "blocked_until_release": lifecycle_step.blocked_until_release,
        "pointing_pose_valid": bool(pointing_pose_valid),
        "ray": pointing_ray,
        "tip_norm": tip_norm,
        "gesture_instance_id": lifecycle_step.gesture_instance_id,
        "phase_seq": lifecycle_step.phase_seq,
        **hand_size_metrics(gesture.get("landmarks", []), finger, frame_size),
    }


def build_gesture_perception(
    camera_id: str,
    frame_id: int,
    gesture: dict[str, Any],
    gesture_event: dict[str, Any],
    command: str,
    active_score: float,
    request_id: Any,
    *,
    hands: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def hand_payload(
        raw_hand: dict[str, Any],
        event: dict[str, Any],
        score: float,
        hand_track_id: Any,
    ) -> dict[str, Any]:
        bbox_norm = hand_bbox_norm(raw_hand.get("landmarks", []))
        return {
            "track_id": f"hand:{camera_id}:{hand_track_id}",
            "hand_track_id": hand_track_id,
            "label": command,
            "command": command,
            "name": event.get("name"),
            "score": event.get("score"),
            "finger": event.get("finger"),
            "handedness": event.get("handedness", "unknown"),
            "handedness_score": event.get("handedness_score", 0.0),
            "confidence": round(float(score), 4),
            "state": event["state"],
            "detected": bool(event.get("detected")),
            "actionable": bool(event.get("actionable")),
            "pointing_pose_valid": bool(event.get("pointing_pose_valid")),
            "request_id": request_id,
            "gesture_instance_id": event.get("gesture_instance_id"),
            "phase_seq": event.get("phase_seq"),
            "tip_norm": event.get("tip_norm"),
            "ray": event.get("ray"),
            "bbox_norm": bbox_norm,
            "hand_area_ratio": event["hand_area_ratio"],
            "hand_width_ratio": event["hand_width_ratio"],
            "hand_height_ratio": event["hand_height_ratio"],
            "active_finger_length_ratio": event[
                "active_finger_length_ratio"
            ],
        }

    # An explicit empty list means filtering left no observed hands. Only
    # omitted hands uses the legacy primary-hand representation; synthesizing
    # a hand from a control-only stop would require nonexistent size metrics.
    hand_items = hands if hands is not None else [
        {
            "hand_track_id": gesture.get("hand_track_id")
            or gesture.get("handedness", "unknown"),
            "gesture": gesture,
            "event": gesture_event,
            "active_score": active_score,
        }
    ]
    hand_payloads: list[dict[str, Any]] = []
    tracks: list[dict[str, Any]] = []
    for item in hand_items:
        raw_hand = item.get("gesture") if isinstance(item.get("gesture"), dict) else {}
        event = item.get("event") if isinstance(item.get("event"), dict) else {}
        if not event:
            continue
        hand_track_id = item.get("hand_track_id")
        payload = hand_payload(
            raw_hand,
            event,
            float(item.get("active_score") or 0.0),
            hand_track_id,
        )
        hand_payloads.append(payload)
        if payload["state"] != "stop" and payload.get("bbox_norm") is not None:
            tracks.append(payload)

    primary_id = gesture.get("hand_track_id")
    gesture_target = next(
        (
            item
            for item in tracks
            if str(item.get("hand_track_id")) == str(primary_id)
        ),
        tracks[0] if tracks else None,
    )
    return make_perception_event(
        "gesture",
        camera_id=camera_id,
        frame_id=frame_id,
        tracks=tracks,
        target=gesture_target,
        state=str(gesture_event["state"]),
        source="gesture",
        request_id=request_id,
        gesture=gesture_event,
        hands=hand_payloads,
    )


def build_pointing_event(
    *,
    requested: bool,
    requested_query: str | None,
    requested_target_class: str | None,
    requested_model_query: str | None,
    confirm_frames: int,
    required_frames: int,
    pose_valid: bool,
    ray: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "requested": bool(requested),
        "confirmed": candidate is not None,
        "query": requested_query or requested_target_class,
        "model_prompt": requested_model_query or requested_target_class,
        "confirm_frames": int(confirm_frames),
        "required_frames": int(required_frames),
        "pose_valid": bool(pose_valid),
        "ray": ray,
    }
    if candidate is not None:
        event.update(
            {
                "track_id": candidate.get("track_id"),
                "label": candidate.get("class"),
                "ray_score": candidate.get("ray_score", 0.0),
                "match_score": candidate.get(
                    "query_match_score",
                    candidate.get(
                        "stable_confidence",
                        candidate.get("confidence", 0.0),
                    ),
                ),
            }
        )
    return event


def build_target_track_payload(
    target: dict[str, Any],
    frame_width: int,
    frame_height: int,
    *,
    request_id: Any,
    requested_query: str | None,
    requested_target_class: str | None,
    requested_model_query: str | None,
    pointing_mode: bool,
    pointing_candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = candidate_track_payload(target, frame_width, frame_height)
    payload.update(
        {
            "request_id": request_id,
            "query": requested_query
            or requested_target_class
            or target.get("query"),
            "model_prompt": requested_model_query or requested_target_class,
            "pointing_confirmed": bool(
                pointing_mode
                and pointing_candidate is not None
                and target.get("track_id") == pointing_candidate.get("track_id")
            ),
            "match_score": round(
                float(
                    target.get(
                        "query_match_score",
                        target.get(
                            "stable_confidence",
                            target.get("confidence", 0.0),
                        ),
                    )
                ),
                4,
            ),
            "ray_score": round(float(target.get("ray_score", 0.0)), 4),
            "pointing_hand_track_id": target.get("pointing_hand_track_id"),
            "held_reference_hand_track_id": target.get(
                "held_reference_hand_track_id"
            ),
        }
    )
    return payload


def build_object_perception_event(
    *,
    camera_id: str,
    frame_id: int,
    tracks: list[dict[str, Any]],
    target: dict[str, Any] | None,
    state: str,
    query: str | None,
    model_prompt: str | None,
    gesture: dict[str, Any],
    pointing: dict[str, Any],
    avoidance: dict[str, Any],
    identification: dict[str, Any] | None = None,
    reference: str | None = None,
    captured_at_ms: int | None = None,
    ttl_ms: int = 500,
    model_error: Any = _MISSING,
) -> dict[str, Any]:
    timestamp_ms = int(time.time() * 1000)
    bounded_ttl_ms = max(100, int(ttl_ms))
    observation_timestamp_ms = (
        int(captured_at_ms) if captured_at_ms is not None else timestamp_ms
    )
    extra: dict[str, Any] = {
        "query": query,
        "model_prompt": model_prompt,
        "gesture": gesture,
        "pointing": pointing,
        "avoidance": avoidance,
        "ttl_ms": bounded_ttl_ms,
        # Expiry is anchored to when the algorithm host received the frame,
        # not to publication after inference.  A slow CPU result may therefore
        # arrive already expired instead of driving an embedded controller.
        "expires_at_ms": observation_timestamp_ms + bounded_ttl_ms,
    }
    if identification is not None:
        extra["identification"] = dict(identification)
    if reference is not None:
        extra["reference"] = str(reference)
    if captured_at_ms is not None:
        extra["captured_at_ms"] = int(captured_at_ms)
    if model_error is not _MISSING:
        extra["model_error"] = model_error
    return make_perception_event(
        "object",
        camera_id=camera_id,
        frame_id=frame_id,
        tracks=tracks,
        target=target,
        state=state,
        source="object",
        timestamp_ms=timestamp_ms,
        **extra,
    )


def build_avoidance_event(
    detections: list[dict[str, Any]],
    frame_width: int,
    frame_height: int,
    excluded_classes: set[str],
    area_ratio_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    avoidance_detections = [
        candidate
        for candidate in detections
        if str(candidate.get("class") or "").strip().lower()
        not in excluded_classes
    ]
    largest_seen_bbox = None
    largest_candidate = None
    largest_bbox = None
    if avoidance_detections:
        candidate_boxes = [
            (
                candidate,
                bbox_payload(candidate["bbox"], frame_width, frame_height),
            )
            for candidate in avoidance_detections
        ]
        candidate, bbox = max(
            candidate_boxes,
            key=lambda item: float(item[1]["area_ratio"]),
        )
        largest_seen_bbox = bbox
        if float(bbox["area_ratio"]) >= area_ratio_threshold:
            largest_candidate = candidate
            largest_bbox = bbox

    event: dict[str, Any] = {
        "detected": largest_candidate is not None,
        "current_area_ratio": float(largest_seen_bbox["area_ratio"]) if largest_seen_bbox is not None else 0.0,
        "threshold": area_ratio_threshold,
    }
    if largest_candidate is not None and largest_bbox is not None:
        event.update(
            {
                "class": largest_candidate["class"],
                "center": {
                    "x": largest_candidate["center"][0],
                    "y": largest_candidate["center"][1],
                },
                "bbox": largest_bbox,
            }
        )
    return event, largest_candidate, largest_bbox
