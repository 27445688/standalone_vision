"""One preview owner for all unified vision overlays."""

from __future__ import annotations

from typing import Any, Mapping

from face_runtime.main import draw_text
from gesture_runtime.fusion import render_hand_debug


def _bbox(value: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if isinstance(value, Mapping):
        values = (value.get("x1"), value.get("y1"), value.get("x2"), value.get("y2"))
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        values = value[:4]
    else:
        return None
    try:
        x1, y1, x2, y2 = [float(item) for item in values]
    except (TypeError, ValueError):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    return (
        max(0, min(width - 1, int(round(min(x1, x2))))),
        max(0, min(height - 1, int(round(min(y1, y2))))),
        max(0, min(width - 1, int(round(max(x1, x2))))),
        max(0, min(height - 1, int(round(max(y1, y2))))),
    )


class UnifiedRenderer:
    def __init__(self, cv2_module: Any, *, show_gesture_label: bool = True) -> None:
        self.cv2 = cv2_module
        self.show_gesture_label = bool(show_gesture_label)

    def render(
        self,
        frame: Any,
        *,
        stream_fps: float | None = None,
        coordinate_latency_ms: Mapping[str, Any] | None = None,
        face_tracks: list[dict[str, Any]],
        selected_face_track_id: Any = None,
        selected_face_expression: str | None = None,
        object_tracks: list[dict[str, Any]],
        selected_object_track_id: Any = None,
        entities: list[dict[str, Any]],
        gesture: Any,
        face_registration: Mapping[str, Any] | None = None,
    ) -> Any:
        height, width = frame.shape[:2]
        entity_by_person = {
            str(item.get("person_track_id")): item for item in entities
        }

        if stream_fps is not None or coordinate_latency_ms is not None:
            metrics = coordinate_latency_ms or {}

            def metric_text(value: Any, suffix: str = "") -> str:
                if value is None or isinstance(value, bool):
                    return "--"
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    return "--"
                if number < 0:
                    return "--"
                return f"{number:.1f}{suffix}"

            frame = draw_text(
                frame,
                f"Stream FPS: {metric_text(stream_fps)}",
                (10, 24),
                (255, 255, 255),
                18,
            )
            frame = draw_text(
                frame,
                f"Face Latency: {metric_text(metrics.get('face'), ' ms')}",
                (10, 48),
                (255, 255, 255),
                18,
            )
            frame = draw_text(
                frame,
                f"Object Latency: {metric_text(metrics.get('object'), ' ms')}",
                (10, 72),
                (255, 255, 255),
                18,
            )

        def object_is_sending(track: Mapping[str, Any]) -> bool:
            return (selected_object_track_id is not None
                    and track.get("track_id") is not None
                    and track.get("fresh") is not False
                    and str(track.get("track_id")) == str(selected_object_track_id))

        # Draw every detection. Render the sending target last so an ordinary
        # overlapping box cannot paint over its purple outline.
        for track in sorted(object_tracks, key=object_is_sending):
            box = _bbox(track.get("bbox_norm"), width, height)
            if box is None:
                continue
            label = str(track.get("label") or "object")
            is_person = label.lower() == "person"
            is_sending = object_is_sending(track)
            color = (
                (255, 0, 255)
                if is_sending
                else ((255, 130, 40) if is_person else (40, 220, 80))
            )
            self.cv2.rectangle(
                frame,
                box[:2],
                box[2:],
                color,
                4 if is_sending else (3 if is_person else 2),
            )
            entity = entity_by_person.get(str(track.get("track_id")))
            name = str((entity or {}).get("name") or "").strip()
            state = str((entity or {}).get("identity_state") or "unknown")
            id_text = f" id={track['track_id']}" if track.get("track_id") is not None else ""
            caption = (
                f"SENDING object id={track.get('track_id')} {label}"
                if is_sending
                else (
                    f"person{id_text} {name or state}"
                    if is_person
                    else f"{label}{id_text}"
                )
            )
            frame = draw_text(frame, caption, (box[0], max(22, box[1] - 8)), color, 20)
        for track in face_tracks:
            box = _bbox(track.get("bbox_norm"), width, height)
            if box is None:
                continue
            is_sending = (
                selected_face_track_id is not None
                and str(track.get("track_id")) == str(selected_face_track_id)
            )
            color = (255, 0, 255) if is_sending else (0, 220, 255)
            self.cv2.rectangle(
                frame,
                box[:2],
                box[2:],
                color,
                4 if is_sending else 2,
            )
            name = str(track.get("name") or "unknown")
            expression_text = (
                f" expression={selected_face_expression}"
                if is_sending and selected_face_expression
                else ""
            )
            frame = draw_text(
                frame,
                (
                    f"SENDING face id={track.get('track_id')} {name}{expression_text}"
                    if is_sending
                    else f"face id={track.get('track_id')} {name}"
                ),
                (box[0], max(22, box[1] - 8)),
                color,
                18,
            )
        if isinstance(face_registration, Mapping):
            registration_name = str(face_registration.get("name") or "").strip()
            saved = int(face_registration.get("saved") or 0)
            target_samples = max(1, int(face_registration.get("target_samples") or 1))
            registration_track_id = face_registration.get("track_id")
            registration_state = str(
                face_registration.get("state") or "progress"
            ).strip().lower()
            registration_prefix = (
                "REGISTERED"
                if registration_state == "completed"
                else (
                    "REGISTER FAILED"
                    if registration_state in {"failed", "cancelled"}
                    else "REGISTERING"
                )
            )
            frame = draw_text(
                frame,
                (
                    f"{registration_prefix} face {registration_name} "
                    f"{saved}/{target_samples} "
                    f"track={registration_track_id if registration_track_id is not None else 'waiting'}"
                ),
                (10, 32),
                (0, 165, 255),
                24,
            )
        visible_hands = [
            hand for hand in getattr(gesture, "hands", []) if hand.detected
        ]
        if visible_hands:
            for hand in visible_hands:
                render_hand_debug(
                    self.cv2,
                    frame,
                    hand.raw,
                    hand.pointing_ray,
                    text=(
                        f"hand={hand.hand_track_id} "
                        f"{hand.raw.get('handedness', 'unknown')} "
                        f"gesture={hand.raw.get('name', 'no_hand')}"
                        if self.show_gesture_label
                        else None
                    ),
                )
        else:
            render_hand_debug(
                self.cv2,
                frame,
                gesture.raw,
                gesture.pointing_ray,
                text=(
                    f"gesture={gesture.raw.get('name', 'no_hand')}"
                    if self.show_gesture_label
                    else None
                ),
            )
        return frame
