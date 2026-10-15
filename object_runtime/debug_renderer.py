from __future__ import annotations

from typing import Any

from gesture_runtime.fusion import (
    FINGERTIP_INDICES,
    HAND_CONNECTIONS,
    ray_frame_endpoint_px,
)


class ObjectDebugRenderer:
    """Draw object, hand skeleton, fingertips, and pointing diagnostics."""

    def __init__(self, cv2_module: Any) -> None:
        self.cv2 = cv2_module

    def render(
        self,
        frame: Any,
        *,
        detections: list[dict[str, Any]],
        target: dict[str, Any] | None,
        active_track_id: int | None,
        avoidance_candidate: dict[str, Any] | None,
        avoidance_bbox: dict[str, Any] | None,
        gesture: dict[str, Any],
        pointing_ray: dict[str, Any] | None,
        gesture_name: str,
        gesture_score: float,
        action: str,
    ) -> None:
        frame_h, frame_w = frame.shape[:2]
        for candidate in detections:
            x1, y1, x2, y2 = candidate["bbox"]
            selected = (
                target is not None
                and active_track_id is not None
                and candidate.get("track_id") == active_track_id
                and candidate.get("class") == target.get("class")
            )
            fresh = bool(candidate.get("fresh", True))
            is_avoidance = candidate is avoidance_candidate
            color = (
                (0, 0, 255)
                if is_avoidance
                else (
                    (0, 255, 255)
                    if selected
                    else ((40, 180, 40) if fresh else (120, 120, 120))
                )
            )
            self.cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                3 if is_avoidance else 2,
            )
            track_text = (
                f" ID:{candidate['track_id']}"
                if candidate.get("track_id") is not None
                else ""
            )
            state_text = "" if fresh else " HOLD"
            pointing_text = (
                " POINT"
                if pointing_ray is not None
                and pointing_ray.get("terminated") is True
                and pointing_ray.get("hit_track_id") == candidate.get("track_id")
                else ""
            )
            raw_class = str(candidate.get("raw_class") or candidate["class"])
            raw_text = f" raw:{raw_class}" if raw_class != candidate["class"] else ""
            danger_text = (
                f" DANGER:{float(avoidance_bbox['area_ratio']):.0%}"
                if is_avoidance and avoidance_bbox is not None
                else ""
            )
            self.cv2.putText(
                frame,
                f"{candidate['class']} "
                f"{float(candidate.get('stable_confidence', candidate['confidence'])):.2f}"
                f"{track_text} "
                f"M:{float(candidate.get('motion_offset', 0.0)):.3f}"
                f"{raw_text}{state_text}{pointing_text}{danger_text}",
                (x1, max(24, y1 - 8)),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        target_is_current_detection = (
            target is not None
            and any(
                candidate.get("track_id") == target.get("track_id")
                and candidate.get("class") == target.get("class")
                for candidate in detections
            )
        )
        if target is not None and not target_is_current_detection:
            x1, y1, x2, y2 = target["bbox"]
            self.cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            self.cv2.putText(
                frame,
                f"{target['class']} ID:{target.get('track_id')} HOLD",
                (x1, max(24, y1 - 8)),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        hand_landmarks = gesture.get("landmarks", [])
        if len(hand_landmarks) == 21:
            hand_points = [
                (
                    int(float(item["x"]) * max(1, frame_w - 1)),
                    int(float(item["y"]) * max(1, frame_h - 1)),
                )
                for item in hand_landmarks
            ]
            for start_index, end_index in HAND_CONNECTIONS:
                self.cv2.line(
                    frame,
                    hand_points[start_index],
                    hand_points[end_index],
                    (255, 170, 30),
                    2,
                )
            for point in hand_points:
                self.cv2.circle(frame, point, 3, (255, 255, 255), -1)

        if pointing_ray is not None:
            ray_origin = (
                int(pointing_ray["tip_px"]["x"]),
                int(pointing_ray["tip_px"]["y"]),
            )
            ray_end = (
                (
                    int(pointing_ray["end_px"]["x"]),
                    int(pointing_ray["end_px"]["y"]),
                )
                if isinstance(pointing_ray.get("end_px"), dict)
                else ray_frame_endpoint_px(pointing_ray, (frame_w, frame_h))
            )
            self.cv2.line(frame, ray_origin, ray_end, (255, 0, 255), 2)

        fingertip_labels = {
            name: name[0].upper() for _index, name in FINGERTIP_INDICES
        }
        for fingertip in gesture.get("fingertips", []):
            point = (int(fingertip["x"]), int(fingertip["y"]))
            fingertip_name = str(fingertip["name"])
            self.cv2.circle(frame, point, 5, (0, 0, 255), -1)
            self.cv2.putText(
                frame,
                fingertip_labels.get(fingertip_name, fingertip_name[:1].upper()),
                (point[0] + 6, point[1] - 6),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

        self.cv2.putText(
            frame,
            f"gesture={gesture_name} score={gesture_score:.2f} action={action or '-'}",
            (10, 26),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        if target is not None:
            self.cv2.circle(frame, target["center"], 5, (0, 255, 255), -1)
