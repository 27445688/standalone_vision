from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


def normalized_offset(
    current: tuple[int, int],
    previous: Optional[tuple[int, int]],
    frame_size: tuple[int, int],
) -> float:
    if previous is None:
        return 0.0
    width, height = frame_size
    dx = (current[0] - previous[0]) / max(width, 1)
    dy = (current[1] - previous[1]) / max(height, 1)
    return math.hypot(dx, dy)


def bbox_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection_width = max(0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def candidate_score(candidate: dict[str, Any], previous: Optional[dict[str, Any]]) -> float:
    stable_confidence = float(candidate.get("stable_confidence", candidate["confidence"]))
    held_reference_score = candidate.get("held_reference_score")
    if held_reference_score is not None:
        # For a held-object command, contact geometry is the identity signal.
        # Confidence is only a small tie-breaker; area must not outweigh the
        # hand relation for a large nearby scene object.
        score = float(held_reference_score) + stable_confidence * 0.05
    else:
        score = stable_confidence
        score += math.sqrt(max(1, candidate["area"])) * 0.0005
    if previous and candidate["class"] == previous["class"]:
        score += 0.35
        px, py = previous["center"]
        cx, cy = candidate["center"]
        score -= math.hypot(cx - px, cy - py) * 0.001
    return score


def stabilize_class(
    raw_class: str,
    confidence: float,
    previous: Optional[dict[str, Any]],
    window_size: int,
    switch_min_frames: int,
    switch_weight_ratio: float,
) -> tuple[str, float, list[dict[str, Any]]]:
    history = list(previous.get("class_history", []) if previous else [])
    history.append({"class": raw_class, "confidence": confidence})
    history = history[-max(1, window_size):]

    counts: collections.Counter[str] = collections.Counter()
    weights: collections.Counter[str] = collections.Counter()
    for item in history:
        name = str(item["class"])
        counts[name] += 1
        weights[name] += max(0.05, float(item.get("confidence", 0.0)))

    previous_stable = str(previous.get("class")) if previous else raw_class
    best_class = max(
        weights,
        key=lambda name: (weights[name], counts[name], name == previous_stable),
    )
    if best_class == previous_stable:
        stable_class = previous_stable
    else:
        previous_weight = float(weights.get(previous_stable, 0.0))
        enough_frames = counts[best_class] >= max(1, switch_min_frames)
        enough_weight = float(weights[best_class]) >= max(
            0.05,
            previous_weight * max(1.0, switch_weight_ratio),
        )
        stable_class = best_class if enough_frames and enough_weight else previous_stable

    stable_scores = [
        float(item.get("confidence", 0.0))
        for item in history
        if item["class"] == stable_class
    ]
    stable_confidence = sum(stable_scores) / max(1, len(stable_scores))
    return stable_class, stable_confidence, history


def select_named_target(
    candidates: list[dict[str, Any]],
    previous: Optional[dict[str, Any]],
    target_class: str,
    minimum_confidence: float,
    minimum_area: float,
) -> Optional[dict[str, Any]]:
    candidates = [
        candidate
        for candidate in candidates
        if candidate["class"] == target_class
        and candidate.get("track_id") is not None
        and candidate.get("fresh", True)
        and float(candidate.get("stable_confidence", 0.0)) >= minimum_confidence
        and float(candidate.get("area", 0.0)) >= minimum_area
    ]
    if not candidates:
        return None
    if previous and previous.get("track_id") is not None:
        same_track = next(
            (
                candidate
                for candidate in candidates
                if candidate.get("track_id") == previous.get("track_id")
            ),
            None,
        )
        if same_track is not None:
            return same_track
    return max(candidates, key=lambda candidate: candidate_score(candidate, previous))


def select_moving_target(
    candidates: list[dict[str, Any]],
    excluded_classes: set[str],
    motion_threshold: float,
    minimum_confidence: float,
    minimum_area: float,
) -> Optional[dict[str, Any]]:
    moving = [
        candidate
        for candidate in candidates
        if candidate["class"] not in excluded_classes
        and candidate.get("track_id") is not None
        and candidate.get("fresh", True)
        and float(candidate.get("motion_offset", 0.0)) >= motion_threshold
        and float(candidate.get("stable_confidence", 0.0)) >= minimum_confidence
        and float(candidate.get("area", 0.0)) >= minimum_area
    ]
    if not moving:
        return None
    return max(
        moving,
        key=lambda candidate: (
            float(candidate.get("motion_offset", 0.0)),
            float(candidate.get("stable_confidence", 0.0)),
        ),
    )


def find_track(
    candidates: list[dict[str, Any]],
    track_id: Optional[int],
) -> Optional[dict[str, Any]]:
    if track_id is None:
        return None
    return next(
        (candidate for candidate in candidates if candidate.get("track_id") == track_id),
        None,
    )


def reassociate_target(
    detections: list[dict[str, Any]],
    previous: Optional[dict[str, Any]],
    frame_size: tuple[int, int],
    max_distance_norm: float,
    minimum_iou: float,
    expected_class: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    ranked = rank_reassociation_candidates(
        detections,
        previous,
        frame_size,
        max_distance_norm,
        minimum_iou,
        expected_class,
    )
    return ranked[0][0] if ranked else None


def rank_reassociation_candidates(
    detections: list[dict[str, Any]],
    previous: Optional[dict[str, Any]],
    frame_size: tuple[int, int],
    max_distance_norm: float,
    minimum_iou: float,
    expected_class: Optional[str] = None,
) -> list[tuple[dict[str, Any], float]]:
    if previous is None:
        return []

    frame_w, frame_h = frame_size
    frame_diagonal = max(1.0, math.hypot(frame_w, frame_h))
    previous_center = previous["center"]
    ranked: list[tuple[dict[str, Any], float]] = []
    target_class = expected_class or str(previous["class"])
    for candidate in detections:
        if candidate["class"] != target_class:
            continue
        distance_norm = math.hypot(
            candidate["center"][0] - previous_center[0],
            candidate["center"][1] - previous_center[1],
        ) / frame_diagonal
        overlap = bbox_iou(candidate["bbox"], previous["bbox"])
        if distance_norm > max_distance_norm and overlap < minimum_iou:
            continue
        score = (
            overlap * 2.0
            + max(0.0, 1.0 - distance_norm / max(max_distance_norm, 0.001))
            + float(candidate.get("stable_confidence", candidate["confidence"])) * 0.25
        )
        ranked.append((candidate, score))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def held_candidate(cached: dict[str, Any]) -> dict[str, Any]:
    held = cached.copy()
    held["fresh"] = False
    return held


def smooth_candidate(
    candidate: dict[str, Any],
    previous: Optional[dict[str, Any]],
    alpha: float,
    *,
    preserve_motion_center: bool = False,
) -> dict[str, Any]:
    # Only Unified requests this internal measurement. Legacy rich payloads
    # must not acquire a new field through identification's candidate copies.
    if preserve_motion_center:
        candidate["motion_center"] = tuple(candidate["center"])
    if previous is None or previous.get("class") != candidate.get("class"):
        return candidate

    alpha = min(1.0, max(0.0, alpha))
    current_bbox = candidate["bbox"]
    previous_bbox = previous["bbox"]
    bbox = tuple(
        int(round(alpha * current + (1.0 - alpha) * old))
        for current, old in zip(current_bbox, previous_bbox)
    )
    x1, y1, x2, y2 = bbox
    candidate["bbox"] = bbox
    candidate["center"] = ((x1 + x2) // 2, (y1 + y2) // 2)
    candidate["area"] = max(1, (x2 - x1) * (y2 - y1))
    return candidate


def coerce_mask_polygon(
    polygon: Any,
    frame_size: tuple[int, int],
) -> list[tuple[float, float]] | None:
    try:
        points = np.asarray(polygon, dtype=np.float64).copy()
    except (OverflowError, TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        return None
    points = points[:, :2]
    if not bool(np.isfinite(points).all()):
        return None
    frame_w, frame_h = frame_size
    points[:, 0] = np.clip(points[:, 0], 0.0, float(max(0, frame_w)))
    points[:, 1] = np.clip(points[:, 1], 0.0, float(max(0, frame_h)))
    area = 0.5 * abs(
        float(
            np.dot(points[:, 0], np.roll(points[:, 1], -1))
            - np.dot(points[:, 1], np.roll(points[:, 0], -1))
        )
    )
    if area <= 1e-3:
        return None
    return [(float(x), float(y)) for x, y in points]


def transform_mask_polygon(
    polygon: Any,
    old_bbox: tuple[int, int, int, int],
    new_bbox: tuple[int, int, int, int],
    frame_size: tuple[int, int],
) -> list[tuple[float, float]] | None:
    points = coerce_mask_polygon(polygon, frame_size)
    if points is None:
        return None
    try:
        old_x1, old_y1, old_x2, old_y2 = (float(value) for value in old_bbox)
        new_x1, new_y1, new_x2, new_y2 = (float(value) for value in new_bbox)
    except (OverflowError, TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in (old_x1, old_y1, old_x2, old_y2, new_x1, new_y1, new_x2, new_y2)
    ):
        return None
    old_width = old_x2 - old_x1
    old_height = old_y2 - old_y1
    new_width = new_x2 - new_x1
    new_height = new_y2 - new_y1
    if min(old_width, old_height, new_width, new_height) <= 0:
        return None
    transformed = [
        (
            new_x1 + (x - old_x1) * new_width / old_width,
            new_y1 + (y - old_y1) * new_height / old_height,
        )
        for x, y in points
    ]
    return coerce_mask_polygon(transformed, frame_size)


def compute_pointing_ray(
    gesture: dict[str, Any],
    frame_size: tuple[int, int],
) -> dict[str, Any] | None:
    landmarks = gesture.get("landmarks", [])
    if len(landmarks) != 21:
        return None
    frame_w, frame_h = frame_size
    try:
        tip = np.array([float(landmarks[8]["x"]), float(landmarks[8]["y"])])
        pip = np.array([float(landmarks[6]["x"]), float(landmarks[6]["y"])])
        mcp = np.array([float(landmarks[5]["x"]), float(landmarks[5]["y"])])
    except (KeyError, TypeError, ValueError):
        return None
    direction = tip - pip
    if float(np.linalg.norm(direction)) < 1e-5:
        direction = tip - mcp
    norm = float(np.linalg.norm(direction))
    if norm < 1e-5:
        return None
    direction = direction / norm
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    return {
        "origin": {"x": round(float(tip[0]), 4), "y": round(float(tip[1]), 4)},
        "direction": {"x": round(float(direction[0]), 4), "y": round(float(direction[1]), 4)},
        "angle_deg": round(angle, 2),
        "tip_px": {
            "x": int(round(float(tip[0]) * max(1, frame_w - 1))),
            "y": int(round(float(tip[1]) * max(1, frame_h - 1))),
        },
    }


def ray_box_score(
    ray: dict[str, Any] | None,
    candidate: dict[str, Any],
    frame_size: tuple[int, int],
) -> float:
    if ray is None:
        return 0.0
    frame_w, frame_h = frame_size
    origin = np.array([float(ray["origin"]["x"]), float(ray["origin"]["y"])])
    direction = np.array([float(ray["direction"]["x"]), float(ray["direction"]["y"])])
    x1, y1, x2, y2 = candidate["bbox"]
    center = np.array(
        [
            ((x1 + x2) * 0.5) / max(1, frame_w),
            ((y1 + y2) * 0.5) / max(1, frame_h),
        ]
    )
    delta = center - origin
    forward = float(np.dot(delta, direction))
    if forward < -0.03:
        return 0.0
    perpendicular = abs(float(delta[0] * direction[1] - delta[1] * direction[0]))
    box_radius = max(
        0.025,
        math.hypot((x2 - x1) / max(1, frame_w), (y2 - y1) / max(1, frame_h)) * 0.55,
    )
    distance_score = math.exp(-perpendicular / box_radius)
    forward_score = min(1.0, max(0.0, forward) / 0.65)
    origin_inside = x1 <= ray["tip_px"]["x"] <= x2 and y1 <= ray["tip_px"]["y"] <= y2
    return round(min(1.0, distance_score * (0.35 + 0.65 * forward_score) + (0.25 if origin_inside else 0.0)), 4)


def ray_intersects_mask_polygon(
    ray: dict[str, Any] | None,
    polygon: list[tuple[float, float]],
    frame_size: tuple[int, int],
) -> bool:
    if ray is None:
        return False
    frame_w, frame_h = frame_size
    try:
        origin = np.array(
            [float(ray["origin"]["x"]), float(ray["origin"]["y"])],
            dtype=np.float64,
        )
        direction = np.array(
            [float(ray["direction"]["x"]), float(ray["direction"]["y"])],
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError):
        return False
    direction_norm = float(np.linalg.norm(direction))
    if not bool(np.isfinite(origin).all()) or not math.isfinite(direction_norm) or direction_norm <= 1e-8:
        return False
    direction /= direction_norm
    points = np.asarray(
        [(x / max(1, frame_w), y / max(1, frame_h)) for x, y in polygon],
        dtype=np.float64,
    )
    if points.ndim != 2 or points.shape[0] < 3 or not bool(np.isfinite(points).all()):
        return False

    contour = points.astype(np.float32).reshape((-1, 1, 2))
    if cv2.pointPolygonTest(contour, (float(origin[0]), float(origin[1])), False) >= 0:
        return True

    def cross_2d(first: np.ndarray, second: np.ndarray) -> float:
        return float(first[0] * second[1] - first[1] * second[0])

    epsilon = 1e-8
    for index, segment_start in enumerate(points):
        segment_end = points[(index + 1) % len(points)]
        segment = segment_end - segment_start
        delta = segment_start - origin
        denominator = cross_2d(direction, segment)
        if abs(denominator) <= epsilon:
            if abs(cross_2d(delta, direction)) <= epsilon:
                forward_start = float(np.dot(segment_start - origin, direction))
                forward_end = float(np.dot(segment_end - origin, direction))
                if max(forward_start, forward_end) >= -epsilon:
                    return True
            continue
        ray_distance = cross_2d(delta, segment) / denominator
        segment_fraction = cross_2d(delta, direction) / denominator
        if ray_distance >= -epsilon and -epsilon <= segment_fraction <= 1.0 + epsilon:
            return True
    return False


def ray_mask_weighted_score(
    ray: dict[str, Any] | None,
    candidate: dict[str, Any],
    frame_size: tuple[int, int],
) -> tuple[float, bool | None]:
    bbox_score = ray_box_score(ray, candidate, frame_size)
    polygon = coerce_mask_polygon(candidate.get("mask_polygon"), frame_size)
    if polygon is None:
        return bbox_score, None
    mask_hit = ray_intersects_mask_polygon(ray, polygon, frame_size)
    if mask_hit:
        weighted_score = bbox_score + (1.0 - bbox_score) * 0.2
    else:
        weighted_score = bbox_score * 0.65
    return round(min(1.0, max(0.0, weighted_score)), 4), mask_hit


@dataclass
class SelectionResult:
    target: dict[str, Any] | None
    log_messages: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


class TargetSelector:
    """Own the stateful target acquisition, hold, switch, and release policy."""

    def __init__(self, tracking_config: dict[str, Any]) -> None:
        self.track_hold_s = float(tracking_config.get("track_hold_s", 0.6))
        self.acquisition_confidence = float(tracking_config.get("confidence", 0.3))
        self.continuation_confidence = float(
            tracking_config.get("continuation_confidence", 0.1)
        )
        self.reassociate_distance_norm = float(
            tracking_config.get("reassociate_distance_norm", 0.18)
        )
        self.reassociate_min_iou = float(
            tracking_config.get("reassociate_min_iou", 0.05)
        )
        self.motion_threshold = float(tracking_config.get("motion_threshold", 0.035))
        self.auto_release_s = float(tracking_config.get("auto_release_s", 0.7))
        self.auto_release_threshold = float(
            tracking_config.get("auto_release_threshold", self.motion_threshold * 0.35)
        )
        self.auto_switch_margin = float(
            tracking_config.get("auto_switch_margin", 0.018)
        )
        self.auto_switch_confirm_frames = max(
            1,
            int(tracking_config.get("auto_switch_confirm_frames", 2)),
        )
        self.target_candidate_confirm_frames = max(
            1,
            int(tracking_config.get("target_candidate_confirm_frames", 1)),
        )
        self.target_candidate_score_margin = max(
            0.0,
            float(tracking_config.get("target_candidate_score_margin", 0.08)),
        )
        self.auto_excluded_classes = {
            str(name).strip().lower()
            for name in tracking_config.get("auto_excluded_classes", ["person"])
        }
        self.reset()

    def reset(self) -> None:
        self.active_track_id: Optional[int] = None
        self.active_target_source: Optional[str] = None
        self.active_motion_at = 0.0
        self.pending_switch_id: Optional[int] = None
        self.pending_switch_frames = 0
        self.pending_candidate_id: Optional[int] = None
        self.pending_candidate_frames = 0
        self.pending_candidate_purpose: Optional[str] = None
        self.previous_center: Optional[tuple[int, int]] = None
        self.previous_target: Optional[dict[str, Any]] = None

    @staticmethod
    def _candidate_diagnostic(
        candidate: dict[str, Any],
        score: float,
    ) -> dict[str, Any]:
        return {
            "track_id": candidate.get("track_id"),
            "label": candidate.get("class"),
            "score": round(float(score), 4),
            "confidence": round(
                float(candidate.get("stable_confidence", candidate.get("confidence", 0.0))),
                4,
            ),
        }

    def _clear_pending_candidate(self) -> None:
        self.pending_candidate_id = None
        self.pending_candidate_frames = 0
        self.pending_candidate_purpose = None

    def _confirm_ranked_candidate(
        self,
        ranked: list[tuple[dict[str, Any], float]],
        *,
        purpose: str,
        requested_class: str | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        candidates = [
            self._candidate_diagnostic(candidate, score)
            for candidate, score in ranked[:5]
        ]
        base = {
            "requested_class": requested_class,
            "candidate_count": len(ranked),
            "candidates": candidates,
            "required_confirm_frames": self.target_candidate_confirm_frames,
            "required_score_margin": self.target_candidate_score_margin,
        }
        if not ranked:
            self._clear_pending_candidate()
            return None, {**base, "state": "waiting"}

        best_candidate, best_score = ranked[0]
        best_id = best_candidate.get("track_id")
        score_margin = (
            float(best_score - ranked[1][1]) if len(ranked) > 1 else None
        )
        if score_margin is not None and score_margin < self.target_candidate_score_margin:
            self._clear_pending_candidate()
            return None, {
                **base,
                "state": "ambiguous",
                "score_margin": round(score_margin, 4),
            }

        if (
            self.pending_candidate_purpose == purpose
            and self.pending_candidate_id == best_id
        ):
            self.pending_candidate_frames += 1
        else:
            self.pending_candidate_purpose = purpose
            self.pending_candidate_id = best_id
            self.pending_candidate_frames = 1
        diagnostics = {
            **base,
            "state": "acquiring",
            "candidate_track_id": best_id,
            "confirm_frames": self.pending_candidate_frames,
            "score_margin": round(score_margin, 4) if score_margin is not None else None,
        }
        if self.pending_candidate_frames < self.target_candidate_confirm_frames:
            return None, diagnostics

        self._clear_pending_candidate()
        return best_candidate, {**diagnostics, "state": "confirmed"}

    def _rank_named_candidates(
        self,
        detections: list[dict[str, Any]],
        target_class: str,
        minimum_area: float,
    ) -> list[tuple[dict[str, Any], float]]:
        eligible = [
            candidate
            for candidate in detections
            if candidate.get("class") == target_class
            and candidate.get("track_id") is not None
            and candidate.get("fresh", True)
            and float(candidate.get("stable_confidence", 0.0))
            >= self.acquisition_confidence
            and float(candidate.get("area", 0.0)) >= minimum_area
        ]
        return sorted(
            (
                (candidate, candidate_score(candidate, self.previous_target))
                for candidate in eligible
            ),
            key=lambda item: item[1],
            reverse=True,
        )

    def select(
        self,
        *,
        current_detections: list[dict[str, Any]],
        track_cache: dict[str, dict[str, Any]],
        frame_size: tuple[int, int],
        now: float,
        minimum_area: float,
        requested_target_class: str | None,
        requested_model_query: str | None,
        pointing_mode: bool,
        auto_motion_enabled: bool,
        open_candidate: dict[str, Any] | None,
        pointing_candidate: dict[str, Any] | None,
    ) -> SelectionResult:
        messages: list[str] = []
        diagnostics: dict[str, Any] = {
            "state": "waiting",
            "requested_class": requested_target_class,
            "active_track_id": self.active_track_id,
        }
        block_new_acquisition = False
        target = pointing_candidate
        target_source_override = "pointing" if pointing_candidate is not None else None
        if (
            target is None
            and not pointing_mode
            and requested_model_query
            and open_candidate is not None
        ):
            target = open_candidate
            target_source_override = "open_vocab"
            self.active_track_id = open_candidate.get("track_id")
            self.active_target_source = target_source_override
            self._clear_pending_candidate()
        if target is None:
            target = find_track(current_detections, self.active_track_id)
        if (
            target is not None
            and requested_target_class
            and target_source_override != "open_vocab"
            and not str(target.get("source") or "").startswith("yoloe")
            and target["class"] != requested_target_class
        ):
            target = None
        if target_source_override == "pointing" and target is not None:
            self.active_track_id = target.get("track_id")
            self.active_target_source = "pointing"
            self.active_motion_at = 0.0
            self._clear_pending_candidate()
        if self.active_track_id is not None and target is None:
            ranked_reassociations = rank_reassociation_candidates(
                [
                    candidate
                    for candidate in current_detections
                    if float(candidate.get("stable_confidence", 0.0))
                    >= self.continuation_confidence
                ],
                self.previous_target,
                frame_size,
                self.reassociate_distance_norm,
                self.reassociate_min_iou,
                requested_target_class,
            )
            reassociated, reassociation_diagnostics = self._confirm_ranked_candidate(
                ranked_reassociations,
                purpose="reassociate",
                requested_class=requested_target_class,
            )
            if ranked_reassociations:
                diagnostics = reassociation_diagnostics
                block_new_acquisition = True
            if reassociated is not None:
                old_track_id = self.active_track_id
                self.active_track_id = reassociated.get("track_id")
                target = reassociated
                messages.append(
                    f"[TARGET] reassociated old_track_id={old_track_id} "
                    f"new_track_id={self.active_track_id} class={target['class']}"
                )
                diagnostics = {
                    **reassociation_diagnostics,
                    "state": "tracking",
                    "active_track_id": self.active_track_id,
                }
        if self.active_track_id is not None and target is None:
            hold_candidate = track_cache.get(f"id:{self.active_track_id}")
            if (
                requested_target_class
                and self.previous_target is not None
                and self.previous_target.get("class") == requested_target_class
            ):
                hold_candidate = self.previous_target
            if (
                hold_candidate is not None
                and now - float(hold_candidate["last_seen"]) <= self.track_hold_s
            ):
                target = held_candidate(hold_candidate)
                target["age"] = now - float(hold_candidate["last_seen"])
            else:
                messages.append(f"[TARGET] lost track_id={self.active_track_id}")
                self.reset()
                target = None

        if (
            auto_motion_enabled
            and requested_target_class is None
            and self.active_track_id is not None
            and self.active_target_source == "motion"
        ):
            current_motion_target = find_track(current_detections, self.active_track_id)
            current_motion = float(
                current_motion_target.get("motion_offset", 0.0)
                if current_motion_target is not None
                else 0.0
            )
            if current_motion >= self.auto_release_threshold:
                self.active_motion_at = now

            best_motion_target = select_moving_target(
                current_detections,
                self.auto_excluded_classes,
                self.motion_threshold,
                self.acquisition_confidence,
                minimum_area,
            )
            should_consider_switch = (
                best_motion_target is not None
                and best_motion_target.get("track_id") != self.active_track_id
                and float(best_motion_target.get("motion_offset", 0.0))
                >= current_motion + self.auto_switch_margin
            )
            if should_consider_switch:
                switch_id = best_motion_target.get("track_id")
                if self.pending_switch_id == switch_id:
                    self.pending_switch_frames += 1
                else:
                    self.pending_switch_id = switch_id
                    self.pending_switch_frames = 1
                if self.pending_switch_frames >= self.auto_switch_confirm_frames:
                    old_track_id = self.active_track_id
                    self.active_track_id = switch_id
                    target = best_motion_target
                    self.previous_center = None
                    self.previous_target = best_motion_target
                    self.active_motion_at = now
                    self.pending_switch_id = None
                    self.pending_switch_frames = 0
                    messages.append(
                        f"[TARGET] motion_switch old_track_id={old_track_id} "
                        f"new_track_id={self.active_track_id} class={target['class']} "
                        f"motion={float(target.get('motion_offset', 0.0)):.4f}"
                    )
            else:
                self.pending_switch_id = None
                self.pending_switch_frames = 0

            if (
                self.active_track_id is not None
                and self.active_motion_at > 0.0
                and now - self.active_motion_at > self.auto_release_s
            ):
                messages.append(
                    f"[TARGET] motion_release track_id={self.active_track_id} "
                    f"motion={current_motion:.4f}"
                )
                self.reset()
                target = None

        if self.active_track_id is None and not block_new_acquisition:
            if pointing_mode:
                selected_target = pointing_candidate
                target_source = "pointing"
            elif requested_model_query and requested_target_class is None:
                selected_target = open_candidate
                target_source = "open_vocab"
            elif requested_target_class:
                selected_target, diagnostics = self._confirm_ranked_candidate(
                    self._rank_named_candidates(
                        current_detections,
                        requested_target_class,
                        minimum_area,
                    ),
                    purpose="acquire",
                    requested_class=requested_target_class,
                )
                target_source = "named"
            elif auto_motion_enabled:
                selected_target = select_moving_target(
                    current_detections,
                    self.auto_excluded_classes,
                    self.motion_threshold,
                    self.acquisition_confidence,
                    minimum_area,
                )
                target_source = "motion"
            else:
                selected_target = None
                target_source = "idle"

            if selected_target is not None:
                self.active_track_id = selected_target.get("track_id")
                self.active_target_source = target_source
                self.active_motion_at = now if target_source == "motion" else 0.0
                target = selected_target
                self.previous_center = None
                self.previous_target = selected_target
                self._clear_pending_candidate()
                diagnostics = {
                    **diagnostics,
                    "state": "tracking",
                    "active_track_id": self.active_track_id,
                    "source": target_source,
                }
                messages.append(
                    f"[TARGET] source={target_source} tracking "
                    f"class={selected_target['class']} track_id={self.active_track_id} "
                    f"motion={float(selected_target.get('motion_offset', 0.0)):.4f}"
                )

        if target is not None and diagnostics.get("state") == "waiting":
            diagnostics = {
                **diagnostics,
                "state": "tracking" if target.get("fresh", True) else "hold",
                "active_track_id": self.active_track_id,
                "source": self.active_target_source,
            }
        return SelectionResult(
            target=target,
            log_messages=messages,
            diagnostics=diagnostics,
        )

    def record_output(self, target: dict[str, Any] | None) -> None:
        if target is None:
            self.previous_center = None
            return
        self.previous_center = target["center"]
        self.previous_target = target
