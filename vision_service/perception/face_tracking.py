"""Multi-face tracking with identity voting (ported from the v1 Face runtime)."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from vision_service.perception.face_models import face_embedding_from_detection, safe_float


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 1e-8 else 0.0


def bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def center_distance_norm(a: tuple[float, float], b: tuple[float, float], width: int, height: int) -> float:
    return math.hypot((a[0] - b[0]) / max(1.0, width), (a[1] - b[1]) / max(1.0, height))


def variance_of_laplacian(image: Optional[np.ndarray]) -> float:
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class FaceObservation:
    bbox: tuple[float, float, float, float]
    detection_confidence: float
    embedding: Optional[np.ndarray]
    raw: Any

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)


@dataclass
class FaceTrack:
    track_id: int
    bbox: tuple[float, float, float, float]
    detection_confidence: float
    embedding: Optional[np.ndarray]
    created_frame: int
    last_seen_frame: int
    last_seen_at: float
    hits: int = 1
    missed: int = 0
    state: str = "tracked"
    raw: Any = None
    identity_name: Optional[str] = None
    identity_candidate: Optional[str] = None
    identity_score: Optional[float] = None
    identity_margin: Optional[float] = None
    identity_votes: int = 0
    identity_history: collections.deque = field(default_factory=lambda: collections.deque(maxlen=7))
    last_recognition_frame: int = -1
    motion_offset: float = 0.0
    previous_center: Optional[tuple[float, float]] = None

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)


class FaceTrackManager:
    """IoU/center/embedding association with monotonic track IDs."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.max_missed = max(1, int(config.get("max_missed_frames", 12)))
        self.reacquire_memory_s = max(
            0.1, float(config.get("reacquire_memory_s", 2.5))
        )
        self.max_distance_norm = max(0.01, float(config.get("max_center_distance_norm", 0.20)))
        self.min_iou = max(0.0, float(config.get("min_iou", 0.05)))
        self.min_embedding_similarity = max(-1.0, float(config.get("min_embedding_similarity", 0.45)))
        self.embedding_conflict_similarity = max(
            -1.0,
            float(
                config.get(
                    "embedding_conflict_similarity",
                    self.min_embedding_similarity,
                )
            ),
        )
        self.smoothing = min(1.0, max(0.0, float(config.get("bbox_smoothing_alpha", 0.65))))
        self.next_id = 1
        self.tracks: dict[int, FaceTrack] = {}

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1

    @staticmethod
    def _embedding_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return -1.0
        return float(np.dot(a, b))

    def _pair_score(self, track: FaceTrack, obs: FaceObservation, width: int, height: int) -> Optional[float]:
        iou = bbox_iou(track.bbox, obs.bbox)
        distance = center_distance_norm(track.center, obs.center, width, height)
        embedding = self._embedding_similarity(track.embedding, obs.embedding)
        if (
            track.embedding is not None
            and obs.embedding is not None
            and embedding < self.embedding_conflict_similarity
        ):
            # When both active-backend embeddings exist, a clear identity conflict
            # must veto a spatially convenient pairing. Fragmenting a track
            # for a moment is safer than handing person A's locked ID to B.
            return None
        spatial_ok = iou >= self.min_iou or distance <= self.max_distance_norm
        identity_ok = embedding >= self.min_embedding_similarity if embedding >= 0 else False
        if not spatial_ok and not identity_ok:
            return None
        distance_score = max(0.0, 1.0 - distance / self.max_distance_norm)
        embedding_score = max(0.0, (embedding + 1.0) * 0.5) if embedding >= 0 else 0.0
        return iou * 0.52 + distance_score * 0.28 + embedding_score * 0.20

    def update(self, observations: list[FaceObservation], frame_index: int, now: float, width: int, height: int) -> list[FaceTrack]:
        pairs: list[tuple[float, int, int]] = []
        existing = list(self.tracks.values())
        for track in existing:
            for index, observation in enumerate(observations):
                score = self._pair_score(track, observation, width, height)
                if score is not None:
                    pairs.append((score, track.track_id, index))
        pairs.sort(reverse=True)
        assigned_tracks: set[int] = set()
        assigned_observations: set[int] = set()
        for _, track_id, index in pairs:
            if track_id in assigned_tracks or index in assigned_observations:
                continue
            track = self.tracks[track_id]
            observation = observations[index]
            old_center = track.center
            alpha = self.smoothing
            track.bbox = tuple(alpha * current + (1.0 - alpha) * previous for current, previous in zip(observation.bbox, track.bbox))
            track.detection_confidence = observation.detection_confidence
            if observation.embedding is not None:
                track.embedding = observation.embedding
            track.raw = observation.raw
            track.last_seen_frame = frame_index
            track.last_seen_at = now
            track.hits += 1
            track.missed = 0
            track.state = "tracked"
            track.previous_center = old_center
            track.motion_offset = center_distance_norm(old_center, track.center, width, height)
            assigned_tracks.add(track_id)
            assigned_observations.add(index)

        for index, observation in enumerate(observations):
            if index in assigned_observations:
                continue
            track = FaceTrack(
                track_id=self.next_id,
                bbox=observation.bbox,
                detection_confidence=observation.detection_confidence,
                embedding=observation.embedding,
                created_frame=frame_index,
                last_seen_frame=frame_index,
                last_seen_at=now,
                raw=observation.raw,
            )
            self.tracks[self.next_id] = track
            self.next_id += 1
            assigned_tracks.add(track.track_id)

        for track_id, track in list(self.tracks.items()):
            if track_id in assigned_tracks:
                continue
            track.missed += 1
            track.state = "lost"
            if (
                track.missed > self.max_missed
                or now - track.last_seen_at > self.reacquire_memory_s
            ):
                del self.tracks[track_id]

        return sorted(self.tracks.values(), key=lambda item: item.track_id)


def observation_from_face(face: Any) -> Optional[FaceObservation]:
    try:
        row = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(-1)
        if row.size < 4:
            return None
        bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
    except Exception:
        return None
    confidence = safe_float(getattr(face, "det_score", 0.0))
    embedding = face_embedding_from_detection(face)
    return FaceObservation(bbox=bbox, detection_confidence=confidence, embedding=embedding, raw=face)


def update_identity(track: FaceTrack, result: dict[str, Any], config: dict[str, Any]) -> None:
    """Vote over the last ``vote_window`` frames; frames below the match threshold abstain.

    A name is confirmed once it has ``min_votes`` votes in the window, no other
    name has any, and the newest frame voted for it.  The votes need not be
    consecutive, so a face scoring around the threshold (angle, blur, distance)
    is still named.  A confirmed name stays while it is the most voted name and
    is dropped once the window holds no votes at all.
    """
    candidate = str(result.get("name") or "unknown")
    score = result.get("score")
    window = max(1, int(config.get("vote_window", 7)))
    min_votes = max(1, min(window, int(config.get("min_votes", 4))))
    track.identity_history = collections.deque(track.identity_history, maxlen=window)
    track.identity_history.append((candidate, score))
    track.identity_candidate = result.get("candidate_name") or (candidate if candidate != "unknown" else None)
    track.identity_score = safe_float(score, 0.0) if score is not None else None
    track.identity_margin = safe_float(result.get("margin"), 0.0) if result.get("margin") is not None else None
    counts = collections.Counter(name for name, _ in track.identity_history if name != "unknown")
    if not counts:
        track.identity_name = None
        track.identity_votes = 0
        return
    name, votes = counts.most_common(1)[0]
    track.identity_votes = votes
    if track.identity_name == name:
        return
    if votes >= min_votes and votes == sum(counts.values()) and candidate == name:
        track.identity_name = name
    elif track.identity_name is not None:
        track.identity_name = None
