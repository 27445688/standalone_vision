"""Same-frame face detection inside person boxes, plus a periodic full-frame scan.

Faces are searched in each person's upper-body region on the source frame.  A
full scan of the analysis image runs when nobody is detected, when every
person region misses, and at least every ``full_scan_interval_ms`` so faces
without a person box (close-ups, heads above a desk) are still found.
"""

from __future__ import annotations

import logging
import math
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from vision_service.config import FaceConfig
from vision_service.perception.face_tracking import (
    FaceTrack,
    FaceTrackManager,
    bbox_iou,
    observation_from_face,
    update_identity,
)
from vision_service.types import Detection, Frame

logger = logging.getLogger(__name__)

ROI_MISS_RESCAN_MS = 250
DUPLICATE_IOU = 0.55


def translate_detection(face: Any, *, scale_x: float, scale_y: float,
                        offset_x: float = 0.0, offset_y: float = 0.0) -> Any:
    """Map a backend detection from a crop/analysis image into source pixels."""
    bbox = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(-1)[:4]
    moved = np.asarray([bbox[0] * scale_x + offset_x, bbox[1] * scale_y + offset_y,
                        bbox[2] * scale_x + offset_x, bbox[3] * scale_y + offset_y], dtype=np.float32)
    kps = getattr(face, "kps", None)
    moved_kps = None
    if kps is not None:
        moved_kps = np.asarray(kps, dtype=np.float32).reshape(-1, 2).copy()
        moved_kps[:, 0] = moved_kps[:, 0] * scale_x + offset_x
        moved_kps[:, 1] = moved_kps[:, 1] * scale_y + offset_y
    return SimpleNamespace(bbox=moved, kps=moved_kps, det_score=float(getattr(face, "det_score", 0.0)),
                           normed_embedding=getattr(face, "normed_embedding", None), raw=face)


class FaceStage:
    def __init__(self, config: FaceConfig, backend: Any, library: Any) -> None:
        self.config = config
        self.backend = backend
        self.library = library
        self.tracker = FaceTrackManager(dict(config.tracking))
        self.recognition = {**dict(config.recognition), **dict(getattr(backend, "recognition_overrides", {}))}
        self.min_votes = int(self.recognition.get("min_votes", 4))
        self._last_full_scan_ms: int | None = None
        self._library_revision = getattr(library, "index_revision", None)
        self.last_source = "none"

    def reset_identities(self) -> None:
        for track in self.tracker.tracks.values():
            track.identity_name = None
            track.identity_candidate = None
            track.identity_score = None
            track.identity_margin = None
            track.identity_votes = 0
            track.identity_history.clear()

    def refresh_library(self, *, force: bool = False) -> dict[str, Any]:
        report = self.library.refresh_index(force=force)
        if force or self.library.index_revision != self._library_revision:
            self.reset_identities()
        self._library_revision = self.library.index_revision
        return report

    def _roi_detections(self, frame: Frame, people: list[Detection]) -> list[Any]:
        roi = self.config.roi
        upper = max(0.25, min(0.75, roi.upper_body_ratio))
        expand_x = max(0.0, min(0.3, roi.expand_x_ratio))
        expand_top = max(0.0, min(0.2, roi.expand_top_ratio))
        detections: list[Any] = []
        for person in sorted(people, key=lambda item: item.box.area, reverse=True)[: max(1, roi.max_people)]:
            box = person.box
            x1 = int(max(0.0, box.x1 - box.width * expand_x))
            x2 = int(math.ceil(min(frame.width, box.x2 + box.width * expand_x)))
            y1 = int(max(0.0, box.y1 - box.height * expand_top))
            y2 = int(math.ceil(min(frame.height, box.y1 + box.height * upper)))
            crop = frame.image[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < roi.min_crop_px:
                continue
            detections.extend(translate_detection(face, scale_x=1.0, scale_y=1.0, offset_x=x1, offset_y=y1)
                              for face in self.backend.detect(crop))
        return detections

    def _full_scan(self, frame: Frame, analysis: Any) -> list[Any]:
        scale_x = frame.width / max(1, analysis.shape[1])
        scale_y = frame.height / max(1, analysis.shape[0])
        return [translate_detection(face, scale_x=scale_x, scale_y=scale_y) for face in self.backend.detect(analysis)]

    def _detect(self, frame: Frame, analysis: Any, people: list[Detection]) -> list[Any]:
        now = frame.timestamp_ms
        detections = self._roi_detections(frame, people) if people else []
        since_scan = math.inf if self._last_full_scan_ms is None else now - self._last_full_scan_ms
        scan = (not people or since_scan >= self.config.full_scan_interval_ms
                or (not detections and since_scan >= ROI_MISS_RESCAN_MS))
        if scan:
            # A face already found in a full-resolution person crop keeps that detection; the
            # (possibly downscaled) full scan only adds faces the crops missed.
            detections.extend(face for face in self._full_scan(frame, analysis)
                              if all(bbox_iou(face.bbox, kept.bbox) < DUPLICATE_IOU for kept in detections))
            self._last_full_scan_ms = now
        self.last_source = ("roi+full" if scan and people else "full") if scan else "roi"
        return detections

    def process(self, frame: Frame, analysis: Any, people: list[Detection]) -> list[FaceTrack]:
        """Detect, track and recognise faces; returns tracked and recently lost tracks."""
        self.refresh_library()
        try:
            detections = self._detect(frame, analysis, people)
        except Exception as exc:
            if not self.backend.fallback_to_cpu(exc):
                raise
            detections = self._detect(frame, analysis, people)
        observations = [item for item in map(observation_from_face, detections) if item is not None]
        unique: list[Any] = []
        for observation in sorted(observations, key=lambda item: item.detection_confidence, reverse=True):
            if all(bbox_iou(observation.bbox, kept.bbox) < DUPLICATE_IOU for kept in unique):
                unique.append(observation)
        tracks = self.tracker.update(unique, frame.frame_id, time.monotonic(), frame.width, frame.height)
        support = self.recognition.get("support_threshold")
        for track in tracks:
            if track.state != "tracked" or track.embedding is None:
                continue
            update_identity(track, self.library.match(
                track.embedding,
                threshold=float(self.recognition.get("similarity_threshold", 0.42)),
                margin=float(self.recognition.get("min_margin", 0.04)),
                support_threshold=float(support) if support is not None else None,
                min_support=int(self.recognition.get("min_support", 1)),
                top_samples=int(self.recognition.get("top_samples", 3)),
            ), self.recognition)
        return tracks


def identity_of(track: FaceTrack, min_votes: int = 4) -> tuple[str | None, str, float | None]:
    """(name, state, confidence): identified, pending while votes accumulate, else unknown."""
    if track.identity_name:
        return track.identity_name, "identified", track.identity_score
    if len(track.identity_history) < max(1, min_votes):
        return None, "pending", None
    return None, "unknown", None
