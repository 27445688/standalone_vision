"""Reference resolution and asynchronous semantic object identification.

YOLOE can localize a text prompt, but it is not a reliable answer source for
questions such as ``这是什么``.  This module keeps the two responsibilities
separate: geometry selects a bounded ROI, and an optional image-to-label
backend is allowed to produce a semantic label off the frame hot path.
"""

from __future__ import annotations

import concurrent.futures
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Protocol


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _bbox_norm(
    candidate: Mapping[str, Any],
    frame_size: tuple[int, int] | None = None,
) -> tuple[float, float, float, float] | None:
    value = candidate.get("bbox_norm")
    if isinstance(value, Mapping):
        values = [value.get(key) for key in ("x1", "y1", "x2", "y2")]
    elif isinstance(value, (list, tuple)) and len(value) >= 4:
        values = list(value[:4])
    elif frame_size is not None and isinstance(candidate.get("bbox"), (list, tuple)):
        values = list(candidate["bbox"][:4])
        frame_w, frame_h = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        values = [
            _number(values[0]) / frame_w,
            _number(values[1]) / frame_h,
            _number(values[2]) / frame_w,
            _number(values[3]) / frame_h,
        ]
    else:
        return None
    try:
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(item))) for item in values]
    except (TypeError, ValueError, OverflowError):
        return None
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def candidate_roi_norm(
    candidate: Mapping[str, Any],
    frame_size: tuple[int, int] | None = None,
) -> tuple[float, float, float, float] | None:
    """Return the semantic crop for a candidate in normalized coordinates.

    ``reference_roi_norm`` is preferred because a spatial reference such as
    "the thing in my hand" may intentionally include both the hand and an
    object that the resident detector did not label.  Ordinary detections use
    ``bbox_norm`` or a pixel ``bbox`` as the fallback.
    """

    reference_roi = _bbox_norm({"bbox_norm": candidate.get("reference_roi_norm")})
    if reference_roi is not None:
        return reference_roi
    return _bbox_norm(candidate, frame_size)


def _iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def _expanded(box: tuple[float, float, float, float], padding: float) -> tuple[float, float, float, float]:
    return (
        max(0.0, box[0] - padding),
        max(0.0, box[1] - padding),
        min(1.0, box[2] + padding),
        min(1.0, box[3] + padding),
    )


def _union_box(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        min(left[0], right[0]),
        min(left[1], right[1]),
        max(left[2], right[2]),
        max(left[3], right[3]),
    )


def held_candidate_score(
    hand_bbox: list[float] | tuple[float, ...] | None,
    candidate: Mapping[str, Any],
    *,
    max_center_distance: float = 0.28,
    frame_size: tuple[int, int] | None = None,
) -> float:
    """Score hand/object contact using overlap first and proximity second."""

    if hand_bbox is None or len(hand_bbox) < 4:
        return 0.0
    try:
        hand = tuple(max(0.0, min(1.0, float(item))) for item in hand_bbox[:4])
    except (TypeError, ValueError, OverflowError):
        return 0.0
    hand_box = (min(hand[0], hand[2]), min(hand[1], hand[3]), max(hand[0], hand[2]), max(hand[1], hand[3]))
    object_box = _bbox_norm(candidate, frame_size)
    if object_box is None:
        return 0.0
    overlap = _iou(hand_box, object_box)
    expanded_overlap = _iou(_expanded(hand_box, 0.08), object_box)
    hand_center = _center(hand_box)
    object_center = _center(object_box)
    distance = math.hypot(hand_center[0] - object_center[0], hand_center[1] - object_center[1])
    proximity = max(0.0, 1.0 - distance / max(1e-6, max_center_distance))
    return round(min(1.0, max(overlap, expanded_overlap * 0.8, proximity * 0.55)), 6)


def held_reference_candidates(
    candidates: list[dict[str, Any]],
    *,
    hand_references: list[tuple[Any, list[float] | tuple[float, ...]]],
    minimum_score: float = 0.0,
    frame_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Return real tracks with contact evidence from one individual hand.

    A semantic hand ROI is deliberately never a track or contact score.
    Separate hands are scored separately; their enclosing box is not evidence.
    """
    floor = min(1.0, max(0.0, float(minimum_score)))
    matched: list[dict[str, Any]] = []
    for candidate in candidates:
        if (candidate.get("track_id") is None or not candidate.get("fresh", True)
                or str(candidate.get("class") or candidate.get("label") or "").lower()
                in {"person", "hand"}):
            continue
        best = None
        for hand_id, hand_box in hand_references:
            score = held_candidate_score(hand_box, candidate, frame_size=frame_size)
            if score > 0.0 and score >= floor and (best is None or score > best[0]):
                best = (score, hand_id, hand_box)
        if best is None:
            continue
        score, hand_id, hand_box = best
        selected = {**candidate, "held_reference_score": score,
                    "held_reference_hand_track_id": hand_id}
        object_box = _bbox_norm(candidate, frame_size)
        if object_box is not None:
            selected["reference_roi_norm"] = list(
                _expanded(_union_box(tuple(hand_box), object_box), 0.06)
            )
        matched.append(selected)
    return sorted(matched, key=lambda item: item["held_reference_score"], reverse=True)


@dataclass(frozen=True)
class ReferenceResolution:
    state: str
    reason: str
    candidate: dict[str, Any] | None
    candidates: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "reason": self.reason,
            "candidate": dict(self.candidate) if self.candidate is not None else None,
            "candidates": [dict(item) for item in self.candidates],
        }


def resolve_reference_candidate(
    reference: str,
    candidates: list[dict[str, Any]],
    *,
    hand_bbox: list[float] | None = None,
    hand_references: list[tuple[Any, list[float] | tuple[float, ...]]] | None = None,
    minimum_held_score: float = 0.0,
    current_track_id: Any = None,
    pointing_candidate: dict[str, Any] | None = None,
    frame_size: tuple[int, int] | None = None,
) -> ReferenceResolution:
    """Resolve only explicit spatial references; never guess a target."""

    normalized = str(reference or "scene").strip().lower()
    if normalized == "pointing":
        if pointing_candidate is None:
            return ReferenceResolution("ambiguous", "pointing_target_missing", None, ())
        return ReferenceResolution("resolved", "pointing_ray_confirmed", dict(pointing_candidate), (dict(pointing_candidate),))

    if normalized == "current":
        if current_track_id is None:
            return ReferenceResolution("ambiguous", "current_track_missing", None, ())
        matches = [item for item in candidates if str(item.get("track_id")) == str(current_track_id)]
        if len(matches) != 1:
            return ReferenceResolution(
                "ambiguous",
                "current_track_not_unique",
                None,
                tuple(dict(item) for item in matches),
            )
        return ReferenceResolution("resolved", "current_track_id", dict(matches[0]), (dict(matches[0]),))

    if normalized == "held_by_hand":
        references = hand_references if hand_references is not None else (
            [("primary", hand_bbox)] if hand_bbox is not None else []
        )
        references = [(hand_id, box) for hand_id, value in references
                      if (box := _bbox_norm({"bbox_norm": value})) is not None]
        scored = held_reference_candidates(candidates, hand_references=references,
            minimum_score=minimum_held_score, frame_size=frame_size)
        diagnostics = tuple(
            {**item, "reference_score": item["held_reference_score"]}
            for item in scored
        )
        if not scored:
            if len(references) == 1:
                # A hand is an explicit spatial reference even when the
                # resident detector has no class for the held object.  The
                # semantic backend receives this bounded ROI; it must still
                # return a label before tracking can be activated.
                roi = _expanded(references[0][1], 0.12)
                return ReferenceResolution(
                    "resolved",
                    "held_hand_roi",
                    {
                        "track_id": None,
                        "label": "hand_roi",
                        "class": "hand_roi",
                        "bbox_norm": list(roi),
                        "reference_roi_norm": list(roi),
                        "held_reference_hand_track_id": references[0][0],
                    },
                    (),
                )
            return ReferenceResolution("ambiguous", "held_hands_multiple" if len(references) > 1
                                       else "held_candidate_missing", None, diagnostics)
        if len(scored) != 1:
            return ReferenceResolution("ambiguous", "held_candidates_multiple", None, diagnostics)
        selected = dict(scored[0])
        return ReferenceResolution("resolved", "held_candidate_unique", selected, diagnostics)

    return ReferenceResolution("ambiguous", "reference_not_explicit", None, ())


class SemanticIdentifier(Protocol):
    def identify(self, image: Any, *, query: str = "") -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class IdentificationRequest:
    request_id: str
    frame_id: int | str
    track_id: Any
    object_uid: str | None
    command_epoch: int
    expires_at_ms: int
    image: Any
    query: str = ""


@dataclass(frozen=True)
class IdentificationResult:
    state: str
    reason: str
    request_id: str
    frame_id: int | str
    track_id: Any
    object_uid: str | None
    command_epoch: int
    expires_at_ms: int
    label: str | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "reason": self.reason,
            "request_id": self.request_id,
            "frame_id": self.frame_id,
            "track_id": self.track_id,
            "object_uid": self.object_uid,
            "command_epoch": self.command_epoch,
            "expires_at_ms": self.expires_at_ms,
            "label": self.label,
            "confidence": self.confidence,
        }


class AsyncObjectIdentifier:
    """Run an optional semantic backend away from the video loop."""

    def __init__(
        self,
        backend: SemanticIdentifier | None = None,
        *,
        max_workers: int = 1,
        consensus_frames: int = 3,
        consensus_margin: float = 0.08,
    ) -> None:
        self.backend = backend
        self.consensus_frames = max(1, int(consensus_frames))
        self.consensus_margin = max(0.0, float(consensus_margin))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) if backend is not None else None
        self._future: concurrent.futures.Future[Mapping[str, Any]] | None = None
        self._request: IdentificationRequest | None = None
        self._votes: dict[str, deque[tuple[str, float]]] = defaultdict(lambda: deque(maxlen=self.consensus_frames * 2))
        self._last_result: IdentificationResult | None = None

    @property
    def available(self) -> bool:
        return self.backend is not None and self._executor is not None

    def unavailable(self, request: IdentificationRequest) -> IdentificationResult:
        result = IdentificationResult(
            state="unknown",
            reason="identifier_unavailable",
            request_id=request.request_id,
            frame_id=request.frame_id,
            track_id=request.track_id,
            object_uid=request.object_uid,
            command_epoch=request.command_epoch,
            expires_at_ms=request.expires_at_ms,
        )
        self._last_result = result
        return result

    def submit(self, request: IdentificationRequest) -> IdentificationResult | None:
        # Keep one in-flight image at a time.  Replacing a pending Future on
        # every video frame would discard its result and make multi-frame
        # consensus impossible.  Harvest a completed result before accepting
        # the next frame so the caller can submit again on the next tick.
        if self._future is not None:
            if not self._future.done():
                return None
            completed = self.poll()
            if completed is not None:
                return completed
        if self._request is not None and (
            request.request_id == self._request.request_id
            and request.frame_id == self._request.frame_id
            and request.track_id == self._request.track_id
        ):
            return None
        self._request = request
        self._last_result = None
        if not self.available:
            return self.unavailable(request)
        assert self._executor is not None and self.backend is not None
        self._future = self._executor.submit(
            self.backend.identify,
            request.image,
            query=request.query,
        )
        return None

    def poll(self, *, now_ms: int | None = None) -> IdentificationResult | None:
        request = self._request
        future = self._future
        if request is None or future is None or not future.done():
            # A result from a previous frame/request must never be presented as
            # the current frame's semantic answer while the new Future runs.
            return None
        self._future = None
        current_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        if current_ms >= request.expires_at_ms:
            self._last_result = IdentificationResult(
                "unknown", "request_expired", request.request_id, request.frame_id,
                request.track_id, request.object_uid, request.command_epoch, request.expires_at_ms,
            )
            return self._last_result
        try:
            payload = future.result()
        except Exception:
            payload = {}
        label = str(payload.get("label") or payload.get("name") or "").strip() if isinstance(payload, Mapping) else ""
        confidence = _number(payload.get("confidence"), 0.0) if isinstance(payload, Mapping) else 0.0
        if not label:
            self._last_result = IdentificationResult(
                "unknown", "backend_no_label", request.request_id, request.frame_id,
                request.track_id, request.object_uid, request.command_epoch, request.expires_at_ms,
            )
            return self._last_result
        vote_key = f"{request.request_id}:{request.track_id}:{request.object_uid or ''}"
        votes = self._votes[vote_key]
        votes.append((label, confidence))
        scores: dict[str, list[float]] = defaultdict(list)
        for voted_label, score in votes:
            scores[voted_label].append(score)
        ranked = sorted(
            ((sum(values) / len(values), name, len(values)) for name, values in scores.items()),
            reverse=True,
        )
        best_score, best_label, best_count = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else 0.0
        state = "identified" if best_count >= self.consensus_frames and best_score - second_score >= self.consensus_margin else "unknown"
        reason = "consensus_confirmed" if state == "identified" else "consensus_pending"
        self._last_result = IdentificationResult(
            state, reason, request.request_id, request.frame_id, request.track_id,
            request.object_uid, request.command_epoch, request.expires_at_ms,
            label=best_label if state == "identified" else None,
            confidence=round(best_score, 6) if state == "identified" else None,
        )
        return self._last_result

    def reset(self) -> None:
        """Invalidate in-flight work when the command epoch changes."""

        if self._future is not None:
            self._future.cancel()
        self._future = None
        self._request = None
        self._last_result = None
        self._votes.clear()

    def accept_result(
        self,
        result: IdentificationResult,
        *,
        current_epoch: int,
        current_request_id: str,
        current_track_id: Any,
        current_frame_id: Any = None,
        current_object_uid: str | None = None,
        now_ms: int,
    ) -> bool:
        """Validate an externally delivered async result before applying it."""

        return bool(
            result.request_id == current_request_id
            and result.command_epoch == int(current_epoch)
            and str(result.track_id) == str(current_track_id)
            and (
                current_frame_id is None
                or str(result.frame_id) == str(current_frame_id)
            )
            and (
                current_object_uid is None
                or result.object_uid == current_object_uid
            )
            and int(now_ms) < int(result.expires_at_ms)
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
