from __future__ import annotations

import collections
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from object_runtime.identification import held_reference_candidates
from object_runtime.target_selector import (
    bbox_iou,
    coerce_mask_polygon,
    normalized_offset,
    smooth_candidate,
    stabilize_class,
    transform_mask_polygon,
)


ROOT = Path(__file__).resolve().parent
_TEXT_MODEL_CWD_LOCK = threading.Lock()


def resolve_inference_device(configured: Any, cuda_available: bool) -> str:
    """Resolve an explicit CUDA-first device with a CPU fallback."""

    value = str(configured or "auto").strip().lower()
    if value == "auto":
        return "cuda:0" if cuda_available else "cpu"
    if value in {"cuda", "0"}:
        value = "cuda:0"
    if value.startswith("cuda") and not cuda_available:
        return "cpu"
    return value


def resolve_grounding_prompts(
    query: str | None,
    prompt_expansions: dict[str, Any] | None,
) -> tuple[str, ...]:
    """Expand a configured query term into model-facing YOLOE prompts."""

    raw_query = str(query or "").strip()
    if not raw_query:
        return ()
    normalized_query = raw_query.casefold()
    matches: list[tuple[int, int, list[str]]] = []
    for order, (raw_term, raw_prompts) in enumerate(
        dict(prompt_expansions or {}).items()
    ):
        term = str(raw_term or "").strip().casefold()
        if not term or term not in normalized_query:
            continue
        values = (
            list(raw_prompts)
            if isinstance(raw_prompts, (list, tuple))
            else [raw_prompts]
        )
        prompts = [str(value or "").strip() for value in values]
        prompts = [value for value in prompts if value]
        if prompts:
            matches.append((len(term), order, prompts))

    if not matches:
        return (raw_query,)

    # The longest matching term is the most specific configuration entry.
    longest = max(length for length, _order, _prompts in matches)
    selected: list[str] = []
    seen: set[str] = set()
    for _length, _order, prompts in sorted(matches, key=lambda item: item[1]):
        if _length != longest:
            continue
        for prompt in prompts:
            key = prompt.casefold()
            if key in seen:
                continue
            seen.add(key)
            selected.append(prompt)
    return tuple(selected) or (raw_query,)


def deduplicate_prompt_candidates(
    candidates: list[dict[str, Any]],
    iou_threshold: float,
) -> list[dict[str, Any]]:
    """Merge overlapping boxes produced for different text prompts."""

    threshold = min(1.0, max(0.0, float(iou_threshold)))
    if threshold <= 0.0:
        return [dict(candidate) for candidate in candidates]
    merged: list[dict[str, Any]] = []
    ranked = sorted(
        candidates,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )
    for source in ranked:
        candidate = dict(source)
        label = str(candidate.get("class") or "").strip()
        match = next(
            (
                item
                for item in merged
                if bbox_iou(item["bbox"], candidate["bbox"]) >= threshold
            ),
            None,
        )
        if match is None:
            candidate["grounded_labels"] = [label] if label else []
            candidate["prompt_scores"] = (
                {label: round(float(candidate.get("confidence", 0.0)), 4)}
                if label
                else {}
            )
            merged.append(candidate)
            continue

        labels = list(match.get("grounded_labels", []))
        if label and label not in labels:
            labels.append(label)
        match["grounded_labels"] = labels
        scores = dict(match.get("prompt_scores", {}))
        if label:
            scores[label] = round(float(candidate.get("confidence", 0.0)), 4)
        match["prompt_scores"] = scores
        if match.get("mask_polygon") is None and candidate.get("mask_polygon") is not None:
            match["mask_polygon"] = candidate["mask_polygon"]
            match["mask_source"] = candidate.get("mask_source")
    return merged


def tracker_factory() -> Any:
    factory = getattr(cv2, "TrackerCSRT_create", None)
    if factory is not None:
        return factory
    legacy = getattr(cv2, "legacy", None)
    return getattr(legacy, "TrackerCSRT_create", None) if legacy else None


def extract_ultralytics_mask_polygon(
    result: Any,
    detection_index: int,
    frame_size: tuple[int, int],
) -> list[tuple[float, float]] | None:
    try:
        masks = getattr(result, "masks", None)
        polygons = getattr(masks, "xy", None) if masks is not None else None
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if polygons is None:
        return None
    try:
        polygon = polygons[detection_index]
    except (IndexError, KeyError, TypeError):
        return None
    return coerce_mask_polygon(polygon, frame_size)


def parse_ultralytics_detections(
    result: Any,
    default_class: str,
    source: str,
    frame_size: tuple[int, int],
    track_id: int | None = None,
) -> list[dict[str, Any]]:
    frame_w, frame_h = frame_size
    names = getattr(result, "names", {})
    boxes = getattr(result, "boxes", None)
    candidates: list[dict[str, Any]] = []
    if boxes is None:
        return candidates
    for index, box in enumerate(boxes):
        try:
            confidence = float(box.conf[0].item())
            values = [int(round(value)) for value in box.xyxy[0].tolist()]
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
        if len(values) != 4:
            continue
        x1, y1, x2, y2 = values
        x1 = max(0, min(frame_w, x1))
        y1 = max(0, min(frame_h, y1))
        x2 = max(x1, min(frame_w, x2))
        y2 = max(y1, min(frame_h, y2))
        class_id = 0
        try:
            class_id = int(box.cls[0].item())
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        if isinstance(names, dict):
            class_name = str(names.get(class_id, default_class)).strip().lower()
        elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            class_name = str(names[class_id]).strip().lower()
        else:
            class_name = default_class
        candidate_track_id = track_id
        try:
            if candidate_track_id is None and box.id is not None and len(box.id):
                candidate_track_id = int(box.id[0].item())
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        candidate = {
            "class": class_name,
            "raw_class": class_name,
            "confidence": confidence,
            "stable_confidence": confidence,
            "bbox": (x1, y1, x2, y2),
            "center": ((x1 + x2) // 2, (y1 + y2) // 2),
            "area": max(1, (x2 - x1) * (y2 - y1)),
            "track_id": candidate_track_id,
            "source": source,
            "fresh": True,
        }
        mask_polygon = extract_ultralytics_mask_polygon(result, index, frame_size)
        if mask_polygon is not None:
            candidate["mask_polygon"] = mask_polygon
            candidate["mask_source"] = "segmentation"
        candidates.append(candidate)
    return candidates


class ResidentObjectDetector:
    """Adapt resident YOLO tracking results into stable runtime candidates."""

    def __init__(
        self,
        model: Any,
        tracking_config: dict[str, Any],
        active_classes: set[str],
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.active_classes = active_classes
        self.device = str(device or "cpu")
        self.tracker_config = str(tracking_config.get("tracker", "bytetrack.yaml"))
        self.detector_confidence = float(
            tracking_config.get("detector_confidence", 0.12)
        )
        self.iou_threshold = float(tracking_config.get("iou_threshold", 0.45))
        self.image_size = int(tracking_config["image_size"])
        self.max_detections = int(tracking_config["max_detections"])
        self.bbox_smoothing_alpha = float(
            tracking_config.get("bbox_smoothing_alpha", 0.45)
        )
        self.preserve_motion_center = bool(tracking_config.get("_preserve_motion_center", False))
        self.class_history_window = max(
            1,
            int(tracking_config.get("class_history_window", 7)),
        )
        self.class_switch_min_frames = max(
            1,
            int(tracking_config.get("class_switch_min_frames", 4)),
        )
        self.class_switch_weight_ratio = float(
            tracking_config.get("class_switch_weight_ratio", 1.15)
        )
        self.motion_window_frames = max(
            2,
            int(tracking_config.get("motion_window_frames", 6)),
        )
        self.motion_jitter_deadzone = float(
            tracking_config.get("motion_jitter_deadzone", 0.008)
        )
        self.preview_detections: list[dict[str, Any]] = []
        self._raw_preview: list[dict[str, Any]] | None = None
        self._preview_frame_size = (1, 1)
        callbacks = getattr(model, "callbacks", None)
        if isinstance(callbacks, dict) and callable(getattr(model, "add_callback", None)):
            event = "on_predict_postprocess_end"
            model.add_callback(event, self._capture_preview_detections)
            # Ultralytics' tracker replaces results with the matched subset.
            # Snapshot detector output first, including for an already-used model.
            callbacks[event].remove(self._capture_preview_detections)
            callbacks[event].insert(0, self._capture_preview_detections)

    def _capture_preview_detections(self, predictor: Any) -> None:
        self._raw_preview = []
        if not predictor.results or predictor.results[0].boxes is None:
            return
        result = predictor.results[0]
        snapshot = SimpleNamespace(names=result.names, boxes=result.boxes.cpu(), masks=None)
        self._raw_preview = [
            candidate for candidate in parse_ultralytics_detections(
                snapshot, "object", "yolo26", self._preview_frame_size,
            )
            if candidate["class"] in self.active_classes
        ]

    def _merge_preview_detections(
        self,
        display: list[dict[str, Any]],
        tracker_boxes: list[tuple[str, tuple[int, int, int, int]]],
    ) -> list[dict[str, Any]]:
        if self._raw_preview is None:
            return list(display)
        unmatched = set(range(len(self._raw_preview)))
        for class_name, box in tracker_boxes:
            ranked = [(bbox_iou(box, self._raw_preview[index]["bbox"]), index)
                      for index in unmatched if self._raw_preview[index]["class"] == class_name]
            if ranked:
                overlap, index = max(ranked)
                if overlap >= 0.5:
                    unmatched.remove(index)
        # Reuse tracked boxes (including their IDs/smoothing), then add raw
        # detections discarded by tracking. These extra boxes are preview-only.
        return [*display, *(self._raw_preview[index] for index in sorted(unmatched))]

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        now: float,
        track_cache: dict[str, dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        frame_h, frame_w = frame.shape[:2]
        self._preview_frame_size = (frame_w, frame_h)
        self._raw_preview = None
        self.preview_detections = []
        track_options = {
            "persist": True,
            "tracker": self.tracker_config,
            "conf": self.detector_confidence,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "max_det": self.max_detections,
            "verbose": False,
        }
        try:
            results = self.model.track(frame, device=self.device, **track_options)
        except Exception as exc:
            if not self.device.startswith("cuda"):
                raise
            failed_device = self.device
            print(
                f"[OBJECT_DEVICE] accelerator_fallback runtime=resident "
                f"from={failed_device} to=cpu reason={str(exc)!r}",
                flush=True,
            )
            # The device value is changed before the retry so a second failure
            # is propagated instead of creating an endless fallback loop.
            self.device = "cpu"
            self.model.to(self.device)
            self._raw_preview = None
            results = self.model.track(frame, device=self.device, **track_options)
        result = results[0]
        names = result.names
        display_detections: list[dict[str, Any]] = []
        current_detections: list[dict[str, Any]] = []
        tracker_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        if result.boxes is None:
            self.preview_detections = self._merge_preview_detections([], [])
            return display_detections, current_detections

        for detection_index, box in enumerate(result.boxes):
            class_id = int(box.cls[0].item())
            class_name = str(names[class_id]).strip().lower()
            if class_name not in self.active_classes:
                continue
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [
                int(round(value)) for value in box.xyxy[0].tolist()
            ]
            tracker_boxes.append((class_name, (x1, y1, x2, y2)))
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            track_id = None
            if box.id is not None and len(box.id):
                track_id = int(box.id[0].item())
            cache_key = (
                f"id:{track_id}"
                if track_id is not None
                else f"detection:{class_name}:{detection_index}"
            )
            previous_cached = track_cache.get(cache_key) if track_id is not None else None
            stable_class, stable_confidence, class_history = stabilize_class(
                class_name,
                confidence,
                previous_cached,
                self.class_history_window,
                self.class_switch_min_frames,
                self.class_switch_weight_ratio,
            )
            candidate = {
                "class": stable_class,
                "raw_class": class_name,
                "class_history": class_history,
                "confidence": confidence,
                "stable_confidence": stable_confidence,
                "bbox": (x1, y1, x2, y2),
                "center": center,
                "area": max(1, (x2 - x1) * (y2 - y1)),
                "track_id": track_id,
                "cache_key": cache_key,
                "fresh": True,
                "last_seen": now,
                "last_seen_frame": frame_index,
            }
            candidate = smooth_candidate(
                candidate,
                previous_cached,
                self.bbox_smoothing_alpha,
                preserve_motion_center=self.preserve_motion_center,
            )
            motion_history = list(
                previous_cached.get("motion_history", [])
                if previous_cached is not None
                else []
            )
            motion_history.append(candidate["center"])
            motion_history = motion_history[-self.motion_window_frames:]
            candidate["motion_history"] = motion_history
            raw_motion_offset = normalized_offset(
                motion_history[-1],
                motion_history[0] if len(motion_history) >= 2 else None,
                (frame_w, frame_h),
            )
            candidate["motion_offset"] = max(
                0.0,
                raw_motion_offset - self.motion_jitter_deadzone,
            )
            display_detections.append(candidate)
            if track_id is None:
                continue
            track_cache[cache_key] = candidate.copy()
            current_detections.append(candidate)
        self.preview_detections = self._merge_preview_detections(display_detections, tracker_boxes)
        return display_detections, current_detections


class OpenVocabularyTargetManager:
    """On-demand YOLOE grounding with a cheap tracker between re-localizations."""

    def __init__(
        self,
        config: dict[str, Any],
        frame_size: tuple[int, int],
        device: str = "cpu",
    ):
        self.config = config
        self.frame_size = frame_size
        self.device = str(device or "cpu")
        self.enabled = bool(config.get("enabled", True))
        self.model_ref = str(config.get("path") or "model/yoloe-26n-seg.pt")
        self.download_name = str(config.get("download_name") or "yoloe-26n-seg.pt")
        self.text_model_ref = str(
            config.get("text_model_path") or "model/mobileclip2_b.ts"
        )
        self.relocate_interval_frames = max(
            1, int(config.get("relocate_interval_frames", 8))
        )
        self.confidence = float(config.get("confidence", 0.18))
        self.iou = float(config.get("iou_threshold", 0.45))
        self.image_size = int(config.get("image_size", 640))
        self.max_detections = int(config.get("max_detections", 20))
        self.embedding_cache_size = max(
            1, int(config.get("embedding_cache_size", 16))
        )
        self.prompt_expansions = dict(config.get("prompt_expansions", {}))
        self.prompt_agnostic_nms = bool(config.get("prompt_agnostic_nms", True))
        self.prompt_candidate_dedupe_iou = min(
            1.0,
            max(0.0, float(config.get("prompt_candidate_dedupe_iou", 0.65))),
        )
        self.candidate_confirm_frames = max(
            1, int(config.get("candidate_confirm_frames", 2))
        )
        self.candidate_score_margin = max(
            0.0, float(config.get("candidate_score_margin", 0.08))
        )
        self.candidate_match_iou = min(
            1.0, max(0.0, float(config.get("candidate_match_iou", 0.25)))
        )
        self.reference_iou_weight = max(
            0.0, float(config.get("reference_iou_weight", 0.6))
        )
        self.held_reference_min_score = min(
            1.0,
            max(0.0, float(config.get("held_reference_min_score", 0.15))),
        )
        self.relocalize_max_center_distance_norm = max(
            0.01,
            float(config.get("relocalize_max_center_distance_norm", 0.25)),
        )
        self.relocalize_min_iou = min(
            1.0,
            max(0.0, float(config.get("relocalize_min_iou", 0.02))),
        )
        self.max_relocalize_misses = max(
            1, int(config.get("max_relocalize_misses", 2))
        )
        self.max_tracker_unconfirmed_s = max(
            0.0, float(config.get("max_tracker_unconfirmed_s", 0.8))
        )
        self.tracker_factory = tracker_factory()
        self.model: Any = None
        self.query: str | None = None
        self.applied_query: str | None = None
        self.applied_prompts: tuple[str, ...] | None = None
        self.text_embedding_cache: collections.OrderedDict[tuple[str, ...], Any] = (
            collections.OrderedDict()
        )
        self.last_error: str | None = None
        self.last_error_at = 0.0
        self.last_relocalize_frame = -10**9
        self.last_candidate: dict[str, Any] | None = None
        self.tracker: Any = None
        self.pending_candidate_bbox: tuple[int, int, int, int] | None = None
        self.pending_candidate_frames = 0
        self.consecutive_relocalize_misses = 0
        self.last_grounded_at = 0.0
        self.last_diagnostics: dict[str, Any] = {"state": "inactive"}
        self.track_id = 900000

    @property
    def active(self) -> bool:
        return bool(self.query)

    @property
    def grounding_prompts(self) -> tuple[str, ...]:
        return resolve_grounding_prompts(self.query, self.prompt_expansions)

    def _diagnostic_query(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "grounding_prompts": list(self.grounding_prompts),
        }

    def set_query(self, query: str | None) -> None:
        normalized = str(query or "").strip()
        self.query = normalized or None
        self.last_candidate = None
        self.tracker = None
        self.pending_candidate_bbox = None
        self.pending_candidate_frames = 0
        self.consecutive_relocalize_misses = 0
        self.last_grounded_at = 0.0
        self.last_relocalize_frame = -10**9
        self.last_diagnostics = {
            "state": "waiting" if self.query else "inactive",
            **self._diagnostic_query(),
        }
        if self.query:
            print(
                f"[YOLOE] query={self.query!r} "
                f"prompts={list(self.grounding_prompts)!r}",
                flush=True,
            )

    def clear(self) -> None:
        self.set_query(None)

    def _handle_relocalize_miss(
        self,
        *,
        state: str,
        reason: str,
        candidate_count: int,
    ) -> None:
        """Allow brief tracker continuity, then revoke unverified geometry."""

        if self.last_candidate is not None:
            self.consecutive_relocalize_misses += 1
        elapsed_s = (
            time.monotonic() - self.last_grounded_at
            if self.last_grounded_at > 0.0
            else 0.0
        )
        expired = bool(
            self.last_candidate is not None
            and (
                self.consecutive_relocalize_misses
                >= self.max_relocalize_misses
                or (
                    self.max_tracker_unconfirmed_s > 0.0
                    and elapsed_s >= self.max_tracker_unconfirmed_s
                )
            )
        )
        if expired:
            self.tracker = None
            self.last_candidate = None
            self.pending_candidate_bbox = None
            self.pending_candidate_frames = 0
        self.last_diagnostics = {
            "state": "lost" if expired else state,
            **self._diagnostic_query(),
            "candidate_count": int(candidate_count),
            "tracker_preserved": bool(self.tracker is not None),
            "reason": reason,
            "consecutive_relocalize_misses": self.consecutive_relocalize_misses,
            "max_relocalize_misses": self.max_relocalize_misses,
            "unconfirmed_s": round(elapsed_s, 4),
        }

    def _resolve_model_ref(self) -> str:
        path = Path(self.model_ref)
        if not path.is_absolute():
            path = ROOT / path
        return str(path) if path.exists() else self.download_name

    def _ensure_model(self) -> bool:
        if self.model is not None:
            return True
        if not self.enabled:
            self._record_error("YOLOE is disabled")
            return False
        try:
            from ultralytics import YOLOE
        except ImportError as exc:
            self._record_error(f"YOLOE import failed: {exc}")
            return False
        try:
            self.model = YOLOE(self._resolve_model_ref(), verbose=False)
            try:
                self.model.to(self.device)
            except Exception as exc:
                if not self.device.startswith("cuda"):
                    raise
                print(
                    f"[YOLOE] accelerator_fallback from={self.device} to=cpu "
                    f"reason={str(exc)!r}",
                    flush=True,
                )
                self.device = "cpu"
                self.model.to(self.device)
            print(
                f"[YOLOE] loaded model={self.model_ref} device={self.device}",
                flush=True,
            )
            return True
        except Exception as exc:
            self._record_error(
                f"YOLOE model unavailable ({self.model_ref}); "
                f"download {self.download_name} or check network/license: {exc}"
            )
            return False

    def _set_text_query(self) -> bool:
        if not self.query or self.model is None:
            return False
        prompts = self.grounding_prompts
        if not prompts:
            return False
        if self.applied_prompts == prompts:
            return True
        # Some focused tests inject an already-configured fake model using the
        # legacy marker. Keep that narrow compatibility for a single prompt.
        if (
            self.applied_prompts is None
            and self.applied_query == self.query
            and prompts == (self.query,)
        ):
            return True
        text_model_path = Path(self.text_model_ref)
        if not text_model_path.is_absolute():
            text_model_path = ROOT / text_model_path
        if not text_model_path.is_file():
            self._record_error(f"YOLOE text encoder is missing: {text_model_path}")
            return False
        try:
            cached_embedding = self.text_embedding_cache.pop(prompts, None)
            if cached_embedding is None:
                with _TEXT_MODEL_CWD_LOCK:
                    previous_cwd = Path.cwd()
                    try:
                        os.chdir(text_model_path.parent)
                        embedding = self.model.get_text_pe(list(prompts))
                    finally:
                        os.chdir(previous_cwd)
                cached_embedding = (
                    embedding.detach().cpu()
                    if hasattr(embedding, "detach")
                    else embedding
                )
            self.text_embedding_cache[prompts] = cached_embedding
            while len(self.text_embedding_cache) > self.embedding_cache_size:
                self.text_embedding_cache.popitem(last=False)
            embedding = cached_embedding
            try:
                device = next(self.model.model.parameters()).device
                if hasattr(embedding, "to"):
                    embedding = embedding.to(device)
            except (AttributeError, StopIteration, TypeError):
                pass
            self.model.set_classes(list(prompts), embeddings=embedding)
        except Exception as exc:
            self._record_error(f"query={self.query!r} text embedding failed: {exc}")
            return False
        self.applied_query = self.query
        self.applied_prompts = prompts
        self.last_error = None
        return True

    def _record_error(self, message: str) -> None:
        now = time.monotonic()
        if message != self.last_error or now - self.last_error_at > 10.0:
            print(f"[YOLOE] {message}", flush=True)
        self.last_error = message
        self.last_error_at = now

    def _create_tracker(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> Any:
        if self.tracker_factory is None:
            return None
        x1, y1, x2, y2 = bbox
        tracker = self.tracker_factory()
        try:
            initialized = tracker.init(
                frame,
                (
                    float(x1),
                    float(y1),
                    float(max(1, x2 - x1)),
                    float(max(1, y2 - y1)),
                ),
            )
            return None if initialized is False else tracker
        except Exception as exc:
            self._record_error(f"OpenCV tracker initialization failed: {exc}")
            return None

    def _track_candidate(
        self,
        frame: np.ndarray,
        frame_index: int,
    ) -> dict[str, Any] | None:
        if self.tracker is None or self.last_candidate is None:
            return None
        previous_bbox = self.last_candidate.get("bbox")
        previous_mask = self.last_candidate.get("mask_polygon")
        try:
            ok, box = self.tracker.update(frame)
        except Exception as exc:
            self._record_error(f"OpenCV tracker update failed: {exc}")
            self.tracker = None
            return None
        if not ok or box is None:
            self.tracker = None
            return None
        x, y, width, height = [int(round(value)) for value in box]
        frame_w, frame_h = self.frame_size
        x1 = max(0, min(frame_w, x))
        y1 = max(0, min(frame_h, y))
        x2 = max(x1 + 1, min(frame_w, x + max(1, width)))
        y2 = max(y1 + 1, min(frame_h, y + max(1, height)))
        candidate = dict(self.last_candidate)
        candidate.pop("ray_score", None)
        candidate.pop("ray_mask_hit", None)
        candidate.pop("ray_hit", None)
        candidate.pop("ray_hit_source", None)
        candidate.pop("ray_hit_distance_norm", None)
        candidate.update(
            {
                "bbox": (x1, y1, x2, y2),
                "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                "area": max(1, (x2 - x1) * (y2 - y1)),
                "source": "yoloe_tracker",
                # A successful tracker update is a current-frame visual
                # observation. ``fresh=False`` is reserved for a cached box
                # used only during re-association after the target vanished.
                "fresh": True,
                "last_seen_frame": frame_index,
            }
        )
        if previous_mask is not None and previous_bbox is not None:
            tracked_mask = transform_mask_polygon(
                previous_mask,
                previous_bbox,
                candidate["bbox"],
                self.frame_size,
            )
            if tracked_mask is not None:
                candidate["mask_polygon"] = tracked_mask
                candidate["mask_source"] = "tracker_affine"
            else:
                candidate.pop("mask_polygon", None)
                candidate.pop("mask_source", None)
        self.last_candidate = candidate
        return candidate

    def _relocalize(
        self,
        frame: np.ndarray,
        frame_index: int,
        reference_bbox: tuple[int, int, int, int] | None = None,
        held_reference_bbox_norm: list[float] | tuple[float, ...] | None = None,
        hand_references: list[tuple[Any, list[float] | tuple[float, ...]]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.query or not self._ensure_model():
            return None
        self.last_relocalize_frame = frame_index
        try:
            if not self._set_text_query():
                return None
            predict_options = {
                "conf": self.confidence,
                "iou": self.iou,
                "imgsz": self.image_size,
                "max_det": self.max_detections,
                "agnostic_nms": self.prompt_agnostic_nms,
                "verbose": False,
            }
            try:
                results = self.model.predict(
                    frame,
                    device=self.device,
                    **predict_options,
                )
            except Exception as exc:
                if not self.device.startswith("cuda"):
                    raise
                failed_device = self.device
                print(
                    f"[YOLOE] accelerator_fallback from={failed_device} "
                    f"to=cpu reason={str(exc)!r}",
                    flush=True,
                )
                self.device = "cpu"
                self.model.to(self.device)
                # Re-apply embeddings on the new device before the one CPU
                # retry. Cached embeddings are stored on CPU by design.
                self.applied_query = None
                self.applied_prompts = None
                if not self._set_text_query():
                    raise RuntimeError(self.last_error or "YOLOE CPU text setup failed")
                results = self.model.predict(
                    frame,
                    device=self.device,
                    **predict_options,
                )
        except Exception as exc:
            self._record_error(f"query={self.query!r} inference failed: {exc}")
            self._handle_relocalize_miss(
                state="miss",
                reason="inference_failed",
                candidate_count=0,
            )
            return None
        candidates = parse_ultralytics_detections(
            results[0] if results else None,
            self.query,
            "yoloe",
            self.frame_size,
            self.track_id,
        )
        candidates = deduplicate_prompt_candidates(
            candidates,
            self.prompt_candidate_dedupe_iou,
        )
        if not candidates:
            self._handle_relocalize_miss(
                state="miss",
                reason="no_candidates",
                candidate_count=0,
            )
            return None
        references = hand_references if hand_references is not None else (
            [("primary", held_reference_bbox_norm)] if held_reference_bbox_norm is not None else None
        )
        if references is not None:
            held_candidates = held_reference_candidates(candidates,
                hand_references=references, minimum_score=self.held_reference_min_score,
                frame_size=self.frame_size)
            if not held_candidates:
                self._handle_relocalize_miss(
                    state="miss",
                    reason="no_held_candidates",
                    candidate_count=len(candidates),
                )
                self.last_diagnostics.update(
                    {
                        "reference": "held_by_hand",
                        "held_reference_min_score": self.held_reference_min_score,
                    }
                )
                return None
            candidates = held_candidates
        ranked = sorted(
            (
                (
                    item,
                    (
                        float(item.get("held_reference_score", 0.0))
                        if references is not None
                        else float(item.get("confidence", 0.0))
                        + (
                            bbox_iou(item["bbox"], reference_bbox)
                            * self.reference_iou_weight
                            if reference_bbox is not None
                            else 0.0
                        )
                    ),
                )
                for item in candidates
            ),
            key=lambda pair: (
                pair[1],
                float(pair[0].get("confidence", 0.0)),
            ),
            reverse=True,
        )
        if self.last_candidate is not None:
            continuity_bbox = self.last_candidate.get("bbox")
            continuity_center = self.last_candidate.get("center")
            if continuity_bbox is not None and continuity_center is not None:
                continuous_ranked = [
                    (item, score)
                    for item, score in ranked
                    if bbox_iou(item["bbox"], continuity_bbox)
                    >= self.relocalize_min_iou
                    or normalized_offset(
                        item["center"],
                        continuity_center,
                        self.frame_size,
                    )
                    <= self.relocalize_max_center_distance_norm
                ]
                if not continuous_ranked:
                    self._handle_relocalize_miss(
                        state="reacquiring",
                        reason="relocalization_candidates_too_far",
                        candidate_count=len(ranked),
                    )
                    return None
                ranked = continuous_ranked
        candidate, best_score = ranked[0]
        score_margin = (
            float(best_score - ranked[1][1]) if len(ranked) > 1 else None
        )
        diagnostic_candidates = [
            {
                "bbox": list(item["bbox"]),
                "confidence": round(float(item.get("confidence", 0.0)), 4),
                "score": round(float(score), 4),
                "grounded_label": item.get("class"),
                "grounded_labels": item.get("grounded_labels", []),
                "held_reference_score": item.get("held_reference_score"),
            }
            for item, score in ranked[:5]
        ]

        # Once a query target exists, spatial continuity owns the identity and
        # confidence changes cannot move it to another same-query object.  At
        # initial acquisition, however, similar candidates remain ambiguous
        # instead of choosing one randomly.
        if self.last_candidate is None:
            if score_margin is not None and score_margin < self.candidate_score_margin:
                self.pending_candidate_bbox = None
                self.pending_candidate_frames = 0
                self.last_diagnostics = {
                    "state": "ambiguous",
                    **self._diagnostic_query(),
                    "reference": (
                        "held_by_hand"
                        if held_reference_bbox_norm is not None
                        else None
                    ),
                    "candidate_count": len(ranked),
                    "candidates": diagnostic_candidates,
                    "score_margin": round(score_margin, 4),
                    "required_score_margin": self.candidate_score_margin,
                }
                return None
            if (
                self.pending_candidate_bbox is not None
                and bbox_iou(candidate["bbox"], self.pending_candidate_bbox)
                >= self.candidate_match_iou
            ):
                self.pending_candidate_frames += 1
            else:
                self.pending_candidate_bbox = candidate["bbox"]
                self.pending_candidate_frames = 1
            if self.pending_candidate_frames < self.candidate_confirm_frames:
                self.last_diagnostics = {
                    "state": "acquiring",
                    **self._diagnostic_query(),
                    "reference": (
                        "held_by_hand"
                        if held_reference_bbox_norm is not None
                        else None
                    ),
                    "candidate_count": len(ranked),
                    "candidates": diagnostic_candidates,
                    "candidate_confirm_frames": self.pending_candidate_frames,
                    "required_confirm_frames": self.candidate_confirm_frames,
                    "score_margin": round(score_margin, 4) if score_margin is not None else None,
                }
                return None

        if self.last_candidate is None:
            self.track_id += 1
        candidate["track_id"] = (
            self.last_candidate.get("track_id")
            if self.last_candidate is not None
            else self.track_id
        )
        candidate["query"] = self.query
        candidate["query_label"] = self.query
        candidate["grounded_label"] = str(candidate.get("class") or self.query)
        candidate["grounding_prompts"] = list(self.grounding_prompts)
        candidate["query_match_score"] = round(float(candidate["confidence"]), 4)
        candidate["last_seen_frame"] = frame_index
        self.last_candidate = candidate
        self.tracker = self._create_tracker(frame, candidate["bbox"])
        self.consecutive_relocalize_misses = 0
        self.last_grounded_at = time.monotonic()
        self.pending_candidate_bbox = None
        self.pending_candidate_frames = 0
        self.last_diagnostics = {
            "state": "tracking",
            **self._diagnostic_query(),
            "candidate_count": len(ranked),
            "track_id": candidate["track_id"],
            "grounded_label": candidate["grounded_label"],
            "grounded_labels": candidate.get("grounded_labels", []),
            "score_margin": round(score_margin, 4) if score_margin is not None else None,
        }
        return candidate

    def update(
        self,
        frame: np.ndarray,
        frame_index: int,
        reference_bbox: tuple[int, int, int, int] | None = None,
        held_reference_bbox_norm: list[float] | tuple[float, ...] | None = None,
        held_reference_required: bool = False,
        hand_references: list[tuple[Any, list[float] | tuple[float, ...]]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.active:
            return None
        references = hand_references if hand_references is not None else (
            [("primary", held_reference_bbox_norm)] if held_reference_bbox_norm is not None else None
        )
        if held_reference_required and not references:
            # A held-object query has no valid spatial reference until the hand
            # landmarks are available.  Do not ground a scene object and let it
            # become the identity that a later hand frame must displace.
            self.tracker = None
            self.last_candidate = None
            self.pending_candidate_bbox = None
            self.pending_candidate_frames = 0
            self.consecutive_relocalize_misses = 0
            self.last_grounded_at = 0.0
            self.last_relocalize_frame = -10**9
            self.last_diagnostics = {
                "state": "waiting_for_hand",
                **self._diagnostic_query(),
                "reference": "held_by_hand",
                "reason": "hand_reference_missing",
                "tracker_preserved": False,
            }
            return None
        if (
            frame_index - self.last_relocalize_frame
            >= self.relocate_interval_frames
        ):
            candidate = self._relocalize(
                frame,
                frame_index,
                reference_bbox,
                held_reference_bbox_norm,
                hand_references=references,
            )
            if candidate is not None:
                return candidate
        candidate = self._track_candidate(frame, frame_index)
        if candidate is not None and references is not None:
            held = held_reference_candidates([candidate], hand_references=references,
                minimum_score=self.held_reference_min_score, frame_size=self.frame_size)
            if not held:
                self.last_diagnostics = {"state": "waiting_for_hand", **self._diagnostic_query(),
                    "reference": "held_by_hand", "reason": "hand_contact_lost"}
                return None
            candidate = held[0]
            self.last_candidate = candidate
        return candidate
