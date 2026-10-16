"""YOLO person and object detection with ByteTrack IDs, run on every frame."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

from vision_service.config import PersonDetectorConfig, project_path
from vision_service.types import Box, Detection

logger = logging.getLogger(__name__)


def resolve_device(configured: str, cuda_available: bool) -> str:
    value = str(configured or "auto").strip().lower()
    if value == "auto":
        return "cuda:0" if cuda_available else "cpu"
    if value.startswith("cuda") and not cuda_available:
        logger.warning("person detector: CUDA requested but unavailable, using CPU")
        return "cpu"
    return value


def _default_model_factory(model_ref: str) -> Any:
    # Never let Ultralytics pip-install packages into the deployment at runtime.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import cv2
    from ultralytics import YOLO

    # Importing Ultralytics calls cv2.setNumThreads(0) (meant for PyTorch DataLoader workers,
    # which we never use).  That leaves YuNet/SFace single-threaded and the face stage 2-3x
    # slower, so give OpenCV back its default thread count.
    cv2.setNumThreads(-1)
    return YOLO(model_ref, verbose=False)


class PersonDetector:
    """Returns tracked people and allow-listed objects in the input image's pixels."""

    def __init__(self, config: PersonDetectorConfig, *,
                 model_factory: Callable[[str], Any] = _default_model_factory,
                 cuda_available: bool | None = None) -> None:
        self.config = config
        if cuda_available is None:
            try:
                import torch

                cuda_available = bool(torch.cuda.is_available())
            except Exception:
                cuda_available = False
        self.device = resolve_device(config.device, cuda_available)
        path = project_path(config.model)
        self.model = model_factory(str(path) if path.exists() else Path(config.model).name)
        names = self.model.names
        self.names = {int(key): str(value).lower() for key, value in
                      (names.items() if isinstance(names, dict) else enumerate(names))}
        by_name = {value: key for key, value in self.names.items()}
        if "person" not in by_name:
            raise ValueError("person detector model has no 'person' class")
        self.person_class = by_name["person"]
        unknown = sorted(set(config.object_classes) - set(by_name))
        if unknown:
            raise ValueError(f"person_detector.object_classes not in model: {unknown}")
        self.object_classes = {by_name[name] for name in config.object_classes}
        self._fell_back = False

    def _track(self, image: Any) -> Any:
        return self.model.track(
            image, persist=True, verbose=False, device=self.device,
            conf=min(self.config.confidence, self.config.object_min_confidence),
            imgsz=self.config.image_size, tracker=self.config.tracker,
            classes=sorted({self.person_class, *self.object_classes}),
        )

    def detect(self, image: Any) -> tuple[list[Detection], list[Detection]]:
        try:
            results = self._track(image)
        except Exception as exc:
            if self._fell_back or not self.device.startswith("cuda"):
                raise
            logger.warning("person detector CUDA failure, retrying on CPU: %s", exc)
            self._fell_back = True
            self.device = "cpu"
            results = self._track(image)
        boxes = results[0].boxes if results else None
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return [], []
        xyxy = boxes.xyxy.cpu().numpy()
        confidence = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int)
        people: list[Detection] = []
        objects: list[Detection] = []
        for row, conf, cls, track_id in zip(xyxy, confidence, classes, track_ids):
            label = self.names.get(int(cls), str(cls))
            detection = Detection(label, Box.from_xyxy(row), float(conf), int(track_id))
            if cls == self.person_class and conf >= self.config.confidence:
                people.append(detection)
            elif cls in self.object_classes and conf >= self.config.object_min_confidence:
                objects.append(detection)
        return people, objects
