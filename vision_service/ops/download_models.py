"""Check (default) or download the model files referenced by ``config/vision.json``.

    python -m vision_service.ops.download_models            # report what is missing
    python -m vision_service.ops.download_models --download # fetch missing files

Model weights are not in git.  setup_windows.bat and the start scripts run
``--download``, so a fresh checkout fetches everything it needs.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from vision_service.config import load_vision, project_path

SOURCES = {
    "yolo26n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    "yolo26s.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "gesture_recognizer.task":
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
    "enet_b2_7.onnx":
        "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b2_7.onnx",
}


def required_files() -> list[tuple[Path, str | None]]:
    config = load_vision()
    files: list[tuple[Path, str | None]] = [(project_path(config.person_detector.model), None)]
    if config.face.backend == "opencv_sface":
        for key in ("detector_model", "recognizer_model"):
            files.append((project_path(config.face.opencv_sface[key]), None))
    if config.gesture.enabled:
        files.append((project_path(config.gesture.model), None))
    if config.expression.get("enabled"):
        files.append((project_path(config.expression["model_path"]), config.expression.get("model_sha256")))
    return files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download missing files")
    args = parser.parse_args(argv)
    missing = 0
    for path, expected in required_files():
        if path.is_file():
            if expected and sha256(path).lower() != expected.lower():
                print(f"[BAD]  {path} sha256 mismatch")
                missing += 1
            else:
                print(f"[OK]   {path}")
            continue
        url = SOURCES.get(path.name)
        if not args.download or url is None:
            print(f"[MISS] {path}" + (f"  <- {url}" if url else "  (no known source)"))
            missing += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            print(f"[GET]  {url}")
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if expected and sha256(temporary).lower() != expected.lower():
                raise RuntimeError("sha256 mismatch")
            temporary.replace(path)
            print(f"[OK]   {path}")
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            print(f"[FAIL] {path}: {exc}")
            missing += 1
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
