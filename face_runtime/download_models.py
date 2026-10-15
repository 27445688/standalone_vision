"""Download or check the backend selected in ``face_runtime/config.json``.

InsightFace may download its package on first load.  The bundled OpenCV
YuNet/SFace backend is only checked because its two ONNX files are shipped with
the project.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import build_face_backend, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/check the selected face backend")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    args = parser.parse_args()
    config = load_config(Path(args.config))
    backend = build_face_backend(config)
    try:
        backend.load()
    except Exception as exc:
        print(f"[FACE_MODEL] download/check failed: {exc}")
        return 1
    print(
        f"[FACE_MODEL] ready backend={backend.backend_id} "
        f"name={backend.model_name} root={backend.model_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
