"""Shared LiveKit camera command and read-only configuration preflight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping


ROOT = Path(__file__).resolve().parents[1]


def _value(environment: Mapping[str, str], *keys: str, default: str = "") -> str:
    return next(
        (
            str(environment[key]).strip()
            for key in keys
            if str(environment.get(key, "")).strip()
        ),
        default,
    )


def _configured_camera() -> dict:
    path = ROOT / "unified_runtime/config.json"
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")).get("camera", {}))


def livekit_settings(environment: Mapping[str, str] | None = None) -> dict[str, str]:
    environment = os.environ if environment is None else environment
    configured = _configured_camera()
    return {
        "url": _value(
            environment,
            "LIVEKIT_URL",
            default=str(configured.get("url") or "ws://192.168.1.13:7880"),
        ),
        "room": _value(
            environment,
            "LIVEKIT_ROOM",
            default=str(configured.get("room") or "robot-test"),
        ),
        "source_identity": _value(
            environment,
            "LIVEKIT_SOURCE_IDENTITY",
            default=str(configured.get("source_identity") or "camera-a"),
        ),
        "track_name": _value(
            environment,
            "LIVEKIT_TRACK_NAME",
            default=str(configured.get("track_name") or "native-source"),
        ),
        "receiver_identity": _value(
            environment,
            "LIVEKIT_RECEIVER_IDENTITY",
            default=str(configured.get("receiver_identity") or ""),
        ),
    }


def camera_room_url(environment: Mapping[str, str] | None = None) -> str:
    """Compatibility name retained for supervisor callers."""

    return livekit_settings(environment)["url"]


def camera_command(
    environment: Mapping[str, str] | None = None,
    *,
    python: str | None = None,
) -> list[str]:
    environment = os.environ if environment is None else environment
    livekit = livekit_settings(environment)
    command = [
        python or str(ROOT / ".venv-camera/Scripts/python.exe"),
        "-u",
        str(ROOT / "sender.py"),
        "--url",
        livekit["url"],
        "--room",
        livekit["room"],
        "--identity",
        livekit["source_identity"],
        "--track-name",
        livekit["track_name"],
        "--camera",
        _value(environment, "VISION_CAMERA_INDEX", "CAMERA_INDEX", default="0"),
        "--camera-name",
        _value(environment, "VISION_CAMERA_NAME", "CAMERA_NAME", default=""),
        "--width",
        _value(environment, "VISION_WIDTH", "WIDTH", default="1920"),
        "--height",
        _value(environment, "VISION_HEIGHT", "HEIGHT", default="1080"),
        "--fps",
        _value(environment, "VISION_FPS", "FPS", default="30"),
        "--capture-mode",
        _value(environment, "VISION_CAPTURE_MODE", "CAPTURE_MODE", default="ffmpeg_mjpeg"),
        "--ffmpeg-exe",
        _value(environment, "FFMPEG_EXE", default="ffmpeg"),
        "--ffmpeg-rtbufsize",
        _value(environment, "FFMPEG_RTBUFSIZE", default="8M"),
        "--max-bitrate",
        _value(environment, "LIVEKIT_MAX_BITRATE", default="20"),
    ]
    if _value(environment, "LIVEKIT_SENDER_PREVIEW", default="0") == "1":
        command.append("--preview")
    return command


def inspect_camera_dependencies(
    environment: Mapping[str, str] | None = None,
    **_unused,
) -> dict:
    settings = livekit_settings(environment)
    environment = os.environ if environment is None else environment
    valid_url = settings["url"].lower().startswith(("ws://", "wss://"))
    capture_mode = _value(
        environment, "VISION_CAPTURE_MODE", "CAPTURE_MODE", default="ffmpeg_mjpeg"
    )
    if capture_mode not in {"ffmpeg_mjpeg", "opencv"}:
        raise ValueError("capture mode must be ffmpeg_mjpeg or opencv")
    requested_ffmpeg = _value(environment, "FFMPEG_EXE", default="ffmpeg")
    ffmpeg = shutil.which(requested_ffmpeg) if capture_mode == "ffmpeg_mjpeg" else None
    ready = (
        valid_url
        and bool(settings["room"] and settings["source_identity"])
        and (capture_mode != "ffmpeg_mjpeg" or ffmpeg is not None)
    )
    return {
        "ready": ready,
        "transport": "livekit",
        "capture_mode": capture_mode,
        "ffmpeg": ffmpeg,
        "requested_ffmpeg": requested_ffmpeg,
        "url": settings["url"],
        "room": settings["room"],
        "source_identity": settings["source_identity"],
    }


def check_camera_dependencies(environment: Mapping[str, str] | None = None) -> bool:
    report = inspect_camera_dependencies(environment)
    if not report["ready"]:
        if report["capture_mode"] == "ffmpeg_mjpeg" and not report["ffmpeg"]:
            print(
                f"[ERROR] FFmpeg MJPEG capture requires executable: "
                f"{report['requested_ffmpeg']}",
                flush=True,
            )
            return False
        print(
            "[ERROR] LiveKit camera configuration requires ws/wss URL, room, and source identity.",
            flush=True,
        )
        return False
    print(
        f"[CAMERA_CHECK] transport=livekit capture={report['capture_mode']} "
        f"ffmpeg={report['ffmpeg'] or 'not required'} url={report['url']} "
        f"room={report['room']} identity={report['source_identity']}; no camera opened",
        flush=True,
    )
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("list", "test", "once"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate LiveKit configuration without opening camera or network",
    )
    args = parser.parse_args(argv)
    if not check_camera_dependencies():
        return 1
    if args.check:
        return 0
    if args.mode == "list":
        import cv2

        for index in range(8):
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            try:
                print(f"index={index} opened={capture.isOpened()}")
            finally:
                capture.release()
        return 0
    command = camera_command(python=sys.executable)
    if args.mode == "test":
        command.append("--probe-only")
    print("[LIVEKIT_CAMERA] " + subprocess.list2cmdline(command), flush=True)
    try:
        while True:
            result = subprocess.call(command)
            if args.mode in {"once", "test"}:
                return result
            delay = max(
                0.1,
                float(_value(os.environ, "RECONNECT_DELAY_S", default="2")),
            )
            print(
                f"[LIVEKIT_CAMERA] sender exited code={result}; retry in {delay:g}s",
                flush=True,
            )
            time.sleep(delay)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
