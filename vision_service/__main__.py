"""Run the vision service:  python -m vision_service [--robot A] [--check]"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import signal
import sys

from vision_service.config import DEFAULT_DEPLOYMENT, DEFAULT_VISION, ConfigError, load_deployment, load_vision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="vision_service", description="Robot vision service")
    parser.add_argument("--robot", help="robot id in config/deployment.json (default: its 'robot' field)")
    parser.add_argument("--deployment", default=str(DEFAULT_DEPLOYMENT))
    parser.add_argument("--vision", default=str(DEFAULT_VISION))
    parser.add_argument("--source", choices=["livekit", "camera", "file"], default="livekit",
                        help="livekit (default), a local camera, or a video file")
    parser.add_argument("--file", help="video file for --source file")
    parser.add_argument("--width", type=int, help="--source camera: requested width (default: camera.width)")
    parser.add_argument("--height", type=int, help="--source camera: requested height (default: camera.height)")
    parser.add_argument("--fps", type=int, help="--source camera: requested fps (default: camera.fps)")
    parser.add_argument("--preview", action="store_true",
                        help="open the preview window even when config preview.enabled is false")
    parser.add_argument("--headless", action="store_true", help="never open the preview window")
    parser.add_argument("--check", action="store_true", help="load configs and models, probe LM Studio, then exit")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args(argv)


def with_camera_overrides(deployment, args: argparse.Namespace):
    """Apply --width/--height/--fps on top of the camera section of deployment.json."""
    overrides = {key: getattr(args, key) for key in ("width", "height", "fps") if getattr(args, key)}
    if not overrides:
        return deployment
    return dataclasses.replace(deployment, camera=dataclasses.replace(deployment.camera, **overrides))


def check(deployment, config) -> int:
    import cv2

    from vision_service.config import project_path
    from vision_service.description.vlm_client import LMStudioClient
    from vision_service.perception.face_models import build_face_backend
    from vision_service.perception.person_detector import PersonDetector

    log = logging.getLogger("check")
    log.info("robot=%s perception=%s description=%s http_port=%s livekit=%s identity=%s",
             deployment.robot_id, deployment.room_url("perception"), deployment.room_url("description"),
             deployment.robot.http_port, deployment.livekit.url, deployment.robot.camera_identity)
    face = config.face
    backend = build_face_backend(face.backend, face.opencv_sface, face.insightface).load()
    detector = PersonDetector(config.person_detector)
    log.info("face=%s/%s person_detector=%s", backend.backend_id, backend.accelerator, detector.device)
    if config.expression.get("enabled"):
        from vision_service.perception.expression import FaceExpressionRuntime

        expression = FaceExpressionRuntime(config.expression, project_root=project_path("."))
        if not expression.available:
            log.error("expression model unavailable: %s (fetch it with: "
                      "python -m vision_service.ops.download_models --download)", expression.last_error)
            return 1
    if config.gesture.enabled:
        from vision_service.perception.gesture import GestureStage

        GestureStage(config.gesture).close()
    if config.intent.enabled:
        cloud = deployment.cloud_vlm
        log.info("vision.intent: listening on %s, cloud model %s, %s %s", deployment.room_url("main"), cloud.model,
                 cloud.api_key_env, "is set" if deployment.secret(cloud.api_key_env)
                 else "is NOT set (cloud requests will use the local model)")
    if config.description.enabled:
        client = LMStudioClient(cv2, deployment.lm_studio.url, deployment.lm_studio.model,
                                api_token=deployment.secret(deployment.lm_studio.api_token_env))
        try:
            log.info("lm_studio=%s", client.check())
        except Exception as exc:  # non-critical: descriptions fall back to perception facts
            log.warning("LM Studio not ready (descriptions will use perception-only facts): %s", exc)
    log.info("check passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        deployment = with_camera_overrides(load_deployment(args.deployment, args.robot), args)
        config = load_vision(args.vision)
        if config.intent.enabled and "main" not in deployment.channels:
            raise ConfigError('vision.intent is on (vision.json intent.enabled) but deployment.json channels has '
                              'no "main"; add "main": "reb_main" or set intent.enabled to false')
    except ConfigError as exc:
        logging.getLogger("config").error("%s", exc)
        return 2
    port = deployment.robot.http_port
    from vision_service.api.http_server import port_available

    if not port_available(deployment.http.host, port):
        from vision_service.ops.stop import port_owner

        owner = port_owner(port)
        if owner:
            logging.getLogger("config").error("HTTP port %s is held by %s", port, owner)
        logging.getLogger("config").error(
            "HTTP port %s is already in use, most likely by another vision service (start_stream / "
            "start_camera_dev / supervised). Stop it first: scripts\\stop_windows.bat "
            "(or: netstat -ano | findstr :%s, then taskkill /PID <pid> /F)", port, port)
        return 3
    if args.check:
        return check(deployment, config)

    from vision_service.app import build

    app = build(deployment, config, source=args.source, file=args.file, headless=args.headless,
                show_preview=args.preview)

    def stop(*_args) -> None:
        app.stop_requested = True

    for name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)
    try:
        app.run(args.max_frames)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
