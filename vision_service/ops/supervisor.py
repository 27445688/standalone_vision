"""Unattended launcher: keeps the vision service (and optionally the camera sender) running.

    python -m vision_service.ops.supervisor [--robot A] [--with-camera]

Children restart with exponential backoff (2 s up to 60 s) and are never given
up on: description problems no longer exit the vision service, so there is no
non-critical child that could take the others down.  The vision service is
also restarted when its main loop stops making progress (``/health``
``loop_age_ms``) or its HTTP endpoint is unreachable for ``--hang-timeout``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError
from urllib.request import urlopen

from vision_service.config import DEFAULT_DEPLOYMENT, PROJECT_ROOT, load_deployment, load_vision, project_path

logger = logging.getLogger("supervisor")
MAX_LOG_BYTES = 10 * 1024 * 1024


@dataclass
class Child:
    name: str
    command: list[str]
    process: subprocess.Popen | None = None
    restarts: int = 0
    next_start: float = 0.0
    log: object = field(default=None, repr=False)


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":  # also ends the FFmpeg grandchild of the camera sender
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, timeout=5,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def backoff(restarts: int) -> float:
    return min(60.0, 2.0 ** max(1, restarts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot")
    parser.add_argument("--deployment", default=str(DEFAULT_DEPLOYMENT))
    parser.add_argument("--with-camera", action="store_true", help="also run the camera sender on this machine")
    parser.add_argument("--hang-timeout", type=float, default=90.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    deployment = load_deployment(args.deployment, args.robot)
    robot = ["--robot", deployment.robot_id, "--deployment", args.deployment]
    children = [Child("vision", [sys.executable, "-u", "-m", "vision_service", "--headless", *robot])]
    if args.with_camera:
        children.append(Child("camera", [sys.executable, "-u", "-m", "camera_sender", *robot]))
    logs = project_path(load_vision().runtime.state_dir) / deployment.robot_id / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    health_url = f"http://127.0.0.1:{deployment.robot.http_port}/health"
    last_http_ok = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            for child in children:
                if child.process is not None and child.process.poll() is None:
                    continue
                if child.process is not None:
                    logger.warning("%s exited with code %s", child.name, child.process.returncode)
                    child.process = None
                    child.restarts += 1
                    child.next_start = now + backoff(child.restarts)
                if now < child.next_start:
                    continue
                path = logs / f"{child.name}.log"
                if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
                    path.replace(path.with_suffix(".previous.log"))
                if child.log is not None:
                    child.log.close()
                child.log = path.open("ab", buffering=0)
                child.process = subprocess.Popen(child.command, cwd=PROJECT_ROOT, stdout=child.log,
                                                 stderr=subprocess.STDOUT,
                                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                logger.info("started %s pid=%s (restart #%d)", child.name, child.process.pid, child.restarts)
                if child.name == "vision":
                    last_http_ok = now
            vision = children[0]
            if vision.process is not None and vision.process.poll() is None:
                try:
                    try:
                        response = urlopen(health_url, timeout=1)
                    except HTTPError as exc:  # 503 still proves the loop is alive
                        response = exc
                    with response:
                        report = json.load(response)
                    last_http_ok = now
                    if (report.get("loop_age_ms") or 0) > args.hang_timeout * 1000:
                        logger.error("vision main loop stalled; restarting")
                        stop(vision.process)
                except (OSError, ValueError):
                    if now - last_http_ok > args.hang_timeout:
                        logger.error("vision HTTP unreachable for %.0fs; restarting", args.hang_timeout)
                        stop(vision.process)
                        last_http_ok = now
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            stop(child.process)
            if child.log is not None:
                child.log.close()


if __name__ == "__main__":
    sys.exit(main())
