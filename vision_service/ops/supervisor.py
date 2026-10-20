"""Unattended launcher: keeps the vision service (and optionally the camera sender) running.

    python -m vision_service.ops.supervisor [--robot A] [--with-camera]

Children restart with exponential backoff (2 s up to 60 s) and are never given
up on: description problems no longer exit the vision service, so there is no
non-critical child that could take the others down.  The vision service is
also restarted when its main loop stops making progress (``/health``
``loop_age_ms``) or its HTTP endpoint is unreachable for ``--hang-timeout``.

Children write to ``runtime_state/<robot>/logs``; the console gets a status
line whenever ``/health`` changes (no video, Room down, running) and the tail
of a child's log when it exits.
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
VIDEO_STALE_MS = 5000
TAIL_LINES = 20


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


def vision_command(robot: list[str], *, preview: bool) -> list[str]:
    return [sys.executable, "-u", "-m", "vision_service", "--preview" if preview else "--headless", *robot]


def health_status(report: dict | None, *, with_camera: bool) -> list[tuple[str, str]]:
    """(key, message) pairs summarising ``/health`` for the console; keys stay stable while the state does."""
    if report is None:
        return [("http-down", "vision HTTP is not answering (starting, or restarting)")]
    source = report.get("source") or {}
    detail = source.get("detail") or source.get("kind") or "source"
    if not source.get("connected"):
        return [("source-down", f"video source {detail} is not connected"
                                + (" (is the LiveKit server running?)" if source.get("kind") == "livekit" else ""))]
    status = []
    age = source.get("latest_age_ms")
    fps = f"{source.get('source_fps') or 0:.0f} fps from {detail}"
    if source.get("frames") and age is not None and age <= VIDEO_STALE_MS:
        status.append(("video", f"receiving video: {fps}"))
    else:
        if source.get("kind") != "livekit":
            hint = ""
        elif with_camera:
            hint = "; the camera sender on this PC is not sending, see camera.log"
        else:
            identity = detail.rsplit("/", 1)[-1]
            hint = (f"; nobody is publishing '{identity}': run 'python -m camera_sender --robot "
                    f"{report.get('robot') or '<robot>'}' on the camera PC, "
                    "or set WITH_CAMERA_SENDER=1 to send this PC's camera")
        status.append(("no-video", f"connected to {detail} but receiving no video{hint}"))
    for name, output in (report.get("outputs") or {}).items():
        if not output.get("connected"):
            error = output.get("last_error")
            status.append((f"room-down:{name}", f"Room {output.get('url')} not connected"
                                                + (f": {error}" if error else "")))
    if [key for key, _message in status] == ["video"]:
        return [("ok", f"running: {fps}, results are being published")]
    return status


class StatusReporter:
    """Prints a status once it has held for ``settle_s`` (``ok`` at once), and only when it changes."""

    def __init__(self, settle_s: float = 10.0) -> None:
        self.settle_s = settle_s
        self._printed: tuple[str, ...] | None = None
        self._pending: tuple[str, ...] | None = None
        self._since = 0.0

    def update(self, status: list[tuple[str, str]], now: float) -> list[str] | None:
        key = tuple(k for k, _message in status)
        if key != self._pending:
            self._pending, self._since = key, now
        if key == self._printed or (key != ("ok",) and now - self._since < self.settle_s):
            return None
        self._printed = key
        return [message for _k, message in status]


def log_tail(path, lines: int = TAIL_LINES) -> list[str]:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 16 * 1024))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot")
    parser.add_argument("--deployment", default=str(DEFAULT_DEPLOYMENT))
    parser.add_argument("--with-camera", action="store_true", help="also run the camera sender on this machine")
    parser.add_argument("--hang-timeout", type=float, default=90.0)
    parser.add_argument("--preview", action="store_true",
                        help="show the preview window (a waiting screen until video arrives); closing it stops all")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    deployment = load_deployment(args.deployment, args.robot)
    robot = ["--robot", deployment.robot_id, "--deployment", args.deployment]
    children = [Child("vision", vision_command(robot, preview=args.preview))]
    if args.with_camera:
        children.append(Child("camera", [sys.executable, "-u", "-m", "camera_sender", *robot]))
    logs = project_path(load_vision().runtime.state_dir) / deployment.robot_id / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    health_url = f"http://127.0.0.1:{deployment.robot.http_port}/health"
    logger.info("logs in %s; status page http://127.0.0.1:%s/", logs, deployment.robot.http_port)
    if not args.with_camera:
        logger.info("video comes from LiveKit %s/%s, sent by '%s' (camera_sender on the camera PC)",
                    deployment.livekit.url, deployment.livekit.room, deployment.robot.camera_identity)
    # Children log in UTF-8 so their tails can be shown here whatever the console code page.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    reporter = StatusReporter()
    last_http_ok = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            for child in children:
                if child.process is not None and child.process.poll() is None:
                    continue
                if child.process is not None:
                    if args.preview and child.name == "vision" and child.process.returncode == 0:
                        logger.info("preview window closed; stopping")
                        return 0
                    logger.warning("%s exited with code %s; last lines of %s.log:\n  %s", child.name,
                                   child.process.returncode, child.name,
                                   "\n  ".join(log_tail(logs / f"{child.name}.log")))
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
                                                 stderr=subprocess.STDOUT, env=env,
                                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                logger.info("started %s pid=%s (restart #%d)", child.name, child.process.pid, child.restarts)
                if child.name == "vision":
                    last_http_ok = now
            vision = children[0]
            report = None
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
            status = health_status(report, with_camera=args.with_camera)
            for line in reporter.update(status, now) or ():
                (logger.info if status[0][0] == "ok" else logger.warning)("%s", line)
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
