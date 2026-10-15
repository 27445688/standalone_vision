"""Optional unattended launcher; owns only the child processes it starts."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.camera_launch import camera_command, check_camera_dependencies, livekit_settings


def commands() -> dict[str, list[str]]:
    result = {}
    if os.environ.get("ENABLE_UNIFIED", "1") == "1":
        livekit = livekit_settings()
        command = [str(ROOT / ".venv/Scripts/python.exe"), "-u", str(ROOT / "unified_runtime/main.py"),
                   "--headless", "--livekit-url", livekit["url"],
                   "--livekit-room", livekit["room"],
                   "--livekit-source-identity", livekit["source_identity"],
                   "--livekit-track-name", livekit["track_name"]]
        if livekit["receiver_identity"]:
            command.extend(["--livekit-receiver-identity", livekit["receiver_identity"]])
        for key, flag in (("ROOM_OUTPUT_URL", "--room-output-url"), ("ROOM_COMMAND_URL", "--room-command-url")):
            if os.environ.get(key):
                command.extend([flag, os.environ[key]])
        for key, flag in (("DISABLE_GESTURE", "--disable-gesture"), ("DISABLE_OPEN_VOCAB", "--disable-open-vocab")):
            if os.environ.get(key) == "1":
                command.append(flag)
        result["unified"] = command
    if os.environ.get("ENABLE_CAMERA_PUBLISHER", "1") == "1":
        result["camera"] = camera_command()
    if os.environ.get("ENABLE_VISUAL_LLM", "1") == "1":
        livekit = livekit_settings()
        command = [
            str(ROOT / ".venv/Scripts/python.exe"),
            "-u",
            str(ROOT / "visual_llm_runtime/main.py"),
            "--config",
            str(ROOT / "visual_llm_runtime/config.json"),
            "--livekit-url",
            livekit["url"],
        ]
        if os.environ.get("ROOM_VISUAL_LLM_URL"):
            command.extend(
                ["--room-output-url", os.environ["ROOM_VISUAL_LLM_URL"]]
            )
        result["visual_llm"] = command
    return result


def stop_child(process) -> None:
    if process is None or process.poll() is not None:
        return
    # Windows terminate() does not include the FFmpeg child. Limit taskkill to
    # the exact PID returned by our Popen, while that process is still alive.
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate executable paths without starting children")
    parser.add_argument("--max-restarts", type=int, default=5, help="Restart budget per child per five minutes")
    parser.add_argument("--hang-timeout", type=float, default=90, help="Startup/HTTP/main-loop stall allowance")
    args = parser.parse_args(argv)
    configured = commands()
    if "camera" in configured and not check_camera_dependencies():
        return 1
    for name, command in configured.items():
        if not Path(command[0]).is_file():
            raise SystemExit(f"Missing Python for {name}: {command[0]}")
    if args.check:
        print("[SUPERVISOR] checked: " + ", ".join(configured) + "; no processes started")
        return 0
    logs = ROOT / "runtime_state/logs"
    logs.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "unified_runtime/config.json").read_text(encoding="utf-8"))
    api = config.get("face_registration_api", {})
    health_url = f"http://127.0.0.1:{api.get('port',8766)}/health"
    children, files, starts, next_start, restarts = {}, {}, {}, {}, {}
    last_http_ok = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            for name, command in configured.items():
                process = children.get(name)
                if process is not None and process.poll() is None:
                    continue
                if now < next_start.get(name, 0):
                    continue
                history = restarts.setdefault(name, deque())
                while history and now - history[0] > 300:
                    history.popleft()
                if len(history) >= max(1, args.max_restarts):
                    raise RuntimeError(f"{name} exhausted restart budget; inspect runtime_state/logs")
                if name in files:
                    files.pop(name).close()
                log = logs / f"{name}.log"
                if log.exists() and log.stat().st_size > 10 * 1024 * 1024:
                    log.replace(log.with_suffix(".previous.log"))
                files[name] = log.open("ab", buffering=0)
                children[name] = subprocess.Popen(command, cwd=ROOT, stdout=files[name], stderr=subprocess.STDOUT,
                                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                starts[name] = now
                history.append(now)
                next_start[name] = now + min(30, 2 ** len(history))
                print(f"[SUPERVISOR] started {name} pid={children[name].pid}", flush=True)
                if name == "unified":
                    last_http_ok = now
            if api.get("enabled", True) and "unified" in children and children["unified"].poll() is None:
                try:
                    try:
                        response = urlopen(health_url, timeout=.5)
                    except HTTPError as exc:
                        response = exc  # A healthy process can report absent camera/network with 503.
                    with response:
                        status = json.load(response)
                    last_http_ok = now
                    loop = status.get("runtime", {}).get("stages", {}).get("loop", {})
                    if loop.get("age_ms", 0) > args.hang_timeout * 1000:
                        stop_child(children["unified"])
                except (OSError, ValueError):
                    if now - last_http_ok > args.hang_timeout:
                        stop_child(children["unified"])
            time.sleep(.5)
    except KeyboardInterrupt:
        return 0
    finally:
        for process in children.values():
            stop_child(process)
        for handle in files.values():
            handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
