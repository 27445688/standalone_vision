"""Stop the vision services running on this machine, in every mode.

    python -m vision_service.ops.stop          # vision services and their supervisor
    python -m vision_service.ops.stop --all    # also the camera sender

Supervisors are stopped first, otherwise they restart the service right away.
Processes are found by the module they run (``-m vision_service`` etc.), so this
tool never matches itself.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Iterable

SUPERVISOR = "vision_service.ops.supervisor"
SERVICE_MODULES = {"vision_service", SUPERVISOR}
CAMERA_MODULE = "camera_sender"


def module_of(cmdline: Iterable[str] | None) -> str | None:
    """The module a ``python -m <module>`` command line runs, else None."""
    parts = list(cmdline or [])
    for index, part in enumerate(parts[:-1]):
        if part == "-m":
            return parts[index + 1]
    return None


def targets(processes: Iterable[Any], modules: set[str], own_pid: int) -> list[Any]:
    """Matching processes, supervisors first."""
    found = [process for process in processes
             if process.pid != own_pid and module_of(process.info.get("cmdline")) in modules]
    return sorted(found, key=lambda process: module_of(process.info.get("cmdline")) != SUPERVISOR)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also stop the camera sender")
    args = parser.parse_args(argv)
    import psutil

    modules = SERVICE_MODULES | ({CAMERA_MODULE} if args.all else set())
    found = targets(psutil.process_iter(["pid", "cmdline"]), modules, os.getpid())
    if not found:
        print("[OK] No vision service is running.")
        return 0
    for process in found:
        print(f"[STOP] PID {process.pid}: {' '.join(process.info.get('cmdline') or [])}")
        try:
            process.terminate()
        except psutil.Error:
            pass
    _gone, alive = psutil.wait_procs(found, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            pass
    print(f"[OK] Stopped {len(found)} process(es).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
