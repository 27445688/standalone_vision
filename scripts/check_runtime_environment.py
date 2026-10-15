"""Inspect distribution metadata without importing or initializing models."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("all", "unified", "face", "object", "attention", "camera")


def _profile_packages(profiles: list[str] | tuple[str, ...] | None) -> set[str] | None:
    if not profiles:
        return None  # Preserve the original full-constraints metadata inspection.
    unknown = set(profiles) - set(PROFILES)
    if unknown:
        raise ValueError(f"Unknown installation profile: {', '.join(sorted(unknown))}")
    if "all" in profiles:
        return None
    selected = set(profiles)
    if "unified" in selected:
        selected.update(("face", "object"))
    requirements = []
    if "face" in selected:
        config = json.loads((ROOT / "face_runtime/config.json").read_text(encoding="utf-8"))
        backend = config.get("model_backend")
        if backend not in {"opencv_sface", "insightface"}:
            raise ValueError("Face model_backend must be opencv_sface or insightface")
        requirements.append(ROOT / "face_runtime" / (
            "requirements-opencv-sface.txt" if backend == "opencv_sface" else "requirements.txt"))
    if "object" in selected:
        requirements.append(ROOT / "object_runtime/requirements.txt")
    if "camera" in selected:
        requirements.append(ROOT / "requirements-camera.txt")
    packages = {"websockets"} if "attention" in selected else set()
    if "unified" in set(profiles or ()):
        packages.update(("livekit", "livekit-api"))
    for path in requirements:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            name = re.match(r"[\w.-]+", line)
            if name:
                packages.add(re.sub(r"[-_.]+", "-", name.group()).lower())
    return packages


def inspect_environment(constraints: Path, version=importlib.metadata.version, *, profiles=None) -> dict:
    selected = _profile_packages(profiles)
    packages = []
    for raw in constraints.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([\w.-]+)==([^\s;]+)", line)
        if match is None:
            raise ValueError(f"Expected an exact distribution pin: {line}")
        name, expected = match.groups()
        if selected is not None and re.sub(r"[-_.]+", "-", name).lower() not in selected:
            continue
        try:
            installed = version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        packages.append(dict(name=name, expected=expected, installed=installed,
                             matches=installed == expected))
    return {"matches": all(item["matches"] for item in packages),
            "python": sys.version.split()[0], "executable": sys.executable,
            "constraints": str(constraints.resolve()), "profiles": list(profiles or ["all"]),
            "packages": packages}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constraints", type=Path, default=ROOT / "constraints-windows.txt")
    parser.add_argument("--warn-only", action="store_true")
    parser.add_argument("--profile", action="append", choices=PROFILES,
                        help="Inspect installed-profile pins; repeat to combine. Default checks all pins.")
    parser.add_argument("--snapshot", type=Path, help="Save the inspected versions; does not change constraints")
    args = parser.parse_args(argv)
    report = inspect_environment(args.constraints, profiles=args.profile)
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mismatches = [item for item in report["packages"] if not item["matches"]]
    for item in mismatches:
        print(f"[ENV] {item['name']}: expected={item['expected']} installed={item['installed'] or 'missing'}")
    print(f"[ENV] {'MATCH' if report['matches'] else 'DRIFT'} ({len(mismatches)} mismatches); metadata-only check")
    return 0 if report["matches"] or args.warn_only else 1


if __name__ == "__main__":
    raise SystemExit(main())
