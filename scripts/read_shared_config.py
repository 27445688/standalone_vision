"""Internal BAT helper for reading validated values from a JSON config file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.shared_config import SharedConfigError, load_shared_config, read_bool, read_path


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one value from a JSON config file")
    parser.add_argument("path", help="Dotted JSON path, for example model_backend")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "avoidance.json",
        help="JSON config path (defaults to avoidance.json)",
    )
    parser.add_argument(
        "--boolean",
        action="store_true",
        help="Require the value to be a JSON boolean and print it as 1 or 0",
    )
    args = parser.parse_args()
    try:
        if args.boolean:
            value = read_bool(args.path, args.config)
        else:
            value = read_path(load_shared_config(args.config), args.path)
    except SharedConfigError as exc:
        raise SystemExit(str(exc)) from exc
    print(format_value(value))


if __name__ == "__main__":
    main()
