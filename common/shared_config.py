from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_CONFIG_PATH = ROOT / "avoidance.json"


class SharedConfigError(ValueError):
    pass


def read_path(payload: Any, dotted_path: str) -> Any:
    value = payload
    for key in dotted_path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise SharedConfigError(f"missing shared config value: {dotted_path}")
        value = value[key]
    return value


def load_shared_config(path: Path = DEFAULT_SHARED_CONFIG_PATH) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise SharedConfigError(f"cannot read shared config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SharedConfigError(f"shared config root must be an object: {path}")
    return payload


def read_bool(
    dotted_path: str,
    path: Path = DEFAULT_SHARED_CONFIG_PATH,
) -> bool:
    value = read_path(load_shared_config(path), dotted_path)
    if type(value) is not bool:
        raise SharedConfigError(
            f"shared config value {dotted_path} must be JSON true or false"
        )
    return value
