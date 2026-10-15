from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ClassCatalog:
    name: str
    names: tuple[str, ...]
    chinese_names: dict[str, str]

    @property
    def chinese_aliases(self) -> dict[str, str]:
        return {
            chinese_name.strip().lower(): english_name
            for english_name, chinese_name in self.chinese_names.items()
        }

    def validate_model_names(self, model_names: Iterable[Any]) -> None:
        actual = tuple(str(name).strip().lower() for name in model_names)
        if actual == self.names:
            return
        mismatch_index = next(
            (
                index
                for index, (expected, received) in enumerate(zip(self.names, actual))
                if expected != received
            ),
            min(len(self.names), len(actual)),
        )
        expected = self.names[mismatch_index] if mismatch_index < len(self.names) else "<end>"
        received = actual[mismatch_index] if mismatch_index < len(actual) else "<end>"
        raise ValueError(
            f"class catalog {self.name!r} does not match model names: "
            f"catalog_count={len(self.names)} model_count={len(actual)} "
            f"first_mismatch_index={mismatch_index} "
            f"catalog={expected!r} model={received!r}"
        )


def load_class_catalog(path: Path) -> ClassCatalog:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"class catalog file is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"class catalog is not valid JSON: {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"class catalog must be a JSON object: {path}")
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"class catalog classes must be a non-empty array: {path}")

    declared_count = data.get("class_count")
    if declared_count != len(classes):
        raise ValueError(
            f"class catalog count mismatch: declared={declared_count!r} "
            f"actual={len(classes)} path={path}"
        )

    names: list[str] = []
    chinese_names: dict[str, str] = {}
    seen_chinese: set[str] = set()
    for expected_id, item in enumerate(classes):
        if not isinstance(item, dict):
            raise ValueError(f"class catalog entry {expected_id} must be an object: {path}")
        if item.get("id") != expected_id:
            raise ValueError(
                f"class catalog ids must be continuous from 0: "
                f"expected={expected_id} received={item.get('id')!r} path={path}"
            )
        english_name = str(item.get("name") or "").strip().lower()
        chinese_name = str(item.get("name_zh") or "").strip()
        if not english_name or not chinese_name:
            raise ValueError(
                f"class catalog entry {expected_id} requires name and name_zh: {path}"
            )
        if english_name in chinese_names:
            raise ValueError(f"duplicate English class name {english_name!r}: {path}")
        chinese_key = chinese_name.lower()
        if chinese_key in seen_chinese:
            raise ValueError(f"duplicate Chinese class name {chinese_name!r}: {path}")
        names.append(english_name)
        chinese_names[english_name] = chinese_name
        seen_chinese.add(chinese_key)

    return ClassCatalog(
        name=str(data.get("name") or path.stem),
        names=tuple(names),
        chinese_names=chinese_names,
    )
