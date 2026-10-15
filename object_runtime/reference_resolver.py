from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any


_SEPARATOR_RE = re.compile(r"[\s_\-./\\]+")
_EDGE_PUNCTUATION_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


def normalize_query(value: Any) -> str:
    """Normalize harmless text differences without discarding semantics."""

    normalized = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    normalized = _EDGE_PUNCTUATION_RE.sub("", normalized)
    return " ".join(normalized.split())


def compact_query(value: Any) -> str:
    return _SEPARATOR_RE.sub("", normalize_query(value))


@dataclass(frozen=True)
class QueryResolution:
    original: str
    normalized: str
    target_class: str | None
    match_type: str
    score: float = 0.0

    @property
    def resolved(self) -> bool:
        return self.target_class is not None


class ObjectReferenceResolver:
    """Resolve only simple class references; descriptions remain YOLOE prompts.

    The fuzzy branch intentionally handles spelling/separator noise only.  It
    does not use substring matching, so descriptions such as ``red cup`` or
    ``桌子左边的杯子`` cannot silently collapse to the resident ``cup`` class.
    """

    def __init__(
        self,
        *,
        supported_classes: set[str],
        class_aliases: dict[str, str],
        fuzzy_enabled: bool = True,
        fuzzy_min_score: float = 0.9,
        fuzzy_min_margin: float = 0.08,
    ) -> None:
        self.supported_classes = {
            normalize_query(name) for name in supported_classes if normalize_query(name)
        }
        self.class_aliases = {
            normalize_query(alias): normalize_query(target)
            for alias, target in class_aliases.items()
            if normalize_query(alias) and normalize_query(target) in self.supported_classes
        }
        self.fuzzy_enabled = bool(fuzzy_enabled)
        self.fuzzy_min_score = min(1.0, max(0.0, float(fuzzy_min_score)))
        self.fuzzy_min_margin = max(0.0, float(fuzzy_min_margin))

        terms: dict[str, set[str]] = {}
        for target in self.supported_classes:
            terms.setdefault(compact_query(target), set()).add(target)
        for alias, target in self.class_aliases.items():
            terms.setdefault(compact_query(alias), set()).add(target)
        self._compact_terms = terms

    def resolve(self, query: Any) -> QueryResolution:
        original = str(query or "").strip()
        normalized = normalize_query(original)
        if not normalized:
            return QueryResolution(original, normalized, None, "empty")
        if normalized in self.supported_classes:
            return QueryResolution(original, normalized, normalized, "exact_class", 1.0)
        alias_target = self.class_aliases.get(normalized)
        if alias_target is not None:
            return QueryResolution(original, normalized, alias_target, "exact_alias", 1.0)

        compact = compact_query(normalized)
        compact_targets = self._compact_terms.get(compact, set())
        if len(compact_targets) == 1:
            return QueryResolution(
                original,
                normalized,
                next(iter(compact_targets)),
                "separator_variant",
                1.0,
            )

        # Short tokens are especially prone to unsafe near matches (for
        # example cat/car).  Complex multi-word descriptions are deliberately
        # excluded even if one token resembles a known class.
        if (
            not self.fuzzy_enabled
            or len(compact) < 5
            or (" " in normalized and compact not in self._compact_terms)
        ):
            return QueryResolution(original, normalized, None, "open_vocab")

        scored: list[tuple[float, str]] = []
        for term, targets in self._compact_terms.items():
            if len(targets) != 1:
                continue
            score = SequenceMatcher(None, compact, term).ratio()
            scored.append((score, next(iter(targets))))
        scored.sort(reverse=True)
        if not scored:
            return QueryResolution(original, normalized, None, "open_vocab")
        best_score, best_target = scored[0]
        second_score = next(
            (score for score, target in scored[1:] if target != best_target),
            0.0,
        )
        if (
            best_score >= self.fuzzy_min_score
            and best_score - second_score >= self.fuzzy_min_margin
        ):
            return QueryResolution(
                original,
                normalized,
                best_target,
                "fuzzy_class",
                round(best_score, 4),
            )
        return QueryResolution(original, normalized, None, "open_vocab", round(best_score, 4))


@dataclass(frozen=True)
class ResidentFallbackDecision:
    state: str
    should_escalate: bool
    model_prompt: str | None
    diagnostics: dict[str, Any]


class ResidentQueryFallbackPolicy:
    """Decide when an exact COCO request should additionally invoke YOLOE."""

    def __init__(self, config: dict[str, Any], minimum_confidence: float) -> None:
        self.enabled = bool(config.get("enabled", True)) and bool(
            config.get("auto_fallback_enabled", True)
        )
        self.wait_frames = max(0, int(config.get("resident_wait_frames", 15)))
        self.wait_s = max(0.0, float(config.get("resident_wait_s", 0.7)))
        self.match_confirm_frames = max(
            1, int(config.get("resident_match_confirm_frames", 3))
        )
        self.confusion_confirm_frames = max(
            1, int(config.get("confusion_confirm_frames", 4))
        )
        self.minimum_confidence = float(
            config.get("resident_match_confidence", minimum_confidence)
        )
        self.confusion_min_confidence = float(
            config.get("confusion_min_confidence", self.minimum_confidence)
        )
        self.confusion_classes = {
            normalize_query(target): {
                normalize_query(name)
                for name in names
                if normalize_query(name)
            }
            for target, names in dict(config.get("confusion_classes", {})).items()
            if normalize_query(target) and isinstance(names, (list, tuple, set))
        }
        self.fallback_prompts = {
            normalize_query(target): str(prompt).strip()
            for target, prompt in dict(config.get("fallback_prompts", {})).items()
            if normalize_query(target) and str(prompt).strip()
        }
        self.reset(None, None)

    def reset(self, target_class: str | None, query: str | None, now: float | None = None) -> None:
        self.target_class = normalize_query(target_class) or None
        self.query = str(query or target_class or "").strip() or None
        self.started_at = now
        self.observed_frames = 0
        self.unmatched_frames = 0
        self.unmatched_since = now
        self.match_frames = 0
        self.confusion_frames = 0
        self.escalated = False
        self.escalation_reason: str | None = None
        self.last_diagnostics: dict[str, Any] = {
            "state": "inactive" if self.target_class is None else "waiting_resident",
            "target_class": self.target_class,
        }

    def _prompt(self) -> str | None:
        if self.target_class is None:
            return None
        return self.fallback_prompts.get(self.target_class, self.target_class)

    def observe(
        self,
        detections: list[dict[str, Any]],
        *,
        now: float,
    ) -> ResidentFallbackDecision:
        if self.target_class is None or not self.enabled:
            state = "inactive" if self.target_class is None else "disabled"
            diagnostics = {"state": state, "target_class": self.target_class}
            self.last_diagnostics = diagnostics
            return ResidentFallbackDecision(state, False, None, diagnostics)

        if self.started_at is None:
            self.started_at = now
        self.observed_frames += 1
        matches = [
            item
            for item in detections
            if item.get("fresh", True)
            and normalize_query(item.get("class")) == self.target_class
            and float(item.get("stable_confidence", item.get("confidence", 0.0)))
            >= self.minimum_confidence
        ]
        configured_confusers = self.confusion_classes.get(self.target_class, set())
        confusers = [
            item
            for item in detections
            if item.get("fresh", True)
            and {
                normalize_query(item.get("class")),
                normalize_query(item.get("raw_class")),
            }
            & configured_confusers
            and float(item.get("confidence", 0.0)) >= self.confusion_min_confidence
        ]

        if matches:
            self.match_frames += 1
            self.unmatched_frames = 0
            self.unmatched_since = None
            self.confusion_frames = 0
        else:
            self.match_frames = 0
            if self.unmatched_since is None:
                self.unmatched_since = now
            self.unmatched_frames += 1
            self.confusion_frames = self.confusion_frames + 1 if confusers else 0

        elapsed_s = (
            max(0.0, now - float(self.unmatched_since))
            if self.unmatched_since is not None
            else 0.0
        )
        stable = self.match_frames >= self.match_confirm_frames
        frame_timeout = self.wait_frames > 0 and self.unmatched_frames >= self.wait_frames
        time_timeout = self.wait_s > 0.0 and elapsed_s >= self.wait_s
        confusion_timeout = self.confusion_frames >= self.confusion_confirm_frames
        if not self.escalated and not stable and (
            frame_timeout or time_timeout or confusion_timeout
        ):
            self.escalated = True
            self.escalation_reason = (
                "confusion"
                if confusion_timeout
                else ("resident_frame_timeout" if frame_timeout else "resident_time_timeout")
            )

        if self.escalated:
            state = "escalated"
        elif stable:
            state = "resident_stable"
        elif confusers:
            state = "resident_confusion"
        else:
            state = "waiting_resident"
        diagnostics = {
            "state": state,
            "target_class": self.target_class,
            "observed_frames": self.observed_frames,
            "unmatched_frames": self.unmatched_frames,
            "match_frames": self.match_frames,
            "required_match_frames": self.match_confirm_frames,
            "confusion_frames": self.confusion_frames,
            "resident_candidates": len(matches),
            "confusion_labels": sorted(
                {
                    normalize_query(item.get("raw_class") or item.get("class"))
                    for item in confusers
                }
            ),
            "elapsed_s": round(elapsed_s, 3),
            "escalation_reason": self.escalation_reason,
        }
        self.last_diagnostics = diagnostics
        return ResidentFallbackDecision(
            state,
            self.escalated,
            self._prompt() if self.escalated else None,
            diagnostics,
        )
