from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from common.vision_protocol import TrackingPriorityGate, command_is_expired
from object_runtime.reference_resolver import ObjectReferenceResolver, normalize_query


SUPPORTED_TRACKING_ACTIONS = frozenset(
    {
        "track_face",
        "track_object",
        "track_gesture",
        "track_visual",
        "resume_object_tracking",
        "resume_object_attention",
        "restore_object_tracking",
        "clear_object_tracking",
        "cancel_object_tracking",
        "stop_object_tracking",
    }
)


@dataclass
class CommandDecision:
    accepted: bool
    action: str
    request_id: Any
    mode: str
    reset_tracking: bool = False
    clear_open_vocab: bool = False
    open_vocab_query: str | None = None
    reason: str | None = None
    status_fields: dict[str, Any] = field(default_factory=dict)


class ObjectCommandState:
    """Own object-command routing state without model or transport side effects."""

    def __init__(
        self,
        *,
        supported_classes: set[str],
        class_aliases: dict[str, str],
        force_open_vocab: bool,
        configured_target: str | None,
        auto_motion_default: bool,
        fuzzy_match_enabled: bool = True,
        fuzzy_min_score: float = 0.9,
        fuzzy_min_margin: float = 0.08,
    ) -> None:
        self.supported_classes = supported_classes
        self.class_aliases = class_aliases
        self.force_open_vocab = force_open_vocab
        self.reference_resolver = ObjectReferenceResolver(
            supported_classes=supported_classes,
            class_aliases=class_aliases,
            fuzzy_enabled=fuzzy_match_enabled,
            fuzzy_min_score=fuzzy_min_score,
            fuzzy_min_margin=fuzzy_min_margin,
        )
        self.tracking_gate = TrackingPriorityGate()
        configured_resolution = self.reference_resolver.resolve(configured_target)
        self.requested_target_class = configured_resolution.target_class
        self.auto_motion_enabled = bool(auto_motion_default) and (
            self.requested_target_class is None
        )
        self.requested_query: str | None = None
        self.requested_model_query: str | None = None
        self.pointing_mode = False
        self.identification_requested = False
        self.reference = "scene"
        self.reference_track_id: Any = None
        self.category_hint: str | None = None
        self.active_request_id: Any = None
        self.gesture_command_request_id: Any = None
        self.tracking_deadline_ms: int | None = None

    @property
    def mode(self) -> str:
        if self.identification_requested:
            return "identify_object"
        if self.requested_model_query and self.requested_target_class:
            return "open_vocab_fallback"
        if self.requested_model_query and self.pointing_mode:
            return "open_vocab_pointing"
        if self.requested_model_query:
            return "open_vocab"
        if self.pointing_mode:
            return "pointing"
        if self.requested_target_class:
            return "named_target"
        if self.auto_motion_enabled:
            return "auto_motion"
        return "idle"

    def _clear_target_request(self) -> None:
        self.tracking_deadline_ms = None
        self.requested_query = None
        self.requested_model_query = None
        self.requested_target_class = None
        self.pointing_mode = False
        self.auto_motion_enabled = False
        self.identification_requested = False
        self.reference = "scene"
        self.reference_track_id = None
        self.category_hint = None

    def activate_open_vocab_fallback(self, model_prompt: str | None = None) -> bool:
        """Add YOLOE to the current exact-class request without changing it.

        Keeping ``requested_target_class`` preserves the resident YOLO26
        stream and label.  YOLOE is scoped to this command and is cleared by
        the next accepted command through the existing command decision path.
        """

        if self.requested_target_class is None or self.requested_model_query:
            return False
        prompt = str(model_prompt or self.requested_target_class).strip()
        if not prompt:
            return False
        self.requested_model_query = normalize_query(prompt)
        return True

    def activate_identified_label(self, label: str | None) -> bool:
        """Promote a validated semantic label into the normal YOLOE path."""

        normalized = normalize_query(label)
        if not normalized:
            return False
        self.identification_requested = False
        self.category_hint = normalized
        self.requested_query = normalized
        self.requested_model_query = normalized
        self.requested_target_class = None
        self.auto_motion_enabled = False
        return True

    def expire_tracking(self, at_ms: int) -> CommandDecision | None:
        """Only an explicit task duration ends tracking; transport TTL does not."""
        if self.tracking_deadline_ms is None or int(at_ms) < self.tracking_deadline_ms:
            return None
        return self.apply({"action": "clear_object_tracking", "request_id": self.active_request_id})

    def apply(self, message: dict[str, Any], *, at_ms: int | None = None) -> CommandDecision:
        action = str(message.get("action") or "").strip().lower()
        intent = str(message.get("intent") or action).strip().lower()
        request_id = message.get("request_id")

        if command_is_expired(message, at_ms=at_ms):
            return CommandDecision(False, action, request_id, self.mode, reason="command_expired")

        if action == "clear_tracking":
            self.active_request_id = request_id
            self.tracking_gate.clear(message)
            self.gesture_command_request_id = None
            self._clear_target_request()
            return CommandDecision(
                accepted=True,
                action=action,
                request_id=request_id,
                mode="idle",
                reset_tracking=True,
                clear_open_vocab=True,
                status_fields={"priority": 0},
            )

        if action in {
            "resume_object_tracking",
            "resume_object_attention",
            "restore_object_tracking",
            "clear_object_tracking",
            "cancel_object_tracking",
            "stop_object_tracking",
        }:
            self.active_request_id = request_id
            self.tracking_gate.clear(message)
            self.gesture_command_request_id = None
            self._clear_target_request()
            return CommandDecision(
                accepted=True,
                action=action,
                request_id=request_id,
                mode="idle",
                reset_tracking=True,
                clear_open_vocab=True,
                status_fields={"priority": 0, "restored": True},
            )

        if action not in SUPPORTED_TRACKING_ACTIONS:
            return CommandDecision(
                accepted=False,
                action=action or "unknown",
                request_id=request_id,
                mode=self.mode,
                reason="unsupported object command",
            )

        duration = message.get("tracking_duration_ms")
        if duration is not None and (isinstance(duration, bool) or not isinstance(duration, int) or duration < 0):
            return CommandDecision(False, action, request_id, self.mode, reason="invalid_tracking_duration_ms")

        accepted, priority_fields = self.tracking_gate.try_acquire(message)
        if not accepted:
            return CommandDecision(
                accepted=False,
                action=action,
                request_id=request_id,
                mode=self.mode,
                reason="lower_priority",
                status_fields=priority_fields,
            )

        self.active_request_id = request_id
        self.gesture_command_request_id = (
            request_id if action == "track_gesture" else None
        )
        if action not in {"track_object", "track_visual"}:
            self._clear_target_request()
            return CommandDecision(
                accepted=True,
                action=action,
                request_id=request_id,
                mode="standby",
                reset_tracking=True,
                clear_open_vocab=True,
                status_fields={
                    "routed_to": message.get("target"),
                    "priority": self.tracking_gate.priority,
                },
            )

        accepted_at = int(time.time() * 1000) if at_ms is None else int(at_ms)
        accepted_at = int(message.get("_tracking_started_at_ms", accepted_at))
        self.tracking_deadline_ms = accepted_at + duration if duration else None

        raw_query = (
            message.get("query")
            or message.get("target_class")
            or message.get("model_prompt")
            or message.get("model_query")
            or message.get("query_en")
            or message.get("detector_prompt")
        )
        query = str(raw_query or "").strip()
        self.reference = str(message.get("reference") or "scene").strip().lower()
        self.reference_track_id = message.get("track_id")
        if self.reference not in {"held_by_hand", "pointing", "current", "scene"}:
            self.reference = "scene"
        self.category_hint = str(message.get("category_hint") or "").strip() or None
        self.identification_requested = intent in {"identify_object", "identify_face"}
        if self.identification_requested:
            self.requested_query = None
            self.requested_model_query = None
            self.requested_target_class = None
            self.auto_motion_enabled = False
            self.pointing_mode = bool(
                message.get("gesture_required") or self.reference == "pointing"
            )
            return CommandDecision(
                accepted=True,
                action=action,
                request_id=request_id,
                mode="identify_object",
                # ``这是什么`` refers to the already selected track when one
                # exists.  Keep that selector state so the reference resolver
                # can use its real track_id instead of guessing a new box.
                reset_tracking=self.reference != "current",
                clear_open_vocab=True,
                status_fields={
                    "intent": intent,
                    "reference": self.reference,
                    "category_hint": self.category_hint,
                    "identification": "requested",
                    "pointing": self.pointing_mode,
                    "priority": self.tracking_gate.priority,
                },
            )
        raw_model_prompt = (
            message.get("model_prompt")
            or message.get("model_query")
            or message.get("query_en")
            or message.get("detector_prompt")
            or query
        )
        model_prompt = str(raw_model_prompt or "").strip()
        self.pointing_mode = bool(
            message.get("gesture_required") or intent == "point_to_object"
        )
        self.requested_query = query or None
        self.requested_model_query = None
        self.requested_target_class = None
        self.auto_motion_enabled = not query and not self.pointing_mode
        self.identification_requested = False
        self.reference_track_id = None

        resolution = self.reference_resolver.resolve(query)
        if (
            query
            and resolution.resolved
            and not self.force_open_vocab
        ):
            # A known COCO class remains a resident query even when gesture
            # pointing is required. The same-camera ray then disambiguates
            # among those resident candidates; YOLOE is reserved for complex
            # or unresolved descriptions (or explicit force mode).
            self.requested_target_class = resolution.target_class
        elif query:
            prompt_resolution = self.reference_resolver.resolve(model_prompt)
            if self.force_open_vocab and resolution.resolved:
                self.requested_model_query = resolution.target_class
            elif (
                not resolution.resolved
                and prompt_resolution.resolved
                and normalize_query(model_prompt) != normalize_query(query)
            ):
                # A generic prompt such as ``cup`` must not erase attributes
                # from ``red cup``/``红色杯子``.  A descriptive translated
                # model_prompt remains preferred because it does not resolve
                # to a closed-set class here.
                self.requested_model_query = normalize_query(query)
            else:
                self.requested_model_query = normalize_query(model_prompt or query)

        return CommandDecision(
            accepted=True,
            action=action,
            request_id=request_id,
            mode=self.mode,
            reset_tracking=True,
            clear_open_vocab=True,
            open_vocab_query=self.requested_model_query,
            status_fields={
                "intent": intent,
                "query": query,
                "reference": self.reference,
                "category_hint": self.category_hint,
                "model_prompt": (
                    self.requested_target_class or self.requested_model_query
                ),
                "pointing": self.pointing_mode,
                "query_match_type": resolution.match_type,
                "query_match_score": resolution.score,
                "priority": self.tracking_gate.priority,
            },
        )
