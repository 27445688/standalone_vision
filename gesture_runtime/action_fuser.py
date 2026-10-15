from __future__ import annotations

from typing import Any


class MultiCameraGestureFuser:
    """Deduplicate one discrete gesture lifecycle from multiple sources.

    This class performs no spatial projection or cross-camera coordinate
    fusion; each runtime derives gesture geometry only from its own frame.
    """

    ACTIVE_PHASES = frozenset({"start", "active"})
    STOP_PHASES = frozenset({"stop", "stopped", "idle", "no_hand"})

    def __init__(self, source_ttl_ms: int, stop_hold_ms: int) -> None:
        self.source_ttl_ms = max(100, int(source_ttl_ms))
        self.stop_hold_ms = max(100, int(stop_hold_ms))
        self._sources: dict[str, dict[str, Any]] = {}
        self._source_timestamps: dict[str, int] = {}
        self._awaiting_start: set[str] = set()
        self._effective: dict[str, Any] | None = None
        self._blocked_at_ms: int | None = None
        self._effective_instance_id: str | None = None
        self._effective_phase_seq = 0
        self._last_selected_signature: tuple[Any, ...] | None = None

    @property
    def effective(self) -> dict[str, Any] | None:
        return dict(self._effective) if self._effective is not None else None

    def block_until_fresh_start(self, at_ms: int) -> dict[str, Any] | None:
        self._blocked_at_ms = max(self._blocked_at_ms or 0, int(at_ms))
        self._sources.clear()
        self._awaiting_start.update(self._source_timestamps)
        return self._stop_effective(int(at_ms))

    def ingest(self, action: dict[str, Any], current_ms: int) -> dict[str, Any] | None:
        source_id = str(action.get("camera_id") or "-")
        phase = str(action.get("phase") or "").strip().lower()
        timestamp_ms = int(action.get("timestamp_ms") or current_ms)
        if timestamp_ms < self._source_timestamps.get(source_id, -1):
            return self.current(current_ms)
        self._source_timestamps[source_id] = timestamp_ms

        if phase in self.STOP_PHASES:
            previous = self._sources.get(source_id)
            command = str(action.get("command") or "")
            if previous is None or not command or command == previous.get("command"):
                self._sources.pop(source_id, None)
            return self._select(current_ms)

        if phase not in self.ACTIVE_PHASES or not action.get("command"):
            return self.current(current_ms)

        if source_id in self._awaiting_start:
            if phase != "start":
                return self.current(current_ms)
            self._awaiting_start.discard(source_id)

        if self._blocked_at_ms is not None:
            if phase != "start" or timestamp_ms <= self._blocked_at_ms:
                return self.current(current_ms)
            self._blocked_at_ms = None
            self._sources.clear()

        source_action = dict(action)
        source_action["camera_id"] = None if source_id == "-" else source_id
        source_action["phase"] = phase
        source_action["timestamp_ms"] = timestamp_ms
        source_action["expires_at_ms"] = timestamp_ms + self.source_ttl_ms
        self._sources[source_id] = source_action
        return self._select(current_ms)

    def current(self, current_ms: int) -> dict[str, Any] | None:
        # Preserve the start edge for the first publisher tick.  ``ingest``
        # may already have installed the effective start before the arbiter
        # asks for the current action; collapsing it in ``_select`` would make
        # the first externally visible phase incorrectly become ``active``.
        if (
            self._effective is not None
            and self._effective.get("phase") == "start"
            and int(current_ms) <= int(self._effective.get("expires_at_ms") or 0)
        ):
            result = dict(self._effective)
            self._effective_phase_seq += 1
            self._effective = {
                **self._effective,
                "phase": "active",
                "phase_seq": self._effective_phase_seq,
            }
            return result
        current = self._select(int(current_ms))
        return dict(current) if current is not None else None

    def _select(self, current_ms: int) -> dict[str, Any] | None:
        for source_id, action in list(self._sources.items()):
            if current_ms > int(action.get("expires_at_ms") or 0):
                self._sources.pop(source_id, None)
                self._awaiting_start.add(source_id)

        previous = self._effective
        live_sources = list(self._sources.values())
        if live_sources:
            selected = self._select_source(live_sources, previous)
            already_active = bool(
                previous
                and previous.get("phase") in self.ACTIVE_PHASES
                and previous.get("command") == selected.get("command")
            )
            effective = dict(selected)
            selected_signature = (
                selected.get("camera_id"),
                selected.get("gesture_instance_id"),
                selected.get("phase_seq"),
                selected.get("timestamp_ms"),
            )
            if already_active and previous:
                # ``start`` is an edge, not a level.  Repeated start frames from
                # either camera become active heartbeats for the same fused
                # gesture instance.
                # ``start`` is emitted only when the fused gesture has no
                # previous active instance.  A second camera, a repeated
                # start frame, or a source hand-off is an ``active`` update;
                # otherwise two cameras can generate duplicate start edges.
                effective["phase"] = "active"
                self._effective_instance_id = str(
                    previous.get("gesture_instance_id")
                    or self._effective_instance_id
                    or selected.get("gesture_instance_id")
                    or ""
                ) or None
                if effective["phase"] == "active" and (
                    previous.get("phase") != "active"
                    or selected_signature != self._last_selected_signature
                ):
                    self._effective_phase_seq += 1
            else:
                effective["phase"] = "start"
                self._effective_instance_id = str(
                    selected.get("gesture_instance_id")
                    or f"gesture:{selected.get('command')}:{selected.get('timestamp_ms')}"
                )
                self._effective_phase_seq = 1
            effective["source_gesture_instance_id"] = selected.get(
                "gesture_instance_id"
            )
            effective["source_phase_seq"] = selected.get("phase_seq")
            effective["gesture_instance_id"] = self._effective_instance_id
            effective["phase_seq"] = self._effective_phase_seq
            self._last_selected_signature = selected_signature
            self._effective = effective
            return dict(effective)

        if previous and previous.get("phase") in self.ACTIVE_PHASES:
            return self._stop_effective(current_ms)
        if previous and current_ms <= int(previous.get("expires_at_ms") or 0):
            return dict(previous)
        self._effective = None
        self._effective_instance_id = None
        self._effective_phase_seq = 0
        self._last_selected_signature = None
        return None

    @staticmethod
    def _select_source(
        sources: list[dict[str, Any]],
        previous: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if previous and previous.get("phase") in MultiCameraGestureFuser.ACTIVE_PHASES:
            previous_camera = previous.get("camera_id")
            previous_command = previous.get("command")
            for source in sources:
                if (
                    source.get("camera_id") == previous_camera
                    and source.get("command") == previous_command
                ):
                    return source
        return max(
            sources,
            key=lambda item: (
                int(item.get("timestamp_ms") or 0),
                float(item.get("confidence") or 0.0),
                str(item.get("camera_id") or ""),
            ),
        )

    def _stop_effective(self, current_ms: int) -> dict[str, Any] | None:
        if self._effective is None:
            return None
        stopped = dict(self._effective)
        if stopped.get("phase") != "stop":
            self._effective_phase_seq += 1
        stopped.update(
            {
                "phase": "stop",
                "bbox_norm": None,
                "confidence": 0.0,
                "finger": None,
                "tip_norm": None,
                "ray": None,
                "hand_area_ratio": None,
                "hand_width_ratio": None,
                "hand_height_ratio": None,
                "active_finger_length_ratio": None,
                "observation_frame_id": None,
                "phase_seq": self._effective_phase_seq,
                "expires_at_ms": int(current_ms) + self.stop_hold_ms,
            }
        )
        self._effective = stopped
        return dict(stopped)
