"""Atomic bounded command admission; management work is never superseded."""
from dataclasses import dataclass
import queue
from typing import Any

MANAGEMENT_ACTIONS = frozenset({
    'register_face', 'cancel_register_face', 'delete_face', 'train_face',
    'reload_face', 'refresh_face', 'audit_face',
})


def is_management(command: dict[str, Any]) -> bool:
    return str(command.get('action') or '').lower() in MANAGEMENT_ACTIONS


def priority(command) -> int:
    try:
        return int(command.get('priority') or 0)
    except (TypeError, ValueError):
        return 0


def protected(command) -> bool:
    return (command.get('action') == 'clear_tracking' and command.get('target', '') in {'', 'visual', 'all'}
            or command.get('source') == 'safety' or priority(command) >= 100)


@dataclass(frozen=True)
class Admission:
    accepted: bool
    evicted: tuple[dict, ...] = ()


def admit(pending: queue.Queue, command: dict, *, management_only: bool = False) -> Admission:
    """Choose and replace under one mutex so concurrent consumers cannot race.

    Dedicated management queues reject overflow. Mixed legacy queues retain
    management requests even when a protected control replaces tracking work.
    """
    with pending.not_full:
        evicted = []
        full = pending.maxsize > 0 and pending._qsize() >= pending.maxsize
        if full:
            items = list(pending.queue)
            if management_only or is_management(command):
                return Admission(False)
            eligible = [item for item in items if not is_management(item)]
            if not eligible:
                return Admission(False)
            if protected(command):
                evicted = eligible
            elif any(protected(item) for item in eligible) or priority(command) < max(priority(item) for item in eligible):
                return Admission(False)
            else:
                evicted = eligible[:1]
            removed = {id(item) for item in evicted}
            pending.queue.clear()
            pending.queue.extend(item for item in items if id(item) not in removed)
            pending.unfinished_tasks = max(0, pending.unfinished_tasks - len(evicted))
        pending._put(command)
        pending.unfinished_tasks += 1
        pending.not_empty.notify()
        if evicted:
            pending.not_full.notify_all()
        return Admission(True, tuple(evicted))
