"""Thread-safe, bounded HTTP projection of task outcomes and current entities.

This query channel does not change the compact room/actuator contract.
"""
from collections import OrderedDict
import copy
import threading
import time
import uuid

from common.command_queue import is_management


OBSERVATION_STATES = frozenset({'found', 'searching', 'ambiguous', 'unavailable'})
TERMINAL_STATES = frozenset({'completed', 'cancelled', 'failed', 'rejected'})


class RuntimeStatus:
    def __init__(self, max_entries=100, max_age_ms=500):
        self.max_entries = max(1, int(max_entries))
        self.max_age_ms = max(1, int(max_age_ms))
        self._lock = threading.RLock()
        self._commands = OrderedDict()
        self._owned_requests = set()
        self._entities = []
        self._observed_at = 0
        self._interaction = {'mode': 'initializing', 'task': None}
        self.session_id = uuid.uuid4().hex

    @staticmethod
    def _now(at_ms):
        return int(time.time() * 1000) if at_ms is None else int(at_ms)

    def record_command(self, command, state, reason, *, at_ms=None):
        return self._record(command, state, reason, at_ms=at_ms, owner=True)

    def record_admission(self, command, state, reason, *, at_ms=None):
        """A delivery outcome cannot change work already decided by the owner."""
        return self._record(command, state, reason, at_ms=at_ms, owner=False)

    def _record(self, command, state, reason, *, at_ms, owner):
        # Stable face IDs have a different lifecycle and authoritative API.
        if is_management(command):
            return False
        request_id = command.get('request_id') or command.get('command_id')
        if request_id is None:
            return False
        key = str(request_id)
        with self._lock:
            previous = self._commands.get(key, {})
            if key in self._owned_requests and (not owner or state in {'queued', 'rejected'} or
                                               (state == 'accepted' and previous.get('state') not in TERMINAL_STATES)):
                if state == 'rejected':
                    previous.update(last_delivery_error=str(reason or state),
                                    last_delivery_error_at_ms=self._now(at_ms))
                return False
            if state in OBSERVATION_STATES and previous.get('state') in TERMINAL_STATES:
                return False
            if owner and state == 'accepted' and previous.get('state') in TERMINAL_STATES:
                previous = {}  # A new owner admission begins a retry after a terminal outcome.
            self._commands[key] = {**previous,
                **{field: command[field] for field in ('action','target','intent') if field in command},
                'request_id': key, 'state': state, 'reason': str(reason or state),
                'updated_at_ms': self._now(at_ms)}
            self._commands.move_to_end(key)
            if owner and state != 'queued':
                self._owned_requests.add(key)
            while len(self._commands) > self.max_entries:
                evicted, _ = self._commands.popitem(last=False)
                self._owned_requests.discard(evicted)
            return True

    def finish_task(self, request_id, state, reason, *, at_ms=None):
        self.record_command({'request_id': request_id}, state, reason, at_ms=at_ms)

    def observe(self, *, context=None, entities=None, face_perception=None,
                object_perception=None, at_ms=None):
        now = self._now(at_ms)
        with self._lock:
            if entities is not None:
                self._entities = copy.deepcopy(list(entities))
                self._observed_at = now
            if context is None:
                return
            task = context.active_task
            self._interaction = {'mode': context.mode, 'reason': context.last_reason,
                                 'task': None if task is None else {
                                     'kind': task.kind, 'request_id': task.command.get('request_id'),
                                     'deadline_ms': task.deadline_ms,
                                     'actor_person_track_id': task.command.get('actor_person_track_id')}}
            for kind, perception in (("face", face_perception), ("object", object_perception)):
                if perception is None:
                    continue
                channel_task = context.task_for(kind)
                if channel_task is not None:
                    self._observe_task(channel_task, perception, now)

    def _observe_task(self, task, perception, now):
        identification = perception.get('identification') or {}
        request_id = task.command.get('request_id') or task.command.get('command_id')
        target = perception.get('target') or {}
        if any(isinstance(source, dict) and source.get('request_id') is not None
               and str(source['request_id']) != str(request_id)
               for source in (perception, identification, target)):
            return
        reason = identification.get('reason') or perception.get('state') or 'searching'
        if 'unavailable' in str(reason) or perception.get('inference_source') == 'error':
            state = 'unavailable'
        elif identification.get('state') == 'ambiguous' or perception.get('state') == 'ambiguous':
            state = 'ambiguous'
        elif task.kind == 'face' and task.command.get('intent') == 'identify_face' and identification.get('state') != 'identified':
            state = 'searching'
            reason = identification.get('reason') or 'identity_unconfirmed'
        elif perception.get('target'):
            state = 'found'
            if not identification.get('reason'):
                reason = 'target_visible'
        else:
            state = 'searching'
        if not self.record_command(task.command, state, reason, at_ms=now):
            return
        key = str(task.command.get('request_id') or task.command.get('command_id') or '')
        if key in self._commands:
            self._commands[key].update(observed_at_ms=now,
                expires_at_ms=min(int(perception.get('expires_at_ms') or now + self.max_age_ms), now + self.max_age_ms))

    def snapshot(self, *, at_ms=None):
        now = self._now(at_ms)
        with self._lock:
            fresh = 0 <= now - self._observed_at <= self.max_age_ms
            commands = copy.deepcopy(list(self._commands.values()))
            for command in commands:
                if command.get('state') in OBSERVATION_STATES and (
                    command.get('expires_at_ms') is not None and now >= command['expires_at_ms']
                ):
                    command.update(state='searching', reason='observation_stale')
            return copy.deepcopy({'ok': True, 'runtime_session_id': self.session_id,
                'timestamp_ms': now, 'interaction': self._interaction,
                'observed_at_ms': self._observed_at or None,
                'entities_fresh': fresh, 'entities': self._entities if fresh else [],
                'commands': commands})
