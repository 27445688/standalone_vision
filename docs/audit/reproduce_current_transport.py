#!/usr/bin/env python3
"""Deterministic audit reproductions. All gallery/SQLite writes use temporary directories.
No FaceEngine/model construction, network, camera, process spawning, or production writes.
Run: python3 docs/audit/reproduce_current_transport.py --project-root /path/to/standalone_vision
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import queue
import sys
import tempfile
import time
from unittest.mock import patch

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
args = parser.parse_args()
project_root = args.project_root.resolve()
if not (project_root / 'face_runtime' / 'face_library.py').is_file():
    parser.error('--project-root must name standalone_vision')
sys.path.insert(0, str(project_root))
import numpy as np
import cv2
from face_runtime.face_library import FaceLibrary, RegistrationSession, write_image
from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from common.room_command_subscriber import RoomCommandSubscriber
from common.vision_protocol import normalize_command, command_is_expired


def embed(image):
    """Synthetic, deterministic embeddings; never loads a learned model."""
    return np.array([1., 0.]) if float(image.mean()) < 100 else np.array([0., 1.])


def add_person(library, name, brightness):
    _, person = library.ensure_person(name, face_id=name)
    written = write_image(library.person_dir(person) / '0001.jpg',
                          np.full((100, 100, 3), brightness, dtype=np.uint8))
    assert written


def deletion_failure_leaves_old_index():
    with tempfile.TemporaryDirectory(prefix='jiqiren-audit-delete-') as directory:
        library = FaceLibrary(Path(directory))
        add_person(library, 'Alice', 20)
        add_person(library, 'Bob', 200)
        library.train(embed)
        error = None
        try:
            library.delete_person('Alice', lambda image: None)
        except RuntimeError as exc:
            error = str(exc)
        names = [person['name'] for person in library.load_db()['people']]
        matched = library.match([1., 0.])['name']
        retry = library.delete_person('Alice', embed)
        after_retry = library.match([1., 0.])['name']
        assert error is not None and names == ['Bob']
        assert matched == 'Alice' and after_retry == 'Alice'
        assert retry['deleted'] is False and retry['reason'] == 'not-found'
        return {'error': error, 'db_names': names, 'match_after_failure': matched,
                'retry': retry, 'match_after_retry': after_retry}


def partial_registration_survives_cancel_in_index():
    with tempfile.TemporaryDirectory(prefix='jiqiren-audit-registration-') as directory:
        library = FaceLibrary(Path(directory))
        add_person(library, 'Bob', 200)
        library.train(embed)
        session = RegistrationSession(library, 'Alice', target_samples=18,
                                      sample_gap_s=0, min_blur=0, face_id='Alice')
        saved, _ = session.try_capture(np.full((100, 100, 3), 20, dtype=np.uint8),
                                      100, 100, time.time())
        assert saved and session.saved == 1 and not session.complete
        library.delete_person('Bob', embed)
        before = library.match([1., 0.])['name']
        cancellation = session.cancel()
        after = library.match([1., 0.])['name']
        names = [person['name'] for person in library.load_db()['people']]
        assert before == 'Alice' and after == 'Alice' and names == []
        return {'saved': session.saved, 'target': session.target_samples,
                'match_before_completion': before, 'cancellation': cancellation,
                'db_names_after_cancel': names, 'match_after_cancel': after}


def full_queue_eviction_loses_accepted_work():
    pending = queue.Queue(maxsize=128)
    api = FaceRegistrationHttpApi({}, pending)  # In-memory SQLite; HTTP server is never started.
    subscriber = RoomCommandSubscriber(None, 'visual', 'audit', pending)
    try:
        accepted, _ = api.enqueue({'face_id': 'Alice', 'name': 'Alice'})
        for i in range(127):
            pending.put_nowait({'action': 'track_object', 'priority': 10, 'request_id': f'fill-{i}'})
        subscriber._enqueue({'action': 'clear_tracking', 'target': 'visual',
                             'source': 'brain', 'priority': 80, 'request_id': 'clear'})
        actions = [item['action'] for item in pending.queue]
        state = api.get_status('Alice')['state']
        assert int(accepted) == 202 and actions == ['clear_tracking'] and state == 'queued'
    finally:
        api.close()
    pending = queue.Queue(maxsize=1)
    subscriber = RoomCommandSubscriber(None, 'visual', 'audit', pending)
    raw = json.dumps({'type': 'vision.command', 'action': 'delete_face', 'target': 'face',
                      'name': 'Alice', 'request_id': 'delete_Alice'})
    parsed = subscriber._parse_command(raw)
    assert parsed is not None and subscriber._enqueue(parsed)
    subscriber._enqueue({'action': 'clear_tracking', 'target': 'visual',
                         'source': 'brain', 'priority': 80, 'request_id': 'clear'})
    retried = subscriber._parse_command(raw)
    assert retried is None
    return {'http_status': int(accepted), 'pending_actions_after_clear': actions,
            'http_operation_state': state, 'evicted_room_request_retry': retried}


def different_management_names_share_fallback_id():
    pending = queue.Queue(maxsize=128)
    subscriber = RoomCommandSubscriber(None, 'visual', 'audit', pending)
    first_payload = {'type': 'vision.command', 'action': 'delete_face', 'target': 'face', 'name': 'Alice'}
    second_payload = {**first_payload, 'name': 'Bob'}
    a = normalize_command(first_payload, received_at_ms=1_000_000)
    b = normalize_command(second_payload, received_at_ms=1_001_000)
    accepted_first = subscriber._parse_command(json.dumps(first_payload))
    accepted_second = subscriber._parse_command(json.dumps(second_payload))
    assert a['request_id'] == b['request_id']
    assert accepted_first is not None and accepted_second is None
    return {'first_name': 'Alice', 'second_name': 'Bob', 'shared_request_id': a['request_id'],
            'first_accepted': True, 'second_accepted': False}


def expired_command_is_rebased_to_fresh():
    payload = {'type': 'vision.command', 'action': 'delete_face', 'target': 'face',
               'name': 'Alice', 'request_id': 'old-delete', 'issued_at_ms': 1_000_000,
               'expires_at_ms': 1_002_000, 'ttl_ms': 2_000}
    result = normalize_command(payload, received_at_ms=2_000_000)
    assert command_is_expired(payload, at_ms=2_000_000)
    assert not command_is_expired(result, at_ms=2_000_000)
    assert result['issued_at_ms'] == 2_000_000 and result['expires_at_ms'] == 2_002_000
    return {'original_issued_at_ms': payload['issued_at_ms'], 'original_expires_at_ms': payload['expires_at_ms'],
            'received_at_ms': 2_000_000, 'rebased_issued_at_ms': result['issued_at_ms'],
            'rebased_expires_at_ms': result['expires_at_ms'], 'accepted_as_fresh': True}


def started_registration_has_no_deadline():
    pending = queue.Queue()
    api = FaceRegistrationHttpApi({}, pending)
    try:
        with patch('unified_runtime.face_registration_api.time.time', return_value=1_000):
            api.enqueue({'face_id': 'Alice', 'name': 'Alice'})
            command = pending.get_nowait()
            api.record_events([{**command, 'state': 'started'}])
        with patch('unified_runtime.face_registration_api.time.time', return_value=86_401_000):
            state = api.get_status('Alice')['state']
            another_code = int(api.enqueue({'face_id': 'Bob', 'name': 'Bob'})[0])
            delete_code = int(api.enqueue_delete({'face_id': 'Alice'})[0])
        assert state == 'started' and another_code == 409 and delete_code == 409
        return {'elapsed_days': 1000, 'state': state,
                'another_registration_status': another_code, 'same_identity_delete_status': delete_code}
    finally:
        api.close()


CASES = [
    ('deletion_failure_leaves_old_index', deletion_failure_leaves_old_index,
     ['face_runtime/face_library.py:615-641', 'unified_runtime/face_engine.py:353-379']),
    ('partial_registration_survives_cancel_in_index', partial_registration_survives_cancel_in_index,
     ['face_runtime/face_library.py:436-469', 'face_runtime/face_library.py:756-788',
      'unified_runtime/face_registration_api.py:362-364']),
    ('full_queue_eviction_loses_accepted_work', full_queue_eviction_loses_accepted_work,
     ['common/room_command_subscriber.py:174-236', 'unified_runtime/main.py:284-306',
      'unified_runtime/face_registration_api.py:407-413', 'unified_runtime/face_registration_api.py:486-501']),
    ('different_management_names_share_fallback_id', different_management_names_share_fallback_id,
     ['common/vision_protocol.py:571-590', 'common/room_command_subscriber.py:313-337']),
    ('expired_command_is_rebased_to_fresh', expired_command_is_rebased_to_fresh,
     ['common/vision_protocol.py:598-614', 'common/room_command_subscriber.py:319-337']),
    ('started_registration_has_no_deadline', started_registration_has_no_deadline,
     ['unified_runtime/face_registration_api.py:486-501', 'unified_runtime/face_engine.py:831-850',
      'unified_runtime/main.py:465-473']),
]
results = []
for name, function, evidence in CASES:
    logs = io.StringIO()
    try:
        with contextlib.redirect_stdout(logs):
            observed = function()
        results.append({'case': name, 'assertions_passed': True, 'unified_entrypoint_applies': True,
                        'evidence': evidence, 'observed': observed,
                        'scope': 'Local deterministic behavior; no production/real-model/network validation.'})
    except Exception as exc:
        results.append({'case': name, 'assertions_passed': False, 'error': repr(exc), 'logs': logs.getvalue()})
report = {'project_root': str(project_root), 'python': sys.version.split()[0],
          'numpy': np.__version__, 'opencv': cv2.__version__,
          'all_assertions_passed': all(item['assertions_passed'] for item in results),
          'writes': 'TemporaryDirectory galleries and in-memory SQLite only; bytecode disabled.',
          'results': results}
print(json.dumps(report, ensure_ascii=False, indent=2))
sys.exit(0 if report['all_assertions_passed'] else 1)
