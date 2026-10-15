"""Gallery and management regressions using temporary data and synthetic features."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from face_runtime.face_library import FaceLibrary, RegistrationSession, write_image
from unified_runtime.face_engine import FaceEngine
from unified_runtime.face_registration_api import FaceRegistrationHttpApi


def embed(image):
    return np.array([1., 0.]) if image.mean() < 100 else np.array([0., 1.])


def add(library, name, brightness):
    _, person = library.ensure_person(name, face_id=name)
    assert write_image(library.person_dir(person) / '0001.jpg', np.full((100, 100, 3), brightness, np.uint8))
    return person


def bare_engine(library):
    engine = object.__new__(FaceEngine)
    engine.library = library
    engine.backend = SimpleNamespace(embed_crop=embed)
    engine.registration = None
    engine.registration_request_id = None
    engine.registration_operation_id = None
    engine.registration_config = {'samples': 18, 'sample_gap_s': 0, 'min_face_width': 1,
                                  'min_blur': 0, 'timeout_ms': 120000, 'idle_timeout_ms': 30000}
    engine._index_worker = None
    engine._library_revision = library.index_revision
    engine.tracker = SimpleNamespace(tracks={})
    return engine


class GalleryLifecycleTests(unittest.TestCase):
    def test_delete_never_reembeds_remaining_people(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Alice', 20); add(library, 'Bob', 200)
            library.train(embed)
            calls = []
            def unavailable(image):
                calls.append(image)
                return embed(image)
            result = library.delete_person('Alice', unavailable)
            self.assertTrue(result['deleted'])
            self.assertEqual(len(calls), 0, 'Deleting an indexed identity must not invoke any embedder')
            self.assertIsNone(library.match([1., 0.])['name'])
            self.assertEqual(library.match([0., 1.])['name'], 'Bob')
            self.assertFalse(library.delete_person('Alice', unavailable)['deleted'])

    def test_failed_index_commit_revokes_deleted_identity_and_retry_repairs(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Alice', 20); add(library, 'Bob', 200)
            library.train(embed)
            replace = os.replace
            def fail_index(source, destination):
                if Path(destination) == library.index_path:
                    raise OSError('index replace denied')
                return replace(source, destination)
            with patch('face_runtime.face_library.os.replace', side_effect=fail_index):
                with self.assertRaisesRegex(OSError, 'index replace denied'):
                    library.delete_person('Alice', embed)
            self.assertIsNone(library.match([1., 0.])['name'])
            restarted = FaceLibrary(Path(directory))
            self.assertIsNone(restarted.match([1., 0.])['name'])
            restarted.delete_person('Alice', embed)
            self.assertEqual(restarted.person_names(), ['Bob'])
            restarted.train(embed, repair_orphans=True)
            self.assertIsNone(restarted.match([1., 0.])['name'])

    def test_unfinished_registration_is_not_visible_to_delete_or_cancel(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=18,
                                          sample_gap_s=0, min_blur=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            person = library.resolve_face_id('Alice')
            self.assertEqual(library.image_files(library.person_dir(person)), [])
            library.delete_person('Bob', embed)
            self.assertIsNone(library.match([1., 0.])['name'])
            session.cancel()
            self.assertIsNone(library.match([1., 0.])['name'])
            self.assertEqual(library.load_db()['people'], [])
            self.assertFalse(session.directory.exists())

    def test_existing_identity_stays_registered_while_new_samples_are_staged(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Alice', 20); add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=2, min_blur=0, sample_gap_s=0)
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            library.delete_person('Bob', embed)
            self.assertEqual(library.match([1., 0.])['name'], 'Alice')
            session.cancel()
            self.assertEqual(library.match([1., 0.])['name'], 'Alice')
            self.assertEqual(len(library.image_files(library.person_dir(library.resolve_face_id('Alice')))), 1)

    def test_new_index_keeps_its_own_labels_when_sidecar_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Alice', 20); library.train(embed)
            library.labels_path.write_text('{"1":"Bob"}', encoding='utf-8')
            self.assertEqual(library.match([1., 0.])['name'], 'Alice')

    def test_legacy_hot_reload_retries_if_files_change_during_read(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            def install(label, name, vector):
                staged = Path(directory) / 'next.npz'
                np.savez_compressed(staged, embeddings=np.array([vector], np.float32),
                                    labels=np.array([label], np.int32), embedding_model=np.array('arcface'))
                os.replace(staged, library.index_path)
                library.labels_path.write_text(json.dumps({str(label): name}), encoding='utf-8')
            install(1, 'Alice', [1., 0.])
            read_labels = library._read_labels
            def replace_before_labels():
                install(2, 'Bob', [0., 1.])
                library._read_labels = read_labels
                return read_labels()
            library._read_labels = replace_before_labels
            self.assertEqual(library.match([0., 1.])['name'], 'Bob')
            self.assertIsNone(library.match([1., 0.])['name'])

    def test_owner_poll_times_out_registration_without_more_video(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = bare_engine(FaceLibrary(Path(directory)))
            with patch('unified_runtime.face_engine.time.time', return_value=1000):
                engine.apply_command({'action': 'register_face', 'face_id': 'Alice', 'name': 'Alice',
                                      'request_id': 'Alice', 'source': 'http', '_face_operation_id': 'op-A'})
            with patch('unified_runtime.face_engine.time.time', return_value=1031):
                events = engine.poll_background()
            self.assertTrue(any(event.get('state') == 'failed' and event.get('error') == 'registration_idle_timeout' for event in events))
            self.assertIsNone(engine.registration)
            self.assertEqual(engine.library.load_db()['people'], [])

    def test_restart_discards_interrupted_staging_without_registering_it(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=2, min_blur=0, sample_gap_s=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            restarted = FaceLibrary(Path(directory))
            self.assertTrue(callable(getattr(restarted, 'recover_interrupted_registrations', None)), 'Startup recovery is missing')
            restarted.recover_interrupted_registrations()
            self.assertFalse(session.directory.exists())
            self.assertIsNone(restarted.resolve_face_id('Alice'))
            self.assertEqual(restarted.match([0., 1.])['name'], 'Bob')

    def test_legacy_partial_samples_are_quarantined_before_startup_training(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            person = add(library, 'Alice', 20)
            db = library.load_db(); db['people'][0]['registration_state'] = 'registering'; library.save_db(db)
            original = library.image_files(library.person_dir(person))[0].read_bytes()
            library.recover_interrupted_registrations()
            self.assertEqual(library.image_files(library.person_dir(person)), [])
            quarantined = list((library.root / '.registration_quarantine').rglob('*.jpg'))
            self.assertEqual(len(quarantined), 1)
            self.assertEqual(quarantined[0].read_bytes(), original)

    def test_restart_rolls_back_candidate_index_when_db_commit_was_interrupted(self):
        class ProcessInterrupted(BaseException):
            pass
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=1, min_blur=0, sample_gap_s=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            save = library.save_db
            def interrupted_commit(db):
                person = library.find_person(db, 'Alice')
                if person is not None and person.get('registration_state') == 'completed':
                    raise ProcessInterrupted()
                save(db)
            with patch.object(library, 'save_db', side_effect=interrupted_commit):
                with self.assertRaises(ProcessInterrupted):
                    session.finalize(embed)
            restarted = FaceLibrary(Path(directory))
            self.assertTrue(callable(getattr(restarted, 'recover_interrupted_registrations', None)), 'Startup recovery is missing')
            restarted.recover_interrupted_registrations()
            self.assertIsNone(restarted.resolve_face_id('Alice'))
            self.assertIsNone(restarted.match([1., 0.])['name'])
            self.assertEqual(restarted.match([0., 1.])['name'], 'Bob')
            self.assertFalse(session.directory.exists())

    def test_failed_rollback_keeps_journal_for_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=1, min_blur=0, sample_gap_s=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            save, replace = library.save_db, os.replace
            def fail_db_commit(db):
                person = library.find_person(db, 'Alice')
                if person is not None and person.get('registration_state') == 'completed':
                    raise OSError('db commit failed')
                save(db)
            def fail_rollback(source, destination):
                if Path(destination) == library.index_path and '.rollback.' in Path(source).name:
                    raise OSError('rollback denied')
                return replace(source, destination)
            with patch.object(library, 'save_db', side_effect=fail_db_commit), patch('face_runtime.face_library.os.replace', side_effect=fail_rollback):
                with self.assertRaises(RuntimeError):
                    session.finalize(embed)
            self.assertTrue((session.directory / 'session.json').exists())
            self.assertIsNone(library.match([1., 0.])['name'])
            restarted = FaceLibrary(Path(directory))
            restarted.recover_interrupted_registrations()
            self.assertFalse(session.directory.exists())
            self.assertIsNone(restarted.resolve_face_id('Alice'))
            self.assertEqual(restarted.match([0., 1.])['name'], 'Bob')

    def test_failed_finalize_cleans_staging_without_harming_existing_gallery(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            add(library, 'Bob', 200); library.train(embed)
            session = RegistrationSession(library, 'Alice', target_samples=1, min_blur=0, sample_gap_s=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            with self.assertRaises(RuntimeError):
                session.finalize(lambda image: None)
            self.assertFalse(session.directory.exists())
            self.assertIsNone(library.resolve_face_id('Alice'))
            self.assertEqual(library.match([0., 1.])['name'], 'Bob')

    def test_cancel_after_completed_db_commit_does_not_remove_committed_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            session = RegistrationSession(library, 'Alice', target_samples=1, min_blur=0, sample_gap_s=0, face_id='Alice')
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            session.finalize(embed)
            session.cancel()
            self.assertEqual(library.match([1., 0.])['name'], 'Alice')
            self.assertEqual(len(library.image_files(library.person_dir(library.resolve_face_id('Alice')))), 1)

    def test_cancellation_before_index_install_cannot_publish_candidate(self):
        from unified_runtime.face_index_worker import BackgroundFaceIndex
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            engine = bare_engine(library)
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({'enabled': False}, pending, face_library=library)
            self.addCleanup(api.close)
            api.enqueue({'face_id': 'Alice', 'name': 'Alice', 'samples': 1})
            api.record_events(engine.apply_command(pending.get_nowait()))
            session = engine.registration
            session.try_capture(np.full((100, 100, 3), 20, np.uint8), 100, 100, time.time())
            worker = BackgroundFaceIndex(library, lambda: SimpleNamespace(load=lambda: None, embed_crop=embed), session)
            worker.thread.join(3)
            self.assertFalse(worker.thread.is_alive())
            engine._index_worker = worker
            engine.registration_cancel_requested = api.is_cancel_requested
            api.enqueue_cancel({'face_id': 'Alice'})
            api.record_events(engine.poll_background())
            api.record_events(engine.apply_command(pending.get_nowait()))
            self.assertEqual(api.get_status('Alice', action='register_face')['state'], 'cancelled')
            self.assertEqual(api.get_status('Alice', action='cancel_register_face')['state'], 'completed')
            self.assertTrue(api.get_status('Alice', action='cancel_register_face')['cancelled'])
            self.assertIsNone(library.match([1., 0.])['name'])
            self.assertFalse(library.index_path.exists())
            self.assertFalse(session.directory.exists())

    def test_late_cancel_never_ends_a_new_registration_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = bare_engine(FaceLibrary(Path(directory)))
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({'enabled': False}, pending, face_library=engine.library)
            self.addCleanup(api.close)
            api.enqueue({'face_id': 'Alice', 'name': 'Alice'})
            api.record_events(engine.apply_command(pending.get_nowait()))
            api.enqueue_cancel({'face_id': 'Alice'})
            old_cancel = pending.get_nowait()
            api.record_events(engine.apply_command(old_cancel))
            api.enqueue({'face_id': 'Alice'})
            new_command = pending.get_nowait()
            api.record_events(engine.apply_command(new_command))
            api.record_events(engine.apply_command(old_cancel))
            self.assertIsNotNone(engine.registration)
            self.assertEqual(engine.registration_operation_id, new_command['_face_operation_id'])
            self.assertEqual(api.get_status('Alice', action='register_face')['state'], 'started')
            engine.close()

    def test_http_can_cancel_a_room_started_registration_by_its_face_id(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = bare_engine(FaceLibrary(Path(directory)))
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({'enabled': False}, pending, face_library=engine.library)
            self.addCleanup(api.close)
            api.record_events(engine.apply_command({'action': 'register_face', 'name': 'Alice',
                                                    'source': 'brain', 'request_id': 'room-registration'}))
            face_id = engine.registration.face_id
            code, _ = api.enqueue_cancel({'face_id': face_id})
            self.assertEqual(code, 202)
            api.record_events(engine.apply_command(pending.get_nowait()))
            self.assertIsNone(engine.registration)
            self.assertEqual(api.get_status(face_id, action='register_face')['state'], 'cancelled')

    def test_http_cancel_targets_one_registration_and_has_queryable_result(self):
        with tempfile.TemporaryDirectory() as directory:
            library = FaceLibrary(Path(directory))
            engine = bare_engine(library)
            pending = queue.Queue()
            api = FaceRegistrationHttpApi({'enabled': False}, pending, face_library=library)
            self.addCleanup(api.close)
            self.assertTrue(callable(getattr(api, 'enqueue_cancel', None)), 'HTTP cancellation entrypoint is missing')
            api.enqueue({'face_id': 'Alice', 'name': 'Alice'})
            self.assertEqual(api.enqueue_cancel({'face_id': 'Bob'})[0], 404)
            self.assertEqual(api.enqueue_cancel({'face_id': 'Alice'})[0], 202)
            while not pending.empty():
                api.record_events(engine.apply_command(pending.get_nowait()))
            self.assertIsNone(engine.registration)
            self.assertEqual(api.get_status('Alice', action='register_face')['state'], 'cancelled')
            self.assertEqual(api.get_status('Alice', action='cancel_register_face')['state'], 'completed')
            self.assertEqual(api.enqueue({'face_id': 'Alice'})[0], 202)


if __name__ == '__main__':
    unittest.main()
