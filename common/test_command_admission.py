"""Queue and clock regressions; no live transport."""
import json
import queue
import unittest
from common.room_command_subscriber import RoomCommandSubscriber
from common.vision_protocol import normalize_command, command_is_expired


class CommandAdmissionTests(unittest.TestCase):
    def test_global_clear_never_evicts_accepted_management(self):
        pending=queue.Queue(maxsize=2)
        s=RoomCommandSubscriber(None,'visual','test',pending)
        management={'action':'register_face','source':'http','face_id':'A','request_id':'A'}
        pending.put(management)
        pending.put({'action':'track_object','request_id':'old'})
        self.assertTrue(s._enqueue({'action':'clear_tracking','target':'visual','request_id':'stop'}))
        self.assertIn(management,list(pending.queue))

    def test_evicted_tracking_request_can_be_retried(self):
        pending=queue.Queue(maxsize=1)
        s=RoomCommandSubscriber(None,'visual','test',pending)
        wire=json.dumps({'type':'vision.command','action':'track_object','target':'object','query':'cup','request_id':'A'})
        command=s._parse_command(wire)
        self.assertTrue(s._enqueue(command))
        self.assertTrue(s._enqueue({'action':'clear_tracking','target':'visual','request_id':'stop'}))
        self.assertIsNotNone(s._parse_command(wire))

    def test_different_management_targets_do_not_share_generated_id(self):
        commands=[normalize_command({'type':'vision.command','action':'delete_face','target':'face','name':name},received_at_ms=1000) for name in ['Alice','Bob']]
        self.assertNotEqual(commands[0]['request_id'],commands[1]['request_id'])

    def test_same_wire_retry_retains_fallback_id(self):
        raw={'type':'vision.command','action':'delete_face','target':'face','name':'Alice'}
        self.assertEqual(normalize_command(raw,received_at_ms=1000)['request_id'],normalize_command(raw,received_at_ms=2000)['request_id'])

    def test_old_explicit_expiry_is_not_revived(self):
        c=normalize_command({'type':'vision.command','action':'delete_face','target':'face','name':'Alice','issued_at_ms':1000000,'expires_at_ms':1002000,'ttl_ms':2000},received_at_ms=2000000)
        self.assertTrue(command_is_expired(c,at_ms=2000000))

    def test_expired_asr_does_not_emit_fresh_dialogue_activity(self):
        from unittest.mock import patch
        pending=queue.Queue(); activities=queue.Queue()
        subscriber=RoomCommandSubscriber(None,'visual','test',pending,asr_activity_queue=activities)
        for text in ['看着杯子', '你好']:
            with patch('common.room_command_subscriber.time.time',return_value=2000):
                command=subscriber._parse_command(json.dumps({'type':'asr','text':text,'issued_at_ms':1000000,'expires_at_ms':1002000}))
            self.assertIsNone(command)
        self.assertTrue(activities.empty())


if __name__ == '__main__': unittest.main()

class DedicatedManagementQueueTests(unittest.TestCase):
    def test_management_is_independent_of_full_control_queue(self):
        control=queue.Queue(maxsize=1);management=queue.Queue(maxsize=1)
        s=RoomCommandSubscriber(None,'visual','test',control,management_queue=management)
        control.put({'action':'track_object'})
        self.assertTrue(s._enqueue({'action':'register_face','request_id':'A'}))
        self.assertTrue(s._enqueue({'action':'clear_tracking','target':'visual'}))
        self.assertEqual(management.get_nowait()['request_id'],'A')
