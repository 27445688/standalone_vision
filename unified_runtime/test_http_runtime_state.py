"""Loopback HTTP contract, temporary state, no camera or model initialization."""
import json
from pathlib import Path
import queue
import tempfile
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from face_runtime.face_library import FaceLibrary
from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from unified_runtime.face_engine import FaceEngine
from unified_runtime.runtime_status import RuntimeStatus


class HttpRuntimeStateTests(unittest.TestCase):
    def test_authenticated_state_and_cancelled_queue_have_consistent_http_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); pending=queue.Queue(); status=RuntimeStatus()
            api=FaceRegistrationHttpApi({'host':'127.0.0.1','port':0,'require_auth':True,
                                         'auth_token_env':'VISION_TEST_UNUSED_TOKEN'},pending,
                face_library=FaceLibrary(root/'gallery'),state_path=root/'operations.sqlite3',
                vision_state_provider=status.snapshot)
            api.start()
            base=api.url.removesuffix('/api/face/register')
            def call(path, payload=None, authenticated=True):
                headers={'Content-Type':'application/json'}
                if authenticated:headers['Authorization']='Bearer '+api._auth_token
                request=Request(base+path,headers=headers,
                                data=None if payload is None else json.dumps(payload).encode())
                with urlopen(request,timeout=2) as response:
                    return response.status,json.load(response)
            try:
                with self.assertRaises(HTTPError) as denied:call('/api/vision/state',authenticated=False)
                self.assertEqual(denied.exception.code,401)
                status.record_command({'action':'track_object','request_id':'look'},'rejected','actor_ambiguous')
                code,result=call('/api/vision/state')
                self.assertEqual(code,200)
                self.assertEqual(result['commands'][-1]['reason'],'actor_ambiguous')
                self.assertEqual(call('/api/face/register',{'face_id':'A','name':'Alice'})[0],202)
                self.assertEqual(call('/api/face/cancel',{'face_id':'A'})[0],202)
                register,cancel=pending.get_nowait(),pending.get_nowait()
                self.assertTrue(api.is_cancel_requested('A',register['_face_operation_id']))
                # Same owner action as main's before-start cancellation branch.
                api.record_events([{**register,'state':'cancelled','reason':'cancelled_before_start'}])
                engine=FaceEngine.__new__(FaceEngine);engine.registration=None
                api.record_events(engine.apply_command(cancel))
                self.assertEqual(call('/api/face/register/A')[1]['state'],'cancelled')
                result=call('/api/face/cancel/A')[1]
                self.assertEqual(result['state'],'completed')
                self.assertTrue(result['cancelled'])
            finally:
                api.close()


if __name__ == '__main__':unittest.main()
