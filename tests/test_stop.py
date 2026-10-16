from __future__ import annotations

import unittest
from types import SimpleNamespace

from vision_service.ops.stop import module_of, targets


def proc(pid: int, *cmdline: str) -> SimpleNamespace:
    return SimpleNamespace(pid=pid, info={"cmdline": list(cmdline)})


class StopTests(unittest.TestCase):
    def test_port_owner_names_the_listening_process(self) -> None:
        import os
        import socket

        from vision_service.ops.stop import port_owner

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            owner = port_owner(listener.getsockname()[1])
        self.assertIsNotNone(owner)
        self.assertTrue(owner.startswith(f"PID {os.getpid()}:"))

    def test_module_of(self) -> None:
        self.assertEqual(module_of(["python.exe", "-u", "-m", "vision_service", "--headless"]), "vision_service")
        self.assertIsNone(module_of(["python.exe", "script.py"]))
        self.assertIsNone(module_of(None))

    def test_selects_services_and_supervisors_first_but_never_itself(self) -> None:
        processes = [proc(10, "python", "-m", "vision_service", "--source", "camera"),
                     proc(11, "python", "-m", "camera_sender", "--robot", "A"),
                     proc(12, "python", "-m", "vision_service.ops.supervisor"),
                     proc(13, "python", "-m", "vision_service.ops.stop"),
                     proc(14, "python", "-m", "http.server"),
                     proc(15, "python", "-m", "vision_service")]
        chosen = targets(processes, {"vision_service", "vision_service.ops.supervisor"}, own_pid=15)
        self.assertEqual([process.pid for process in chosen], [12, 10])
        with_camera = targets(processes, {"vision_service", "vision_service.ops.supervisor", "camera_sender"}, 99)
        self.assertEqual([process.pid for process in with_camera], [12, 10, 11, 15])


if __name__ == "__main__":
    unittest.main()
