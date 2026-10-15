from __future__ import annotations

import unittest

from vision_service.ops.supervisor import backoff


class SupervisorTests(unittest.TestCase):
    def test_backoff_grows_and_is_capped(self) -> None:
        self.assertEqual([backoff(n) for n in (0, 1, 2, 3, 5, 10)], [2.0, 2.0, 4.0, 8.0, 32.0, 60.0])


if __name__ == "__main__":
    unittest.main()
