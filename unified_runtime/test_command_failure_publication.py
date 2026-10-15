"""Failed global stops must still revoke both independent coordinate slots."""
import unittest
from unittest.mock import patch

from unified_runtime import test_independent_publication as publication


class CommandFailurePublicationTests(unittest.TestCase):
    run_main = publication.IndependentPublicationTests.run_main

    def test_failed_global_clear_immediately_revokes_both_channels(self):
        with patch.object(publication._ObjectSelector, "apply_command", side_effect=RuntimeError("clear failed")):
            emitted, _ = self.run_main(frames=1, command={"action": "clear_tracking", "target": "all"})
        revoked = {item["payload"]["kind"] for item in emitted
                   if item["frame_id"] == 0 and item["payload"]["tracks"] == []}
        self.assertEqual(revoked, {"face", "object"})


if __name__ == "__main__":
    unittest.main()
