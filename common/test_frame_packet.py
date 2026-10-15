from __future__ import annotations

import unittest

import numpy as np

from .frame_packet import FramePacket, SharedFrameCache


class FramePacketTests(unittest.TestCase):
    def test_packet_uses_the_decoded_frame_dimensions(self) -> None:
        packet = FramePacket(
            camera_id="reb_vision",
            frame_id=42,
            captured_at_ms=1234,
            frame=np.zeros((48, 64, 3), dtype=np.uint8),
        )
        self.assertEqual(packet.frame_id, 42)
        self.assertEqual(packet.width, 64)
        self.assertEqual(packet.height, 48)

    def test_shared_analysis_frame_is_resized_once(self) -> None:
        import cv2

        source = FramePacket(
            "reb_vision",
            9,
            1009,
            np.zeros((1440, 2560, 3), dtype=np.uint8),
        )
        cache = SharedFrameCache(source, cv2)
        first = cache.fit(1280, 720)
        second = cache.fit(1280, 720)
        self.assertIs(first, second)
        self.assertEqual((first.width, first.height), (1280, 720))
        self.assertEqual(cache.cache_hits, 1)

    def test_four_by_three_source_remains_four_by_three(self) -> None:
        import cv2

        source = FramePacket(
            "reb_vision",
            1,
            1,
            np.zeros((1200, 1600, 3), dtype=np.uint8),
        )
        analysis = SharedFrameCache(source, cv2).fit(1280, 720)
        self.assertEqual((analysis.width, analysis.height), (960, 720))


if __name__ == "__main__":
    unittest.main()
