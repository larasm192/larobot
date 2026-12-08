import unittest

from src.camera.fps import RollingFrameRate


class RollingFrameRateTests(unittest.TestCase):
    def test_counts_unique_frames_over_elapsed_rolling_window(self):
        frame_rate = RollingFrameRate()
        frame_timestamps = (0, 200_000_000, 400_000_000, 600_000_000, 800_000_000)

        for frame_id, timestamp_ns in enumerate(frame_timestamps):
            self.assertTrue(frame_rate.record(frame_id, timestamp_ns))

        self.assertFalse(frame_rate.record(4, 900_000_000))
        self.assertIsNone(frame_rate.fps(999_000_000))
        self.assertAlmostEqual(frame_rate.fps(1_000_000_000), 5.0)
        self.assertAlmostEqual(frame_rate.fps(1_500_000_000), 2.0)

    def test_returns_zero_after_a_started_stream_stops(self):
        frame_rate = RollingFrameRate()
        frame_rate.record(10, 0)
        frame_rate.record(11, 100_000_000)

        self.assertEqual(frame_rate.fps(1_200_000_000), 0.0)

    def test_reports_unavailable_before_any_frames(self):
        self.assertIsNone(RollingFrameRate().fps(1_000_000_000))


if __name__ == "__main__":
    unittest.main()
