import unittest

import numpy as np

from src.audio.feature_logger import (
    _log_rms_state,
    calculate_features,
    is_known_hallucination,
)


class KnownHallucinationTests(unittest.TestCase):
    def test_calculate_features_only_publishes_rms_and_activity(self):
        samples = np.zeros(16000, dtype=np.float32)

        self.assertEqual(
            calculate_features(samples),
            {
                "rms": 0.0,
                "active": False,
            },
        )

    def test_filters_thank_you_for_watching_with_punctuation_and_case(self):
        self.assertTrue(
            is_known_hallucination("  Thank you for watching! ")
        )

    def test_does_not_filter_other_transcriptions(self):
        self.assertFalse(is_known_hallucination("Thank you for listening"))
        self.assertFalse(is_known_hallucination("Enjoy watching the show"))

    def test_logs_once_when_rms_reaches_zero_and_when_it_recovers(self):
        with self.assertLogs("src.audio.feature_logger", level="WARNING") as logs:
            was_zero = _log_rms_state(0.0, False)
            was_zero = _log_rms_state(0.0, was_zero)

        self.assertTrue(was_zero)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("exactly 0.0", logs.records[0].getMessage())

        with self.assertLogs("src.audio.feature_logger", level="INFO") as logs:
            was_zero = _log_rms_state(0.001, was_zero)

        self.assertFalse(was_zero)
        self.assertIn("no longer 0.0", logs.records[0].getMessage())


if __name__ == "__main__":
    unittest.main()
