import queue
import unittest
from unittest import mock

import numpy as np

from src.audio.feature_logger import (
    BpmTracker,
    _log_rms_state,
    _normalised_audio_rms,
    calculate_features,
    estimate_tempo,
    is_known_hallucination,
    should_estimate_tempo,
    transcription_worker,
)
from src.audio.key_config import MIN_RMS, SAMPLE_RATE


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


class TranscriptionRmsGateTests(unittest.TestCase):
    class StopAfterWait:
        def __init__(self):
            self.stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, _timeout):
            self.stopped = True

    def _run_worker(self, audio, rms_values=None):
        audio_buffer = mock.Mock()
        audio_buffer.snapshot_with_position.return_value = (
            20.0,
            audio,
            0,
        )
        whisper_model = mock.Mock()
        stop_event = self.StopAfterWait()
        output_queue = queue.Queue()
        sensor_manager = mock.Mock()

        rms_patch = (
            mock.patch(
                "src.audio.feature_logger._normalised_audio_rms",
                side_effect=rms_values,
            )
            if rms_values is not None
            else mock.patch(
                "src.audio.feature_logger._normalised_audio_rms",
                wraps=_normalised_audio_rms,
            )
        )

        with rms_patch as measure_rms:
            transcription_worker(
                audio_buffer,
                whisper_model,
                stop_event,
                output_queue,
                sensor_manager,
            )

        return whisper_model, output_queue, sensor_manager, measure_rms

    def test_quiet_window_is_skipped_without_downstream_updates(self):
        audio = np.full(SAMPLE_RATE * 20, MIN_RMS / 2, dtype=np.float32)

        with self.assertLogs("src.audio.feature_logger", level="INFO") as logs:
            model, output_queue, sensor_manager, _ = self._run_worker(audio)

        model.transcribe.assert_not_called()
        self.assertTrue(output_queue.empty())
        sensor_manager.update_audio.assert_not_called()
        skip_logs = [
            record.getMessage()
            for record in logs.records
            if "Skipping Whisper transcription" in record.getMessage()
        ]
        self.assertEqual(len(skip_logs), 1)
        self.assertIn(f"minimum {MIN_RMS:.4f}", skip_logs[0])
        self.assertIn("(0.0-20.0s)", skip_logs[0])
        self.assertIn("reason:", skip_logs[0])

    def test_rms_is_rechecked_immediately_before_whisper_submission(self):
        audio = np.full(SAMPLE_RATE * 20, MIN_RMS, dtype=np.float32)

        with self.assertLogs("src.audio.feature_logger", level="INFO") as logs:
            model, output_queue, sensor_manager, measure_rms = self._run_worker(
                audio,
                rms_values=[MIN_RMS, MIN_RMS / 2],
            )

        self.assertEqual(measure_rms.call_count, 2)
        model.transcribe.assert_not_called()
        self.assertTrue(output_queue.empty())
        sensor_manager.update_audio.assert_not_called()
        self.assertTrue(
            any(
                "Skipping Whisper transcription" in record.getMessage()
                for record in logs.records
            )
        )


class TempoPipelineTests(unittest.TestCase):
    def test_initial_estimation_waits_for_configured_window(self):
        self.assertFalse(
            should_estimate_tempo(
                now=10.0,
                last_tempo_update=-1.0,
                update_interval=1.0,
                available_seconds=7.99,
                window_seconds=8.0,
                active=True,
            )
        )
        self.assertTrue(
            should_estimate_tempo(
                now=10.0,
                last_tempo_update=-1.0,
                update_interval=1.0,
                available_seconds=8.0,
                window_seconds=8.0,
                active=True,
            )
        )

    def test_estimation_obeys_configured_refresh_interval(self):
        self.assertFalse(
            should_estimate_tempo(
                now=10.0,
                last_tempo_update=9.5,
                update_interval=1.0,
                available_seconds=8.0,
                window_seconds=8.0,
                active=True,
            )
        )
        self.assertTrue(
            should_estimate_tempo(
                now=10.5,
                last_tempo_update=9.5,
                update_interval=1.0,
                available_seconds=8.0,
                window_seconds=8.0,
                active=True,
            )
        )
        self.assertFalse(
            should_estimate_tempo(
                now=10.5,
                last_tempo_update=9.5,
                update_interval=1.0,
                available_seconds=8.0,
                window_seconds=8.0,
                active=False,
            )
        )

    def test_estimation_waits_for_servo_to_stop_and_window_to_refresh(self):
        common = {
            "last_tempo_update": 0.0,
            "update_interval": 1.0,
            "available_seconds": 8.0,
            "window_seconds": 8.0,
            "active": True,
        }

        self.assertFalse(
            should_estimate_tempo(
                now=10.0,
                servo_active=True,
                **common,
            )
        )
        self.assertFalse(
            should_estimate_tempo(
                now=10.0,
                servo_resume_at=18.0,
                **common,
            )
        )
        self.assertTrue(
            should_estimate_tempo(
                now=18.0,
                servo_resume_at=18.0,
                **common,
            )
        )

    def test_rolling_median_suppresses_isolated_outlier(self):
        tracker = BpmTracker()
        accepted = []
        for bpm in (120.0, 121.0, 119.0, 120.0, 180.0):
            _, filtered, _ = tracker.update(bpm, 0.8)
            accepted.append(filtered)

        self.assertEqual(accepted[-1], 120.0)
        self.assertEqual(tracker.raw_bpm, 180.0)
        self.assertEqual(tracker.confidence, 0.8)

    def test_half_and_double_time_estimates_keep_accepted_tempo(self):
        for alternate_bpm in (60.0, 240.0):
            with self.subTest(alternate_bpm=alternate_bpm):
                tracker = BpmTracker()
                tracker.update(120.0, 0.8)

                raw, accepted, confidence = tracker.update(
                    alternate_bpm,
                    0.6,
                )

                self.assertEqual(raw, alternate_bpm)
                self.assertEqual(accepted, 120.0)
                self.assertEqual(confidence, 0.6)
                self.assertEqual(list(tracker.history), [120.0])
                self.assertEqual(tracker.candidate_count, 0)

    def test_genuine_tempo_change_is_confirmed_after_three_estimates(self):
        tracker = BpmTracker()
        for bpm in (120.0, 120.0, 120.0):
            tracker.update(bpm, 0.8)

        for bpm in (140.0, 140.0, 140.0):
            _, filtered, _ = tracker.update(bpm, 0.7)

        self.assertEqual(filtered, 140.0)
        self.assertEqual(tracker.candidate_count, 0)

    def test_gradual_tempo_change_is_not_permanently_rejected(self):
        tracker = BpmTracker()
        for bpm in (120.0, 120.0, 120.0, 125.0, 130.0):
            tracker.update(bpm, 0.8)

        for bpm in (135.0, 140.0, 145.0):
            _, filtered, _ = tracker.update(bpm, 0.8)

        self.assertGreaterEqual(filtered, 130.0)

    def test_invalid_predictions_do_not_corrupt_history(self):
        tracker = BpmTracker()
        tracker.update(120.0, 0.8)
        tracker.update(121.0, 0.75)

        for invalid in (None, float("nan"), float("inf"), 0, -20):
            _, accepted, confidence = tracker.update(invalid, 0.99)
            self.assertEqual(accepted, 120.5)
            self.assertIsNone(confidence)

        _, accepted, _ = tracker.update(120.0, 0.81)
        self.assertEqual(accepted, 120.0)

    def test_reset_clears_history_after_sustained_inactivity(self):
        tracker = BpmTracker()
        tracker.update(120.0, 0.8)
        tracker.update(121.0, 0.7)
        tracker.reset()

        self.assertIsNone(tracker.accepted_bpm)
        self.assertIsNone(tracker.raw_bpm)
        self.assertIsNone(tracker.confidence)
        self.assertEqual(len(tracker.history), 0)

    def test_brief_inactive_period_does_not_clear_tracker(self):
        tracker = BpmTracker()
        tracker.update(120.0, 0.82)

        self.assertTrue(
            should_estimate_tempo(
                now=2.0,
                last_tempo_update=1.0,
                update_interval=1.0,
                available_seconds=8.0,
                window_seconds=8.0,
                active=False,
            ) is False
        )
        self.assertEqual(tracker.accepted_bpm, 120.0)
        self.assertEqual(tracker.confidence, 0.82)

    def test_raw_bpm_and_confidence_remain_associated(self):
        tracker = BpmTracker()
        raw, accepted, confidence = tracker.update(124.0, 0.73)

        self.assertEqual(raw, 124.0)
        self.assertEqual(accepted, 124.0)
        self.assertEqual(confidence, 0.73)

    def test_invalid_audio_snapshot_is_rejected_safely(self):
        model = mock.Mock()
        bpm, confidence = estimate_tempo(
            np.array([np.nan], dtype=np.float32),
            model,
        )
        self.assertIsNone(bpm)
        self.assertIsNone(confidence)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
