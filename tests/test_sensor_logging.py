import csv
import datetime
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.integration.behaviour_engine import BehaviourEngine
from src.integration.sensor_logger import (
    FIELDNAMES,
    _build_row,
    run_sensor_logger,
)
from src.integration.sensor_manager import SensorManager


class SensorLoggingTests(unittest.TestCase):
    def test_removed_measurements_are_not_sensor_fields_or_csv_columns(self):
        snapshot = SensorManager().get_snapshot()

        self.assertNotIn("onset_strength", vars(snapshot.audio))
        self.assertNotIn("spectral_centroid", vars(snapshot.audio))
        self.assertNotIn("movement_intensity", vars(snapshot.visual))
        self.assertNotIn("onset_strength", FIELDNAMES)
        self.assertNotIn("spectral_centroid", FIELDNAMES)
        self.assertNotIn("movement_intensity", FIELDNAMES)

    def test_logger_publishes_initial_and_updated_behaviour(self):
        manager = SensorManager()
        stop_event = threading.Event()
        behaviours = []

        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "sensor_log.csv"
            logger_thread = threading.Thread(
                target=run_sensor_logger,
                args=(manager, stop_event),
                kwargs={
                    "output_file": output_file,
                    "interval_seconds": 0.01,
                    "on_behaviour_update": lambda state: behaviours.append(
                        state["overall_behaviour"]
                    ),
                },
            )
            logger_thread.start()
            time.sleep(0.03)
            manager.update_audio(
                lyric_emotion="joy",
                lyric_emotion_confidence=0.9,
            )
            time.sleep(0.03)
            manager.update_audio(
                lyric_emotion="joy",
                lyric_emotion_confidence=0.9,
            )
            time.sleep(0.03)
            stop_event.set()
            logger_thread.join(timeout=2)

        self.assertFalse(logger_thread.is_alive())
        self.assertEqual(behaviours[0], "listening")
        self.assertIn("happy", behaviours)

    def test_logger_publishes_servo_activity_to_shared_sensor_manager(self):
        manager = SensorManager()
        stop_event = threading.Event()
        manager.update_visual(wave_detected=True)

        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "sensor_log.csv"
            logger_thread = threading.Thread(
                target=run_sensor_logger,
                args=(manager, stop_event),
                kwargs={
                    "output_file": output_file,
                    "interval_seconds": 0.01,
                },
            )
            logger_thread.start()
            deadline = time.monotonic() + 1.0
            while not manager.servo_active and time.monotonic() < deadline:
                time.sleep(0.01)
            stop_event.set()
            logger_thread.join(timeout=2)

        self.assertFalse(logger_thread.is_alive())
        self.assertTrue(manager.servo_active)

    def test_transition_rows_preserve_each_intermediate_behaviour(self):
        manager = SensorManager()
        behaviour_engine = BehaviourEngine()

        manager.update_audio(
            lyric_emotion="joy",
            lyric_emotion_confidence=0.9,
        )
        emotion_transitions = behaviour_engine.update(manager.get_snapshot())
        manager.update_visual(wave_detected=True)
        snapshot = manager.get_snapshot()
        wave_transitions = behaviour_engine.update(snapshot)

        rows = [
            _build_row(snapshot, behaviour_engine.get_state(), transition)
            for transition in emotion_transitions + wave_transitions
        ]

        self.assertEqual(rows[0]["overall_behaviour"], "happy")
        self.assertEqual(rows[0]["social_response"], "idle")
        self.assertEqual(
            rows[1]["overall_behaviour"],
            "acknowledging + happy",
        )
        self.assertEqual(rows[1]["social_response"], "acknowledging")

    def test_sensor_group_timestamps_track_independent_updates(self):
        manager = SensorManager()
        manager.update_audio(lyrics="hello")
        first = manager.get_snapshot().audio

        self.assertIsNone(first.features_timestamp)
        self.assertIsNone(first.tempo_timestamp)
        self.assertEqual(first.lyrics_timestamp, first.timestamp)
        datetime.datetime.fromisoformat(first.timestamp_utc)

        manager.update_audio(rms=0.25, bpm=120.0)
        second = manager.get_snapshot().audio

        self.assertEqual(second.features_timestamp, second.timestamp)
        self.assertEqual(second.tempo_timestamp, second.timestamp)
        self.assertEqual(second.lyrics_timestamp, first.lyrics_timestamp)
        datetime.datetime.fromisoformat(second.features_timestamp_utc)

    def test_logger_clears_previous_run_and_writes_header(self):
        manager = SensorManager()
        stop_event = threading.Event()
        stop_event.set()

        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "sensor_log.csv"
            output_file.write_text("stale previous run data\n", encoding="utf-8")

            run_sensor_logger(manager, stop_event, output_file=output_file)

            with output_file.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.reader(csv_file))

        self.assertEqual(rows[0][0], "timestamp_utc")
        self.assertEqual(len(rows), 1)

    def test_logger_writes_latest_values_and_leaves_missing_values_blank(self):
        manager = SensorManager()
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "sensor_log.csv"
            logger_thread = threading.Thread(
                target=run_sensor_logger,
                args=(manager, stop_event),
                kwargs={
                    "output_file": output_file,
                    "interval_seconds": 0.01,
                },
            )
            logger_thread.start()
            time.sleep(0.03)
            manager.update_audio(
                rms=0.25,
                active=True,
                bpm=120.0,
                raw_bpm=124.0,
                bpm_confidence=0.73,
            )
            time.sleep(0.03)
            stop_event.set()
            logger_thread.join(timeout=2)

            self.assertFalse(logger_thread.is_alive())
            with output_file.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(rows[0]["audio_monotonic_time"], "")
        self.assertEqual(rows[0]["visual_monotonic_time"], "")
        self.assertEqual(rows[-1]["rms"], "0.25")
        self.assertEqual(rows[-1]["active"], "True")
        self.assertEqual(rows[-1]["bpm"], "120.0")
        self.assertEqual(rows[-1]["raw_bpm"], "124.0")
        self.assertEqual(rows[-1]["bpm_confidence"], "0.73")
        datetime.datetime.fromisoformat(rows[-1]["timestamp_utc"])

if __name__ == "__main__":
    unittest.main()
