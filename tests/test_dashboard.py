import os
import importlib
import sys
import threading
import types
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.audio.key_config import MIN_RMS
from src.dashboard.state import (
    MAX_BPM_SAMPLES,
    MAX_RMS_SAMPLES,
    MonitorState,
)
from src.dashboard.window import (
    BehaviourUpdateRelay,
    LiveMonitorWindow,
)
from src.integration.sensor_manager import SensorManager


class MonitorStateTests(unittest.TestCase):
    def setUp(self):
        self.manager = SensorManager()
        self.state = MonitorState(confidence_cutoff=0.70)

    def test_live_metrics_and_confident_bpm(self):
        self.manager.update_audio(
            rms=0.025,
            active=True,
            bpm=124.0,
            bpm_confidence=0.70,
        )
        snapshot = self.manager.get_snapshot()

        view = self.state.update(snapshot, snapshot.audio.timestamp)

        self.assertEqual(view.connection, "LIVE")
        self.assertEqual(view.rms, 0.025)
        self.assertTrue(view.active)
        self.assertEqual(view.bpm, 124.0)
        self.assertEqual(view.confidence, 0.70)
        self.assertTrue(view.bpm_reliable)
        self.assertEqual(self.state.bpm_history[-1][1], 124.0)

    def test_low_confidence_is_tentative_and_creates_graph_gap(self):
        self.manager.update_audio(
            rms=0.02,
            active=True,
            bpm=100.0,
            bpm_confidence=0.69,
        )
        snapshot = self.manager.get_snapshot()

        view = self.state.update(snapshot, snapshot.timestamp)

        self.assertEqual(view.bpm, 100.0)
        self.assertFalse(view.bpm_reliable)
        self.assertIsNone(self.state.bpm_history[-1][1])

    def test_missing_bpm_is_a_graph_gap(self):
        self.manager.update_audio(bpm=None, bpm_confidence=None)
        snapshot = self.manager.get_snapshot()

        view = self.state.update(snapshot, snapshot.timestamp)

        self.assertIsNone(view.bpm)
        self.assertIsNone(view.confidence)
        self.assertIsNone(self.state.bpm_history[-1][1])

    def test_bpm_without_live_feature_data_is_not_confirmed(self):
        self.manager.update_audio(bpm=118.0, bpm_confidence=0.95)
        snapshot = self.manager.get_snapshot()

        view = self.state.update(snapshot, snapshot.timestamp)

        self.assertEqual(view.connection, "WAITING")
        self.assertIsNone(view.bpm)
        self.assertIsNone(self.state.bpm_history[-1][1])

    def test_feature_staleness_is_not_shown_as_audio_inactivity(self):
        self.manager.update_audio(rms=MIN_RMS, active=True)
        snapshot = self.manager.get_snapshot()
        self.state.update(snapshot, snapshot.audio.features_timestamp)

        view = self.state.update(
            snapshot,
            snapshot.audio.features_timestamp + 1.1,
        )

        self.assertEqual(view.connection, "STALE DATA")
        self.assertIsNone(view.rms)
        self.assertIsNone(view.active)
        self.assertIsNone(self.state.rms_history[-1][1])

    def test_missing_pipeline_transitions_from_waiting_to_no_signal(self):
        snapshot = self.manager.get_snapshot()

        waiting = self.state.update(snapshot, snapshot.timestamp)
        no_signal = self.state.update(snapshot, snapshot.timestamp + 2.1)

        self.assertEqual(waiting.connection, "WAITING")
        self.assertEqual(no_signal.connection, "NO SIGNAL")

    def test_audio_inactivity_is_preserved_while_pipeline_is_live(self):
        self.manager.update_audio(rms=MIN_RMS - 0.0001, active=False)
        snapshot = self.manager.get_snapshot()

        view = self.state.update(snapshot, snapshot.audio.features_timestamp)

        self.assertEqual(view.connection, "LIVE")
        self.assertFalse(view.active)

    def test_histories_are_bounded(self):
        for index in range(MAX_RMS_SAMPLES + 20):
            self.manager.update_audio(
                rms=0.01,
                active=True,
                bpm=100.0 + index,
                bpm_confidence=0.9,
            )
            snapshot = self.manager.get_snapshot()
            self.state.update(snapshot, snapshot.timestamp)

        self.assertEqual(len(self.state.rms_history), MAX_RMS_SAMPLES)
        self.assertEqual(len(self.state.bpm_history), MAX_BPM_SAMPLES)


class DashboardWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(
            ["Larobot Live Monitor tests"]
        )

    def test_refresh_and_close(self):
        manager = SensorManager()
        stop_event = threading.Event()
        manager.update_audio(
            rms=0.02,
            active=True,
            bpm=120.0,
            bpm_confidence=0.9,
        )

        window = LiveMonitorWindow(manager, stop_event)
        window.refresh()

        self.assertEqual(window.bpm_value.text(), "120")
        self.assertEqual(window.confidence_label.text(), "Confidence  90%")
        self.assertEqual(window.rms_value.text(), "0.02000")
        self.assertEqual(window.activity_label.text(), "AUDIO ACTIVE")

        window.show()
        self.app.processEvents()
        window.close()
        self.app.processEvents()
        self.assertTrue(stop_event.is_set())
        self.assertFalse(window.timer.isActive())

    def test_camera_preview_uses_bgr_stride_and_detaches_frame_memory(self):
        manager = SensorManager()
        window = LiveMonitorWindow(manager, threading.Event())
        backing = np.zeros((4, 8, 3), dtype=np.uint8)
        frame = backing[:, 1:7]
        frame[:] = (10, 20, 30)

        window.set_camera_frame(frame, 1, 15.0, 7.0)
        frame[:] = 0

        image = window.camera_preview.pixmap().toImage()
        color = image.pixelColor(image.width() // 2, image.height() // 2)

        self.assertEqual(window.camera_fps_label.text(), "CAM  15.0")
        self.assertEqual(window.vision_fps_label.text(), "VISION  7.0")
        self.assertEqual(window.preview_fps_label.text(), "PREVIEW  --")
        self.assertEqual(
            (color.red(), color.green(), color.blue()),
            (30, 20, 10),
        )
        self.assertEqual(window.camera_status_label.text(), "LIVE")

        received_at = window._last_camera_frame_time
        window.set_camera_frame(
            np.zeros((4, 8, 3), dtype=np.uint8),
            1,
            15.0,
            7.0,
        )
        self.assertEqual(window._last_camera_frame_time, received_at)
        unchanged = window.camera_preview.pixmap().toImage()
        unchanged_color = unchanged.pixelColor(
            unchanged.width() // 2,
            unchanged.height() // 2,
        )
        self.assertEqual(
            (unchanged_color.red(), unchanged_color.green(), unchanged_color.blue()),
            (30, 20, 10),
        )
        window.close()

    def test_stale_camera_keeps_last_image_and_recovers_to_live(self):
        window = LiveMonitorWindow(SensorManager(), threading.Event())
        frame = np.zeros((4, 8, 3), dtype=np.uint8)
        frame[:] = (10, 20, 30)
        window.set_camera_frame(frame, 1, 15.0, 7.0)
        displayed_before_stale = window.camera_preview.pixmap().toImage()

        window._last_camera_frame_time -= 2.1
        window.refresh()

        self.assertEqual(window.camera_status_label.text(), "STALE")
        displayed_while_stale = window.camera_preview.pixmap().toImage()
        self.assertEqual(displayed_while_stale, displayed_before_stale)

        window.set_camera_frame(frame, 2, 15.0, 7.0)
        self.assertEqual(window.camera_status_label.text(), "LIVE")
        window.close()

    def test_perception_and_behaviour_values_use_existing_outputs(self):
        manager = SensorManager()
        manager.update_visual(
            face_detected=True,
            person_present=True,
            hand_detected=True,
            palm_open=False,
            wave_detected=True,
        )
        manager.update_audio(
            lyrics="Hello there",
            lyric_emotion="joy",
            lyric_emotion_confidence=0.82,
        )
        window = LiveMonitorWindow(manager, threading.Event())
        window.set_camera_frame(
            np.zeros((2, 2, 3), dtype=np.uint8),
            1,
            15.0,
            7.0,
        )
        window.refresh()

        self.assertIn("DETECTED", window.face_label.text())
        self.assertIn("PRESENT", window.presence_label.text())
        self.assertIn("DETECTED", window.wave_label.text())
        self.assertIn("CLOSED", window.palm_label.text())
        self.assertEqual(window.lyrics_label.text(), "Hello there")
        self.assertEqual(window.emotion_label.text(), "joy  ·  score 0.82")

        manager.update_visual(face_detected=True, person_present=False)
        window.refresh()
        self.assertIn("DETECTED", window.face_label.text())
        self.assertIn("NOT DETECTED", window.presence_label.text())

        manager.update_visual(hand_detected=False, palm_open=False)
        window.set_camera_frame(
            np.zeros((2, 2, 3), dtype=np.uint8),
            2,
            15.0,
            7.0,
        )
        window.refresh()
        self.assertIn("UNAVAILABLE", window.palm_label.text())

        window._last_camera_frame_time -= 2.0
        window.refresh()
        self.assertIn("UNAVAILABLE", window.presence_label.text())

        relay = BehaviourUpdateRelay()
        relay.updated.connect(
            window.set_behaviour_state,
            Qt.ConnectionType.QueuedConnection,
        )
        worker = threading.Thread(
            target=relay.updated.emit,
            args=(
                {
                    "overall_behaviour": "happy",
                    "social_response": "idle",
                    "movement_response": "dancing",
                },
            ),
        )
        worker.start()
        worker.join()
        self.app.processEvents()

        self.assertEqual(window.behaviour_label.text(), "happy")
        self.assertEqual(window.expression_label.text(), "Expression  HAPPY")
        self.assertEqual(window.movement_label.text(), "Movement  DANCE")
        window.close()

    def test_low_confidence_and_missing_estimates_are_labelled(self):
        manager = SensorManager()
        stop_event = threading.Event()
        manager.update_audio(
            rms=0.02,
            active=True,
            bpm=96.0,
            bpm_confidence=0.69,
        )
        window = LiveMonitorWindow(manager, stop_event)

        self.assertEqual(window.bpm_value.text(), "96")
        self.assertIn("LOW CONFIDENCE", window.bpm_note.text())
        self.assertEqual(window.bpm_chart.samples[-1][1], None)

        manager.update_audio(bpm=None, bpm_confidence=None)
        window.refresh()
        self.assertEqual(window.bpm_value.text(), "--")
        self.assertEqual(window.confidence_label.text(), "Confidence  --")

        window.close()

    def test_main_dashboard_close_stops_pipeline_threads(self):
        finished = []
        stop_events = []
        dashboard_windows = []
        logger_callback_done = threading.Event()

        def wait_for_stop(sensor_manager, stop_event):
            self.assertIsInstance(sensor_manager, SensorManager)
            stop_event.wait(2)
            finished.append(threading.current_thread().name)

        def wait_for_logger(
            sensor_manager,
            stop_event,
            on_behaviour_update,
        ):
            on_behaviour_update(
                {
                    "overall_behaviour": "listening",
                    "social_response": "idle",
                    "movement_response": "idle",
                }
            )
            logger_callback_done.set()
            wait_for_stop(sensor_manager, stop_event)

        def close_dashboard(
            sensor_manager,
            stop_event,
            event_pump,
            on_preview_frame,
        ):
            self.assertIsInstance(sensor_manager, SensorManager)
            self.assertTrue(callable(on_preview_frame))
            stop_events.append(stop_event)
            self.assertTrue(logger_callback_done.wait(1))
            event_pump()
            for widget in QApplication.topLevelWidgets():
                if isinstance(widget, LiveMonitorWindow):
                    dashboard_windows.append(widget)
                    widget.close()
                    break

        fake_audio = types.ModuleType("src.audio.feature_logger")
        fake_audio.main = wait_for_stop
        fake_camera = types.ModuleType("src.camera.camera")
        fake_camera.main = close_dashboard
        prior_main = sys.modules.get("src.main")
        try:
            with mock.patch.dict(
                sys.modules,
                {
                    "src.audio.feature_logger": fake_audio,
                    "src.camera.camera": fake_camera,
                },
            ):
                main_module = importlib.import_module("src.main")
                with (
                    mock.patch.dict(
                        os.environ,
                        {"LAROBOT_OLED_HOST": ""},
                    ),
                    mock.patch.object(
                        main_module,
                        "run_audio",
                        wait_for_stop,
                    ),
                    mock.patch.object(
                        main_module,
                        "run_sensor_logger",
                        wait_for_logger,
                    ),
                    mock.patch.object(
                        main_module,
                        "run_camera",
                        close_dashboard,
                    ),
                ):
                    main_module.main(dashboard=True)
        finally:
            if prior_main is None:
                sys.modules.pop("src.main", None)
            else:
                sys.modules["src.main"] = prior_main

        self.assertTrue(stop_events[0].is_set())
        self.assertCountEqual(
            finished,
            ["AudioPipeline", "SensorLogger"],
        )
        self.assertEqual(
            dashboard_windows[0].behaviour_label.text(),
            "listening",
        )


if __name__ == "__main__":
    unittest.main()
