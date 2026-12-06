import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.camera.gaze_tracker import GazeTracker


def make_tracker():
    tracker = GazeTracker.__new__(GazeTracker)
    tracker.yaw_history = deque()
    tracker.yaw_window_seconds = 0.5
    tracker.gaze_history = deque()
    tracker._stable_gaze_state = "unknown"
    tracker._head_orientation = "unknown"
    return tracker


def make_scores(deviation=0.0):
    scores = {channel: 0.0 for channel in GazeTracker.EYE_CHANNELS}
    scores["eyeLookOutLeft"] = deviation
    scores["eyeLookOutRight"] = deviation
    return scores


def make_landmarks():
    landmarks = [
        SimpleNamespace(x=0.5, y=0.5)
        for _ in range(478)
    ]
    landmarks[33] = SimpleNamespace(x=0.30, y=0.41)
    landmarks[133] = SimpleNamespace(x=0.40, y=0.41)
    landmarks[159] = SimpleNamespace(x=0.35, y=0.40)
    landmarks[145] = SimpleNamespace(x=0.35, y=0.42)
    landmarks[468] = SimpleNamespace(x=0.35, y=0.41)
    landmarks[362] = SimpleNamespace(x=0.60, y=0.41)
    landmarks[263] = SimpleNamespace(x=0.70, y=0.41)
    landmarks[386] = SimpleNamespace(x=0.65, y=0.40)
    landmarks[374] = SimpleNamespace(x=0.65, y=0.42)
    landmarks[473] = SimpleNamespace(x=0.65, y=0.41)
    return landmarks


def make_blendshapes(scores):
    return [
        SimpleNamespace(category_name=name, score=score)
        for name, score in scores.items()
    ]


class GazeTrackerTests(unittest.TestCase):
    def test_missing_or_invalid_blendshapes_return_unknown(self):
        tracker = make_tracker()

        self.assertEqual(
            tracker._classify_gaze({}, 0.0, 0.0, eyes_valid=True),
            "unknown",
        )

        invalid_scores = make_scores()
        invalid_scores["eyeLookUpLeft"] = float("nan")
        self.assertEqual(
            tracker._classify_gaze(
                invalid_scores,
                0.0,
                0.1,
                eyes_valid=True,
            ),
            "unknown",
        )
        self.assertEqual(tracker._stable_gaze_state, "unknown")

    def test_invalid_eye_geometry_returns_unknown(self):
        landmarks = make_landmarks()
        landmarks[133] = SimpleNamespace(x=landmarks[33].x, y=0.41)

        self.assertIsNone(
            GazeTracker._normalise_iris_position(
                landmarks,
                GazeTracker.LEFT_IRIS,
                GazeTracker.LEFT_EYE_CORNERS,
                GazeTracker.LEFT_EYE_LIDS,
            )
        )

        tracker = make_tracker()
        tracker.landmarker = Mock()
        tracker.landmarker.detect.return_value = SimpleNamespace(
            face_landmarks=[landmarks],
            face_blendshapes=[make_blendshapes(make_scores())],
            facial_transformation_matrixes=[],
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with (
            patch("src.camera.gaze_tracker.cv2.cvtColor", return_value=frame),
            patch("src.camera.gaze_tracker.mp.Image", return_value=object()),
            patch.object(tracker, "_estimate_head_pose", return_value=0.0),
        ):
            result = tracker.detect(frame)

        self.assertEqual(result["gaze_state"], "unknown")
        self.assertEqual(result["head_orientation"], "center")
        self.assertIsNone(result["gaze_x"])
        self.assertIsNone(result["gaze_y"])

    def test_no_face_returns_unknown_and_clears_temporal_state(self):
        tracker = make_tracker()
        tracker.yaw_history.append((0.0, 0.0))
        tracker._stable_gaze_state = "looking_at_robot"
        tracker.landmarker = Mock()
        tracker.landmarker.detect.return_value = SimpleNamespace(
            face_landmarks=[],
            face_blendshapes=[],
            facial_transformation_matrixes=[],
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with (
            patch("src.camera.gaze_tracker.cv2.cvtColor", return_value=frame),
            patch("src.camera.gaze_tracker.mp.Image", return_value=object()),
        ):
            result = tracker.detect(frame)

        self.assertFalse(result["face_detected"])
        self.assertEqual(result["gaze_state"], "unknown")
        self.assertEqual(result["head_orientation"], "unknown")
        self.assertFalse(tracker.yaw_history)
        self.assertEqual(tracker._stable_gaze_state, "unknown")

    def test_forward_head_and_central_gaze_require_dwell(self):
        tracker = make_tracker()

        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.0, True),
            "unknown",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.15, True),
            "looking_at_robot",
        )
        self.assertEqual(tracker._head_orientation, "center")

    def test_sideways_eye_gaze_with_forward_head_is_looking_away(self):
        tracker = make_tracker()
        tracker._classify_gaze(make_scores(), 0.0, 1.0, True)
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.15, True),
            "looking_at_robot",
        )

        self.assertEqual(
            tracker._classify_gaze(make_scores(0.8), 0.0, 1.16, True),
            "looking_at_robot",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(0.8), 0.0, 1.32, True),
            "looking_away",
        )
        self.assertEqual(
            tracker._classify_gaze({}, 0.0, 1.33, True),
            "unknown",
        )

    def test_head_yaw_gate_returns_unknown_without_claiming_eye_direction(self):
        tracker = make_tracker()

        self.assertEqual(
            tracker._classify_gaze(make_scores(), 16.0, 1.0, True),
            "unknown",
        )
        self.assertEqual(tracker._head_orientation, "right")

    def test_left_and_right_head_turn_states_have_return_hysteresis(self):
        tracker = make_tracker()

        self.assertEqual(tracker._classify_head_orientation(-20.0), "left")
        self.assertEqual(tracker._classify_head_orientation(-14.0), "left")
        self.assertEqual(tracker._classify_head_orientation(-11.0), "center")
        self.assertEqual(tracker._classify_head_orientation(20.0), "right")
        self.assertEqual(tracker._classify_head_orientation(14.0), "right")
        self.assertEqual(tracker._classify_head_orientation(11.0), "center")

    def test_threshold_noise_does_not_switch_gaze_rapidly(self):
        tracker = make_tracker()
        tracker._classify_gaze(make_scores(), 0.0, 1.0, True)
        tracker._classify_gaze(make_scores(), 0.0, 1.15, True)

        for timestamp, deviation in (
            (1.16, 0.21),
            (1.20, 0.24),
            (1.24, 0.19),
            (1.28, 0.26),
            (1.40, 0.21),
        ):
            state = tracker._classify_gaze(
                make_scores(deviation),
                0.0,
                timestamp,
                True,
            )
            self.assertEqual(state, "looking_at_robot")

        tracker._classify_gaze(make_scores(0.27), 0.0, 1.42, True)
        self.assertEqual(
            tracker._classify_gaze(make_scores(0.27), 0.0, 1.58, True),
            "looking_away",
        )

    def test_dwell_restarts_after_a_long_sampling_gap(self):
        tracker = make_tracker()
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.0, True),
            "unknown",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.4, True),
            "unknown",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.56, True),
            "looking_at_robot",
        )

    def test_invalid_sample_transitions_to_unknown_and_recovery_needs_dwell(self):
        tracker = make_tracker()
        tracker._classify_gaze(make_scores(), 0.0, 1.0, True)
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.15, True),
            "looking_at_robot",
        )

        self.assertEqual(
            tracker._classify_gaze({}, 0.0, 1.16, True),
            "unknown",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.20, True),
            "unknown",
        )
        self.assertEqual(
            tracker._classify_gaze(make_scores(), 0.0, 1.36, True),
            "looking_at_robot",
        )


if __name__ == "__main__":
    unittest.main()
