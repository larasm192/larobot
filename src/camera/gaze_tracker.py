
"""Estimate gaze direction using MediaPipe Face Landmarker."""

import math
from collections import deque
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class GazeTracker:
    """Estimate iris position, eye gaze blendshapes and head orientation."""

    # Iris centre landmarks
    LEFT_IRIS = 468
    RIGHT_IRIS = 473

    # Eye corners
    LEFT_EYE_CORNERS = (33, 133)
    RIGHT_EYE_CORNERS = (362, 263)

    # Upper and lower eyelid landmarks
    LEFT_EYE_LIDS = (159, 145)
    RIGHT_EYE_LIDS = (386, 374)

    # MediaPipe eye-gaze blendshape channels
    EYE_CHANNELS = [
        "eyeLookInLeft",
        "eyeLookOutLeft",
        "eyeLookUpLeft",
        "eyeLookDownLeft",
        "eyeLookInRight",
        "eyeLookOutRight",
        "eyeLookUpRight",
        "eyeLookDownRight",
    ]

    # Gaze classification thresholds
    MAX_HEAD_YAW = 15.0
    HEAD_YAW_RETURN_THRESHOLD = 12.0
    MAX_EYE_DEVIATION = 0.20
    EYE_DEVIATION_EXIT_THRESHOLD = 0.25

    # Temporal filtering
    GAZE_WINDOW_SECONDS = 0.5
    GAZE_DWELL_SECONDS = 0.15
    GAZE_MAX_SAMPLE_GAP_SECONDS = 0.25

    def __init__(self):
        model_path = (
            Path(__file__).parent.parent.parent
            / "models"
            / "face_landmarker.task"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {model_path}"
            )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )

        # Yaw smoothing
        self.yaw_history = deque()
        self.yaw_window_seconds = 0.5

        # Gaze classification history
        self.gaze_history = deque()
        self._stable_gaze_state = "unknown"
        self._head_orientation = "unknown"

    @staticmethod
    def _is_finite_number(value):
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating))
            and math.isfinite(value)
        )

    @staticmethod
    def _normalise_iris_position(
        landmarks, iris_index, eye_corners, eye_lids
    ):
        """Calculate iris position relative to eye boundaries."""

        indices = (
            iris_index,
            *eye_corners,
            *eye_lids,
        )
        if len(landmarks) <= max(indices):
            return None

        points = [landmarks[index] for index in indices]
        coordinates = [
            (getattr(point, "x", None), getattr(point, "y", None))
            for point in points
        ]
        if any(
            not GazeTracker._is_finite_number(value)
            for coordinate in coordinates
            for value in coordinate
        ):
            return None

        if any(
            not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0
            for x, y in coordinates
        ):
            return None

        (iris_x, iris_y), (corner_a_x, _), (corner_b_x, _), (
            _,
            upper_lid_y,
        ), (_, lower_lid_y) = coordinates

        eye_left = min(corner_a_x, corner_b_x)
        eye_right = max(corner_a_x, corner_b_x)

        eye_top = min(upper_lid_y, lower_lid_y)
        eye_bottom = max(upper_lid_y, lower_lid_y)

        eye_width = eye_right - eye_left
        eye_height = eye_bottom - eye_top

        if eye_width < 1e-4 or eye_height < 1e-4:
            return None

        iris_x = (iris_x - eye_left) / eye_width
        iris_y = (iris_y - eye_top) / eye_height

        if not (
            -0.25 <= iris_x <= 1.25
            and -0.25 <= iris_y <= 1.25
        ):
            return None

        return iris_x, iris_y

    def _estimate_head_pose(self, landmarks, width, height):
        """Estimate head yaw in degrees."""

        # 3D reference points for a generic face model
        model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye outer corner
            (225.0, 170.0, -135.0),   # Right eye outer corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0),  # Right mouth corner
        ], dtype=np.float64)

        # Corresponding MediaPipe facial landmarks
        landmark_indices = [1, 152, 33, 263, 61, 291]
        if len(landmarks) <= max(landmark_indices):
            return None

        pose_landmarks = [landmarks[index] for index in landmark_indices]
        pose_coordinates = [
            (getattr(point, "x", None), getattr(point, "y", None))
            for point in pose_landmarks
        ]
        if any(
            not self._is_finite_number(value)
            for coordinate in pose_coordinates
            for value in coordinate
        ):
            return None

        image_points = np.array([
            (
                x * width,
                y * height,
            )
            for x, y in pose_coordinates
        ], dtype=np.float64)

        # Approximate camera intrinsic parameters
        focal_length = width

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion_coefficients = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or rotation_vector is None:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        if not np.isfinite(rotation_matrix).all():
            return None

        # Correct the 180-degree X-axis coordinate offset
        coordinate_correction = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ], dtype=np.float64)

        rotation_matrix = rotation_matrix @ coordinate_correction

        # Extract yaw independently
        head_yaw = np.degrees(
            np.arctan2(
                -rotation_matrix[2, 0],
                np.sqrt(
                    rotation_matrix[0, 0] ** 2
                    + rotation_matrix[1, 0] ** 2
                )
            )
        )

        if not math.isfinite(head_yaw):
            return None

        return float(head_yaw)

    def _smooth_yaw(self, yaw, timestamp):
        """Smooth yaw using a rolling median."""

        self.yaw_history.append((timestamp, yaw))

        # Remove measurements older than the rolling window
        while (
            self.yaw_history
            and timestamp - self.yaw_history[0][0]
            > self.yaw_window_seconds
        ):
            self.yaw_history.popleft()

        values = [value for _, value in self.yaw_history]

        return float(np.median(values))

    def _classify_head_orientation(self, yaw):
        """Classify head orientation with a small return hysteresis."""

        if yaw is None or not math.isfinite(yaw):
            self._head_orientation = "unknown"
        elif self._head_orientation == "left":
            if yaw >= self.MAX_HEAD_YAW:
                self._head_orientation = "right"
            elif yaw > -self.HEAD_YAW_RETURN_THRESHOLD:
                self._head_orientation = "center"
        elif self._head_orientation == "right":
            if yaw <= -self.MAX_HEAD_YAW:
                self._head_orientation = "left"
            elif yaw < self.HEAD_YAW_RETURN_THRESHOLD:
                self._head_orientation = "center"
        elif yaw < -self.MAX_HEAD_YAW:
            self._head_orientation = "left"
        elif yaw > self.MAX_HEAD_YAW:
            self._head_orientation = "right"
        else:
            self._head_orientation = "center"

        return self._head_orientation

    def _reset_gaze_classification(self):
        self.gaze_history.clear()
        self._stable_gaze_state = "unknown"

    @staticmethod
    def _valid_blendshape_scores(blendshape_scores):
        """Require finite, normalized scores for every eye-gaze channel."""

        for channel in GazeTracker.EYE_CHANNELS:
            score = blendshape_scores.get(channel)
            if (
                not GazeTracker._is_finite_number(score)
                or not 0.0 <= score <= 1.0
            ):
                return False

        return True

    def _classify_gaze(
        self, blendshape_scores, smoothed_yaw, timestamp, eyes_valid
    ):
        """Classify eye gaze only when face and head measurements are usable."""

        head_orientation = self._classify_head_orientation(smoothed_yaw)
        if (
            not eyes_valid
            or not self._valid_blendshape_scores(blendshape_scores)
            or head_orientation != "center"
        ):
            self._reset_gaze_classification()
            return "unknown"

        left_in = blendshape_scores["eyeLookInLeft"]
        left_out = blendshape_scores["eyeLookOutLeft"]
        right_in = blendshape_scores["eyeLookInRight"]
        right_out = blendshape_scores["eyeLookOutRight"]
        left_up = blendshape_scores["eyeLookUpLeft"]
        left_down = blendshape_scores["eyeLookDownLeft"]
        right_up = blendshape_scores["eyeLookUpRight"]
        right_down = blendshape_scores["eyeLookDownRight"]

        horizontal_deviation = (
            abs(left_in - left_out)
            + abs(right_in - right_out)
        ) / 2
        vertical_deviation = (
            abs(left_up - left_down)
            + abs(right_up - right_down)
        ) / 2
        deviation = max(horizontal_deviation, vertical_deviation)

        if self._stable_gaze_state == "looking_at_robot":
            candidate = (
                "looking_at_robot"
                if deviation <= self.EYE_DEVIATION_EXIT_THRESHOLD
                else "looking_away"
            )
        elif self._stable_gaze_state == "looking_away":
            candidate = (
                "looking_at_robot"
                if deviation < self.MAX_EYE_DEVIATION
                else "looking_away"
            )
        elif deviation < self.MAX_EYE_DEVIATION:
            candidate = "looking_at_robot"
        elif deviation > self.EYE_DEVIATION_EXIT_THRESHOLD:
            candidate = "looking_away"
        else:
            candidate = None

        if candidate is None:
            self.gaze_history.clear()
            return self._stable_gaze_state

        if candidate == self._stable_gaze_state:
            self.gaze_history.clear()
            return self._stable_gaze_state

        if (
            self.gaze_history
            and self.gaze_history[-1][1] != candidate
        ):
            self.gaze_history.clear()
        if (
            self.gaze_history
            and timestamp - self.gaze_history[-1][0]
            > self.GAZE_MAX_SAMPLE_GAP_SECONDS
        ):
            self.gaze_history.clear()

        while (
            self.gaze_history
            and timestamp - self.gaze_history[0][0]
            > self.GAZE_WINDOW_SECONDS
        ):
            self.gaze_history.popleft()

        self.gaze_history.append((timestamp, candidate))
        if (
            timestamp - self.gaze_history[0][0] + 1e-9
            >= self.GAZE_DWELL_SECONDS
        ):
            self._stable_gaze_state = candidate
            self.gaze_history.clear()

        return self._stable_gaze_state

    def detect(self, frame):
        """Detect facial landmarks and estimate gaze and head orientation."""

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = self.landmarker.detect(mp_image)

        # Extract eye-gaze blendshape scores
        blendshape_scores = {}

        if result.face_blendshapes:
            blendshape_scores = {
                category.category_name: category.score
                for category in result.face_blendshapes[0]
            }

        # Extract facial transformation matrix
        face_transform = None

        if result.facial_transformation_matrixes:
            face_transform = result.facial_transformation_matrixes[0]

        # No face detected
        if not result.face_landmarks:
            self.yaw_history.clear()
            self._head_orientation = "unknown"
            self._reset_gaze_classification()

            return {
                "face_detected": False,
                "gaze_x": None,
                "gaze_y": None,
                "head_yaw": None,
                "smoothed_yaw": None,
                "gaze_state": "unknown",
                "head_orientation": "unknown",
                "blendshape_scores": blendshape_scores,
                "face_transform": face_transform,
                "landmarks": None,
            }

        landmarks = result.face_landmarks[0]

        left_eye = self._normalise_iris_position(
            landmarks,
            self.LEFT_IRIS,
            self.LEFT_EYE_CORNERS,
            self.LEFT_EYE_LIDS,
        )

        right_eye = self._normalise_iris_position(
            landmarks,
            self.RIGHT_IRIS,
            self.RIGHT_EYE_CORNERS,
            self.RIGHT_EYE_LIDS,
        )

        # Estimate head yaw
        head_yaw = self._estimate_head_pose(
            landmarks,
            frame.shape[1],
            frame.shape[0]
        )

        timestamp = time.monotonic()
        smoothed_yaw = None

        if head_yaw is not None:
            smoothed_yaw = self._smooth_yaw(
                head_yaw,
                timestamp
            )
        else:
            self.yaw_history.clear()

        eyes_valid = left_eye is not None and right_eye is not None
        gaze_state = self._classify_gaze(
            blendshape_scores,
            smoothed_yaw,
            timestamp,
            eyes_valid,
        )
        head_orientation = self._head_orientation

        if not eyes_valid:
            return {
                "face_detected": True,
                "gaze_x": None,
                "gaze_y": None,
                "head_yaw": head_yaw,
                "smoothed_yaw": smoothed_yaw,
                "gaze_state": gaze_state,
                "head_orientation": head_orientation,
                "blendshape_scores": blendshape_scores,
                "face_transform": face_transform,
                "landmarks": landmarks,
            }

        gaze_x = (left_eye[0] + right_eye[0]) / 2
        gaze_y = (left_eye[1] + right_eye[1]) / 2

        return {
            "face_detected": True,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "head_yaw": head_yaw,
            "smoothed_yaw": smoothed_yaw,
            "gaze_state": gaze_state,
            "head_orientation": head_orientation,
            "blendshape_scores": blendshape_scores,
            "face_transform": face_transform,
            "landmarks": landmarks,
        }

    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
