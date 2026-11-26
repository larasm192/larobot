
"""Estimate gaze direction using MediaPipe Face Landmarker."""

from pathlib import Path
from collections import deque
import time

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
    MAX_EYE_DEVIATION = 0.20

    # Temporal smoothing
    GAZE_WINDOW_SECONDS = 0.5
    GAZE_CONFIDENCE_THRESHOLD = 0.6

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

    @staticmethod
    def _normalise_iris_position(
        landmarks, iris_index, eye_corners, eye_lids
    ):
        """Calculate iris position relative to eye boundaries."""

        iris = landmarks[iris_index]
        corner_a = landmarks[eye_corners[0]]
        corner_b = landmarks[eye_corners[1]]

        upper_lid = landmarks[eye_lids[0]]
        lower_lid = landmarks[eye_lids[1]]

        eye_left = min(corner_a.x, corner_b.x)
        eye_right = max(corner_a.x, corner_b.x)

        eye_top = min(upper_lid.y, lower_lid.y)
        eye_bottom = max(upper_lid.y, lower_lid.y)

        eye_width = eye_right - eye_left
        eye_height = eye_bottom - eye_top

        if eye_width <= 0 or eye_height <= 0:
            return None

        iris_x = (iris.x - eye_left) / eye_width
        iris_y = (iris.y - eye_top) / eye_height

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

        image_points = np.array([
            (
                landmarks[index].x * width,
                landmarks[index].y * height
            )
            for index in landmark_indices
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

    def _classify_gaze(
    self, blendshape_scores, smoothed_yaw, timestamp
    ):
        """Classify whether the performer is looking towards the robot."""

        if smoothed_yaw is None:
            self.gaze_history.clear()
            return "uncertain"

        # Horizontal eye-gaze channels
        left_in = blendshape_scores.get("eyeLookInLeft", 0.0)
        left_out = blendshape_scores.get("eyeLookOutLeft", 0.0)

        right_in = blendshape_scores.get("eyeLookInRight", 0.0)
        right_out = blendshape_scores.get("eyeLookOutRight", 0.0)

        # Vertical eye-gaze channels
        left_up = blendshape_scores.get("eyeLookUpLeft", 0.0)
        left_down = blendshape_scores.get("eyeLookDownLeft", 0.0)

        right_up = blendshape_scores.get("eyeLookUpRight", 0.0)
        right_down = blendshape_scores.get("eyeLookDownRight", 0.0)

        # Calculate horizontal and vertical deviation
        horizontal_deviation = (
            abs(left_in - left_out)
            + abs(right_in - right_out)
        ) / 2

        vertical_deviation = (
            abs(left_up - left_down)
            + abs(right_up - right_down)
        ) / 2

        looking_at_robot = (
            horizontal_deviation < self.MAX_EYE_DEVIATION
            and vertical_deviation < self.MAX_EYE_DEVIATION
        )

        self.gaze_history.append((timestamp, looking_at_robot))

        while (
            self.gaze_history
            and timestamp - self.gaze_history[0][0]
            > self.GAZE_WINDOW_SECONDS
        ):
            self.gaze_history.popleft()

        if not self.gaze_history:
            return "uncertain"

        confidence = sum(
            value for _, value in self.gaze_history
        ) / len(self.gaze_history)

        if confidence >= self.GAZE_CONFIDENCE_THRESHOLD:
            return "looking_at_robot"

        return "looking_away"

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
            self.gaze_history.clear()

            return {
                "face_detected": False,
                "gaze_x": None,
                "gaze_y": None,
                "head_yaw": None,
                "smoothed_yaw": None,
                "gaze_state": "uncertain",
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

        # Classify gaze direction
        gaze_state = self._classify_gaze(
            blendshape_scores,
            smoothed_yaw,
            timestamp,
        )

        # Invalid eye geometry
        if left_eye is None or right_eye is None:
            return {
                "face_detected": True,
                "gaze_x": None,
                "gaze_y": None,
                "head_yaw": head_yaw,
                "smoothed_yaw": smoothed_yaw,
                "gaze_state": gaze_state,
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
            "blendshape_scores": blendshape_scores,
            "face_transform": face_transform,
            "landmarks": landmarks,
        }

    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
