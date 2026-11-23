
"""Detect faces and estimate performer presence using MediaPipe."""

import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path


class FaceDetector:
    """Detect faces in video frames using MediaPipe."""

    def __init__(self):
        model_path = (
            Path(__file__).parent.parent.parent
            / "models"
            / "blaze_face_short_range.tflite"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face detection model not found: {model_path}"
            )

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=0.5,
        )

        self.detector = mp.tasks.vision.FaceDetector.create_from_options(
            options
        )

    def detect(self, frame):
        """
        Detect faces in a video frame.

        Returns:
            Dictionary containing face detection and position information.
        """

        height, width, _ = frame.shape

        # Convert BGR frame to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = self.detector.detect(mp_image)

        if not result.detections:
            return {
                "person_present": False,
                "face_x": None,
                "face_y": None,
                "face_width": None,
                "face_height": None,
                "bounding_box": None,
            }

        # Select the face with the highest detection confidence
        detection = max(
            result.detections,
            key=lambda d: d.categories[0].score
        )

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        # Normalise coordinates between 0 and 1
        face_x = (x + w / 2) / width
        face_y = (y + h / 2) / height

        return {
            "person_present": True,
            "face_x": face_x,
            "face_y": face_y,
            "face_width": w / width,
            "face_height": h / height,
            "bounding_box": (x, y, w, h),
        }

    def close(self):
        self.detector.close()
