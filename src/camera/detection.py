import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class HandDetector:
    def __init__(self):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="models/hand_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
        )

        self.landmarker = HandLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms):
        # 1. Convert OpenCV's BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. Wrap the NumPy array in a MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        # 3. Run hand detection on this frame
        results = self.landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        return results

    def close(self):
        self.landmarker.close()