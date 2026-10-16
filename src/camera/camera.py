'''Camera module for hand tracking and gesture recognition.'''

import time
import cv2
from .wave_detector import WaveDetector
from .gestures import is_palm_open
from .detection import HandDetector

def main():
    '''Main function to run the hand tracking and gesture recognition.'''
    camera = cv2.VideoCapture(0)
    detector = HandDetector()
    wave_detector = WaveDetector()
    start_time = time.monotonic()

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("Larobot hand tracking started! Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame")
                break

            # Mirror the webcam image
            frame = cv2.flip(frame, 1)

            # MediaPipe VIDEO mode needs a timestamp in milliseconds
            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            # Detect hands
            results = detector.detect(frame, timestamp_ms)
            print("Hands detected:", len(results.hand_landmarks))

            # Draw a green dot at each detected landmark
            height, width, _ = frame.shape

            for hand_landmarks in results.hand_landmarks:

                if is_palm_open(hand_landmarks):
                    cv2.putText(
                        frame,
                        "PALM OPEN",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                    middle_finger = hand_landmarks[12]
                    wave_detected = wave_detector.update(
                        middle_finger.x, middle_finger.y, timestamp_ms / 1000.0
                    )
                    
                    if wave_detected:
                        print("Wave detected!")
                        cv2.putText(
                            frame,
                            "WAVE DETECTED!",
                            (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2,
                        )

                else:
            # Don't combine old movement with a later open-palm gesture.
                    wave_detector.positions.clear()

                
                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1,
                    )

            cv2.imshow("Larobot Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
