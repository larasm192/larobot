import time
import cv2
from detection import HandDetector


def main():
    camera = cv2.VideoCapture(0)
    detector = HandDetector()
    start_time = time.monotonic()

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("GROOVE hand tracking started! Press Q to quit.")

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

            cv2.imshow("GROOVE Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()