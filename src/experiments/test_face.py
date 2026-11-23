
import cv2

from ..camera.face_detection import FaceDetector


def main():
    camera = cv2.VideoCapture(0)
    detector = FaceDetector()

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("Face detection started. Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                continue

            frame = cv2.flip(frame, 1)

            result = detector.detect(frame)

            if result["person_present"]:
                x, y, w, h = result["bounding_box"]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "PERFORMER DETECTED",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                print(
                    f"Face position: "
                    f"({result['face_x']:.2f}, "
                    f"{result['face_y']:.2f}) | "
                    f"Width: {result['face_width']:.3f}"
                )

            else:
                cv2.putText(
                    frame,
                    "NO PERFORMER DETECTED",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Larobot Face Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
