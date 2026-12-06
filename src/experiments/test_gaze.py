
"""Test gaze tracking, eye-gaze blendshapes and head-pose estimation."""

import cv2

from ..camera.gaze_tracker import GazeTracker


def main():
    camera = cv2.VideoCapture(0)
    tracker = GazeTracker()

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("Gaze tracking started. Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                continue

            frame = cv2.flip(frame, 1)
            result = tracker.detect(frame)

            gaze_state = result.get("gaze_state", "unknown")
            gaze_color = {
                "looking_at_robot": (0, 255, 0),
                "looking_away": (0, 165, 255),
            }.get(gaze_state, (0, 255, 255))
            cv2.putText(
                frame,
                f"Gaze: {gaze_state}",
                (max(10, frame.shape[1] - 300), 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                gaze_color,
                2,
            )

            if result["face_detected"]:
                landmarks = result["landmarks"]
                height, width, _ = frame.shape

                # Draw iris centres
                for index in (468, 473):
                    point = landmarks[index]
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                gaze_x = result["gaze_x"]
                gaze_y = result["gaze_y"]

                if gaze_x is not None:
                    cv2.putText(
                        frame,
                        f"Iris X: {gaze_x:.3f}",
                        (30, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Iris Y: {gaze_y:.3f}",
                        (30, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                # Display head pose
                head_yaw = result["head_yaw"]

                if head_yaw is not None:
                    cv2.putText(
                        frame,
                        f"Yaw: {head_yaw:.1f} deg",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Smoothed yaw: {result['smoothed_yaw']:.1f}",
                        (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                cv2.putText(
                    frame,
                    f"Head: {result['head_orientation']}",
                    (30, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                # Display eye-gaze blendshape scores
                scores = result["blendshape_scores"]

                eye_channels = [
                    "eyeLookInLeft",
                    "eyeLookOutLeft",
                    "eyeLookUpLeft",
                    "eyeLookDownLeft",
                    "eyeLookInRight",
                    "eyeLookOutRight",
                    "eyeLookUpRight",
                    "eyeLookDownRight",
                ]

                y_position = 175

                for channel in eye_channels:
                    score = scores.get(channel, 0.0)

                    cv2.putText(
                        frame,
                        f"{channel}: {score:.3f}",
                        (30, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1,
                    )

                    y_position += 23

                # Display transformation matrix availability
                transform = result["face_transform"]

                matrix_status = (
                    "Face transform: available"
                    if transform is not None
                    else "Face transform: unavailable"
                )

                cv2.putText(
                    frame,
                    matrix_status,
                    (30, y_position + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

            else:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Larobot Gaze Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
