"""Camera module for hand tracking and gesture recognition."""

import time
import cv2
from .wave_detector import WaveDetector
from .gestures import is_palm_open
from .detection import HandDetector
import requests
import numpy as np
import threading

class ESP32Stream:
    def __init__(self, url="http://192.168.0.62/stream"):
        self.url = url
        self.frame = None
        self.frame_id = 0  # increments every time a NEW frame is decoded
        self.lock = threading.Lock()
        self.running = True
        self._opened = False
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            try:
                print(f"Connecting to {self.url}...")
                stream = requests.get(self.url, stream=True, timeout=(5, 25))
                print(f"Connected, status: {stream.status_code}")
                self._opened = True
                frame_count = 0
                raw = stream.raw
                buf = b""

                while self.running:
                    # Read until we have a full header block (ends in \r\n\r\n)
                    while b"\r\n\r\n" not in buf:
                        chunk = raw.read(1024)
                        if not chunk:
                            raise ConnectionError("Stream ended")
                        buf += chunk

                    header_end = buf.find(b"\r\n\r\n")
                    header_text = buf[:header_end].decode(errors="ignore")
                    buf = buf[header_end + 4:]

                    # Extract Content-Length from header
                    content_length = None
                    for line in header_text.split("\r\n"):
                        if line.lower().startswith("content-length:"):
                            content_length = int(line.split(":")[1].strip())

                    if content_length is None:
                        continue  # malformed part, skip and resync

                    # Read exactly content_length bytes for the JPEG
                    while len(buf) < content_length:
                        chunk = raw.read(1024)
                        if not chunk:
                            raise ConnectionError("Stream ended")
                        buf += chunk

                    jpg = buf[:content_length]
                    buf = buf[content_length:]

                    img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        with self.lock:
                            self.frame = img
                            self.frame_id += 1
                        frame_count += 1
                        if frame_count % 30 == 0 or frame_count == 1:
                            print(f"Decoded frame #{frame_count}")

            except Exception as e:
                print(f"Stream error: {e} -- reconnecting in 1s")
                time.sleep(1)

    def read(self):
        """Returns the latest frame, same frame_id as last time if nothing new."""
        with self.lock:
            if self.frame is None:
                return False, None, self.frame_id
            return True, self.frame.copy(), self.frame_id

    def isOpened(self):
        return True

    def release(self):
        self.running = False


def main():
    """Main function to run the hand tracking and gesture recognition."""
    camera = ESP32Stream("http://192.168.0.62/stream")
    print("Waiting for stream to connect...")
    for _ in range(30):  # up to ~15 seconds
        if camera.frame is not None:
            break
        time.sleep(0.5)
    print("isOpened:", camera.isOpened())
    detector = HandDetector()
    wave_detector = WaveDetector()
    start_time = time.monotonic()
    last_frame_id = -1

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("Larobot hand tracking started! Press Q to quit.")

        while True:
            success, frame, frame_id = camera.read()

            if not success:
                print("Waiting for camera frame...")
                time.sleep(0.5)
                continue  # retry instead of break

            if frame_id == last_frame_id:
                # No new frame yet -- skip reprocessing the same image.
                # Still service the window/keyboard so the UI stays responsive.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                time.sleep(0.005)
                continue
            last_frame_id = frame_id

            # Mirror the webcam image
            frame = cv2.flip(frame, 1)

            # MediaPipe VIDEO mode needs a timestamp in milliseconds
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            # Detect hands
            results = detector.detect(frame, timestamp_ms)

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
