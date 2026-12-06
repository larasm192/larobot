
"""Camera module for hand tracking and gesture recognition."""

import socket
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np

from .wave_detector import WaveDetector
from .gestures import is_palm_open
from .detection import HandDetector
from .movement_tracker import MovementTracker
from .face_detection import FaceDetector
from .gaze_tracker import GazeTracker

from ..integration.sensor_manager import SensorManager

PROCESS_EVERY_N = 2

class ESP32Stream:
    """Reads MJPEG frames from the ESP32 /stream endpoint on a background
    thread, always keeping only the newest frame available via read()."""

    def __init__(self, url="http://192.168.1.62/stream"):
        self.url = url

        self.frame = None
        self.frame_id = 0
        self._jpg = None
        self._decoded_id = -1

        self.lock = threading.Lock()
        self._conn_lock = threading.Lock()

        self.running = True
        self._stop_event = threading.Event()
        self._conn = None

        self._thread = threading.Thread(
            target=self._reader,
            name="ESP32CameraReader",
            daemon=True,
        )
        self._thread.start()

    def _reader(self):
        import http.client

        parsed = urlparse(self.url)
        host = parsed.hostname
        port = parsed.port or 80
        path = parsed.path or "/"

        if parsed.query:
            path += f"?{parsed.query}"

        while not self._stop_event.is_set():
            conn = None

            try:
                print(f"Connecting to {self.url}...")

                conn = http.client.HTTPConnection(
                    host,
                    port,
                    timeout=10,
                )

                with self._conn_lock:
                    self._conn = conn

                conn.connect()
                conn.sock.setsockopt(
                    socket.IPPROTO_TCP,
                    socket.TCP_NODELAY,
                    1,
                )

                conn.request(
                    "GET",
                    path,
                    headers={"Connection": "keep-alive"},
                )

                resp = conn.getresponse()
                print(f"Connected, status: {resp.status}")

                if resp.status != 200:
                    raise ConnectionError(
                        f"Unexpected HTTP status: {resp.status}"
                    )

                buf = bytearray()

                while not self._stop_event.is_set():

                    # Read until the next multipart header is complete.
                    while b"\r\n\r\n" not in buf:
                        chunk = resp.read1(16384)

                        if not chunk:
                            raise ConnectionError("Stream ended")

                        buf.extend(chunk)

                    hdr_end = buf.find(b"\r\n\r\n")
                    header_bytes = bytes(buf[:hdr_end])
                    del buf[:hdr_end + 4]

                    # Extract JPEG content length.
                    content_length = None

                    for line in header_bytes.split(b"\r\n"):
                        if line.lower().startswith(b"content-length:"):
                            try:
                                content_length = int(
                                    line.split(b":", 1)[1].strip()
                                )
                            except ValueError:
                                content_length = None

                    if content_length is None:
                        continue

                    if content_length <= 0:
                        continue

                    # Read the complete JPEG frame.
                    while len(buf) < content_length:
                        chunk = resp.read1(16384)

                        if not chunk:
                            raise ConnectionError("Stream ended")

                        buf.extend(chunk)

                    jpg = bytes(buf[:content_length])
                    del buf[:content_length]

                    # Publish only the newest JPEG.
                    with self.lock:
                        self._jpg = jpg
                        self.frame_id += 1

            except Exception as e:
                if self._stop_event.is_set():
                    break

                print(
                    f"Stream error: {e} "
                    "-- reconnecting in 1s"
                )

                self._stop_event.wait(1)

            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

                with self._conn_lock:
                    if self._conn is conn:
                        self._conn = None

        print("ESP32 camera reader stopped.")

    def read(self):
        """Decodes the latest received JPEG.
        Returns (success, frame, frame_id).
        """

        with self.lock:
            jpg = self._jpg
            fid = self.frame_id

        if jpg is None:
            return False, None, fid

        if fid != self._decoded_id or self.frame is None:
            img = cv2.imdecode(
                np.frombuffer(jpg, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )

            if img is not None:
                self.frame = img
                self._decoded_id = fid

            elif self.frame is None:
                return False, None, fid

        return True, self.frame.copy(), self._decoded_id

    def isOpened(self):
        return self.running and self._thread.is_alive()

    def release(self):
        """Stop the reader thread and release its HTTP connection."""

        if not self.running:
            return

        self.running = False
        self._stop_event.set()

        # Interrupt a potentially blocked HTTP read.
        with self._conn_lock:
            conn = self._conn

        if conn is not None:
            try:
                if conn.sock is not None:
                    conn.sock.shutdown(socket.SHUT_RDWR)

                conn.close()

            except OSError:
                pass

        # Wait for the reader thread to terminate.
        if self._thread.is_alive():
            self._thread.join(timeout=3)

        if self._thread.is_alive():
            print(
                "Warning: ESP32 camera reader "
                "did not shut down within 3 seconds."
            )


def main(sensor_manager=None, stop_event=None, event_pump=None):
    """Run visual sensing and publish measurements to shared sensor state."""

    # Create these only when running this module independently.
    if sensor_manager is None:
        sensor_manager = SensorManager()
    if stop_event is None:
        stop_event = threading.Event()

    # ESP32 camera
    camera = ESP32Stream("http://192.168.1.62/stream")
    print("Waiting for stream to connect...")
    for _ in range(30):
        if event_pump is not None:
            event_pump()
        if stop_event.is_set():
            break
        if camera.frame_id > 0:
            break
        time.sleep(0.5)

    if stop_event.is_set():
        camera.release()
        return

    # MacBook built-in camera
    # camera = cv2.VideoCapture(0)

    detector = HandDetector()
    face_detector = FaceDetector()
    wave_detector = WaveDetector()
    movement_tracker = MovementTracker()
    gaze_tracker = GazeTracker()
    start_time = time.monotonic()
    new_frame_counter = 0

    # Cache the last drawn overlay so frames where inference is skipped
    # still show landmarks/text instead of flickering back to a bare frame.
    last_hand_landmarks_list = []
    last_wave_text = False
    wave_was_active = False
    last_movement_data = None
    last_face_data = None
    last_gaze_data = None

    fps_counter = 0
    fps_timer = time.monotonic()
    fps = 0.0

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera")

        print("Larobot hand tracking started! Press Q to quit.")

        while not stop_event.is_set():
            if event_pump is not None:
                event_pump()
            if stop_event.is_set():
                break

            success, frame, _ = camera.read()

            if not success:
                time.sleep(0.05)
                continue

            new_frame_counter += 1

            frame = cv2.flip(frame, 1)  # mirror
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            if new_frame_counter % PROCESS_EVERY_N == 0:
                results = detector.detect(frame, timestamp_ms)
                last_hand_landmarks_list = results.hand_landmarks
                last_face_data = face_detector.detect(frame)
                last_wave_text = False
                last_gaze_data = gaze_tracker.detect(frame)

                # Update movement tracker
                if last_hand_landmarks_list:
                    hand_landmarks = last_hand_landmarks_list[0]

                    last_movement_data = movement_tracker.update(
                        hand_landmarks,
                        timestamp_ms / 1000.0
                    )
                else:
                    last_movement_data = movement_tracker.update(
                        None,
                        timestamp_ms / 1000.0
                    )

                # Extract latest visual measurements.
                hand_detected = bool(last_hand_landmarks_list)

                palm_open = (
                    is_palm_open(last_hand_landmarks_list[0])
                    if hand_detected
                    else False
                )

                wave_detected = False

                for hand_landmarks in last_hand_landmarks_list:
                    if is_palm_open(hand_landmarks):
                        middle_finger = hand_landmarks[12]

                        if wave_detector.update(
                            middle_finger.x,
                            middle_finger.y,
                            timestamp_ms / 1000.0
                        ):
                            last_wave_text = True
                            wave_detected = True
                    else:
                        wave_detector.positions.clear()

                if wave_detected and not wave_was_active:
                    print("Wave detected!")
                wave_was_active = wave_detected

                person_present = (
                    bool(last_face_data)
                    and last_face_data.get("person_present", False)
                )

                gaze_state = "unknown"
                head_orientation = "unknown"
                head_yaw = None

                if last_gaze_data:
                    gaze_state = last_gaze_data.get(
                        "gaze_state",
                        "unknown",
                    )
                    head_orientation = last_gaze_data.get(
                        "head_orientation",
                        "unknown",
                    )
                if last_gaze_data and last_gaze_data.get("face_detected"):
                    head_yaw = last_gaze_data.get("head_yaw")

                hand_x = (
                    last_movement_data.get("hand_x")
                    if last_movement_data
                    else None
                )

                hand_y = (
                    last_movement_data.get("hand_y")
                    if last_movement_data
                    else None
                )

                # Publish visual measurements to shared sensor state.
                sensor_manager.update_visual(
                    person_present=person_present,
                    gaze_state=gaze_state,
                    head_orientation=head_orientation,
                    head_yaw=head_yaw,
                    hand_detected=hand_detected,
                    hand_x=hand_x,
                    hand_y=hand_y,
                    palm_open=palm_open,
                    wave_detected=wave_detected,
                )

            # Draw overlay using the most recent inference result
            height, width, _ = frame.shape

            if last_face_data and last_face_data["person_present"]:
                x, y, w, h = last_face_data["bounding_box"]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "PERFORMER DETECTED",
                    (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 255),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "NO PERFORMER",
                    (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            for hand_landmarks in last_hand_landmarks_list:
                if is_palm_open(hand_landmarks):
                    cv2.putText(frame, "PALM OPEN", (30, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                for landmark in hand_landmarks:
                    x, y = int(landmark.x * width), int(landmark.y * height)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            if last_wave_text:
                cv2.putText(frame, "WAVE DETECTED!", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            fps_counter += 1
            now = time.monotonic()
            if now - fps_timer >= 1.0:
                fps = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer = now

            if last_movement_data and last_movement_data["hand_detected"]:

                hand_x = last_movement_data["hand_x"]
                hand_y = last_movement_data["hand_y"]
                velocity = last_movement_data["velocity"]

                cv2.putText(
                    frame,
                    f"Position: ({hand_x:.2f}, {hand_y:.2f})",
                    (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                if velocity is not None:
                    cv2.putText(
                        frame,
                        f"Velocity: {velocity:.3f}",
                        (30, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )


            cv2.putText(frame, f"FPS: {fps:.1f}", (width - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Display gaze state
            if last_gaze_data and last_gaze_data["face_detected"]:
                gaze_state = last_gaze_data["gaze_state"]

                cv2.putText(
                    frame,
                    f"Gaze: {gaze_state}",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Larobot Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break

    finally:
        # Also stop the audio pipeline when the camera exits or fails.
        stop_event.set()
        camera.release()
        detector.close()
        face_detector.close()
        gaze_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
