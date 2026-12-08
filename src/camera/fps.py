"""Rolling frame-rate measurements based on unique frame IDs."""

import threading
import time
from collections import deque


class RollingFrameRate:
    """Measure unique frames in a rolling window using monotonic timestamps."""

    def __init__(self, window_seconds=1.0):
        self._window_ns = int(window_seconds * 1_000_000_000)
        self._lock = threading.Lock()
        self._timestamps = deque()
        self._first_timestamp_ns = None
        self._last_frame_id = None

    def record(self, frame_id, timestamp_ns=None):
        """Record one frame once; return False for a repeated frame ID."""

        if timestamp_ns is None:
            timestamp_ns = time.monotonic_ns()

        with self._lock:
            if frame_id == self._last_frame_id:
                return False

            self._last_frame_id = frame_id
            if self._first_timestamp_ns is None:
                self._first_timestamp_ns = timestamp_ns
            self._timestamps.append(timestamp_ns)
            return True

    def fps(self, now_ns=None):
        """Return frames per second over the trailing window, or None at startup."""

        if now_ns is None:
            now_ns = time.monotonic_ns()

        with self._lock:
            if self._first_timestamp_ns is None:
                return None

            window_start_ns = max(
                self._first_timestamp_ns,
                now_ns - self._window_ns,
            )
            elapsed_ns = now_ns - window_start_ns
            if elapsed_ns < self._window_ns:
                return None

            while (
                self._timestamps
                and self._timestamps[0] < window_start_ns
            ):
                self._timestamps.popleft()

            if not self._timestamps:
                return 0.0

            return len(self._timestamps) / (elapsed_ns / 1_000_000_000)
