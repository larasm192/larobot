
"""Combines and maintains the latest audio and visual sensor data."""

import threading
import time
from dataclasses import replace
from datetime import datetime, timezone

from .sensor_data import (
    AudioSensorData,
    VisualSensorData,
    SensorSnapshot,
)


_AUDIO_TIMESTAMP_GROUPS = {
    "features": {
        "rms",
        "onset_strength",
        "spectral_centroid",
        "active",
    },
    "tempo": {"bpm", "bpm_confidence"},
    "lyrics": {"lyrics"},
    "emotion": {"lyric_emotion", "lyric_emotion_confidence"},
}


class SensorManager:
    """Thread-safe manager for combined sensor measurements."""

    def __init__(self):
        self._lock = threading.Lock()

        self._audio_data = AudioSensorData()
        self._visual_data = VisualSensorData()

    def update_audio(self, **measurements):
        """Update the latest audio measurements."""

        with self._lock:
            for key, value in measurements.items():
                if not hasattr(self._audio_data, key):
                    raise ValueError(
                        f"Unknown audio measurement: {key}"
                    )

                setattr(self._audio_data, key, value)

            now = time.monotonic()
            timestamp_utc = datetime.now(timezone.utc).isoformat()
            self._audio_data.timestamp = now
            self._audio_data.timestamp_utc = timestamp_utc

            for group, fields in _AUDIO_TIMESTAMP_GROUPS.items():
                if fields.intersection(measurements):
                    setattr(self._audio_data, f"{group}_timestamp", now)
                    setattr(
                        self._audio_data,
                        f"{group}_timestamp_utc",
                        timestamp_utc,
                    )

    def update_visual(self, **measurements):
        """Update the latest visual measurements."""

        with self._lock:
            for key, value in measurements.items():
                if not hasattr(self._visual_data, key):
                    raise ValueError(
                        f"Unknown visual measurement: {key}"
                    )

                setattr(self._visual_data, key, value)

            self._visual_data.timestamp = time.monotonic()
            self._visual_data.timestamp_utc = datetime.now(
                timezone.utc
            ).isoformat()

    def get_snapshot(self):
        """Return a consistent copy of the latest sensor measurements."""

        with self._lock:
            return SensorSnapshot(
                timestamp=time.monotonic(),
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                audio=replace(self._audio_data),
                visual=replace(self._visual_data),
            )

    def reset_audio(self):
        """Reset audio measurements without affecting visual data."""

        with self._lock:
            self._audio_data = AudioSensorData()

    def reset_visual(self):
        """Reset visual measurements without affecting audio data."""

        with self._lock:
            self._visual_data = VisualSensorData()

    def reset(self):
        """Reset all sensor measurements."""

        with self._lock:
            self._audio_data = AudioSensorData()
            self._visual_data = VisualSensorData()
