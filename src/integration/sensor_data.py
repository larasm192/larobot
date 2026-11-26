
"""Shared data structures for audio and visual sensor inputs."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import time


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AudioSensorData:
    """Latest measurements from the audio sensing pipeline."""

    timestamp: float = field(default_factory=time.monotonic)

    # Acoustic features
    rms: Optional[float] = None
    onset_strength: Optional[float] = None
    spectral_centroid: Optional[float] = None

    # Musical features
    bpm: Optional[float] = None
    bpm_confidence: Optional[float] = None
    active: Optional[bool] = None

    # Lyric analysis
    lyrics: Optional[str] = None
    lyric_emotion: Optional[str] = None
    lyric_emotion_confidence: Optional[float] = None

    timestamp_utc: Optional[str] = None
    features_timestamp: Optional[float] = None
    features_timestamp_utc: Optional[str] = None
    tempo_timestamp: Optional[float] = None
    tempo_timestamp_utc: Optional[str] = None
    lyrics_timestamp: Optional[float] = None
    lyrics_timestamp_utc: Optional[str] = None
    emotion_timestamp: Optional[float] = None
    emotion_timestamp_utc: Optional[str] = None


@dataclass
class VisualSensorData:
    """Latest measurements from the visual sensing pipeline."""

    timestamp: float = field(default_factory=time.monotonic)

    # Performer presence
    person_present: Optional[bool] = None

    # Gaze and head orientation
    gaze_state: Optional[str] = None
    head_yaw: Optional[float] = None

    # Hand movement
    hand_detected: Optional[bool] = None
    hand_x: Optional[float] = None
    hand_y: Optional[float] = None
    movement_intensity: Optional[float] = None

    # Gesture recognition
    palm_open: Optional[bool] = None
    wave_detected: Optional[bool] = None
    timestamp_utc: Optional[str] = None


@dataclass
class SensorSnapshot:
    """Combined snapshot of the latest audio and visual measurements."""

    timestamp: float = field(default_factory=time.monotonic)

    audio: AudioSensorData = field(
        default_factory=AudioSensorData
    )

    visual: VisualSensorData = field(
        default_factory=VisualSensorData
    )

    timestamp_utc: str = field(default_factory=_utc_now)
