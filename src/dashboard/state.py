"""Presentation state derived from shared sensor snapshots."""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from ..audio.key_config import MIN_RMS


HISTORY_SECONDS = 60.0
MAX_RMS_SAMPLES = 256
MAX_BPM_SAMPLES = 64
FEATURE_STALE_SECONDS = 1.0
NO_SIGNAL_GRACE_SECONDS = 2.0
TEMPO_STALE_SECONDS = 5.0


@dataclass(frozen=True)
class MonitorView:
    """Values and status to present without changing the source snapshot."""

    connection: str
    rms: Optional[float]
    active: Optional[bool]
    bpm: Optional[float]
    confidence: Optional[float]
    bpm_reliable: bool


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
    )


class MonitorState:
    """Keep bounded graph histories and derive display-ready values."""

    def __init__(self, confidence_cutoff=0.70):
        self.confidence_cutoff = confidence_cutoff
        self._started_at = time.monotonic()
        self.rms_history = deque(maxlen=MAX_RMS_SAMPLES)
        self.bpm_history = deque(maxlen=MAX_BPM_SAMPLES)
        self._last_feature_timestamp = None
        self._last_tempo_timestamp = None
        self._has_seen_features = False
        self._feature_stale_gap_added = False
        self._tempo_stale_gap_added = False
        self._pipeline_gap_added = False
        self._rms = None
        self._active = None
        self._bpm = None
        self._confidence = None

    def update(self, snapshot, now):
        """Consume a snapshot and return the current presentation state."""

        audio = snapshot.audio
        feature_timestamp = audio.features_timestamp
        tempo_timestamp = audio.tempo_timestamp

        if (
            feature_timestamp is not None
            and feature_timestamp != self._last_feature_timestamp
        ):
            self._last_feature_timestamp = feature_timestamp
            self._has_seen_features = True
            self._feature_stale_gap_added = False
            self._pipeline_gap_added = False
            self._rms = (
                float(audio.rms) if _finite_number(audio.rms) else None
            )
            if isinstance(audio.active, bool):
                self._active = audio.active
            elif self._rms is not None:
                self._active = self._rms >= MIN_RMS
            else:
                self._active = None
            self.rms_history.append((feature_timestamp, self._rms))

        if (
            tempo_timestamp is not None
            and tempo_timestamp != self._last_tempo_timestamp
        ):
            self._last_tempo_timestamp = tempo_timestamp
            self._tempo_stale_gap_added = False
            self._bpm = (
                float(audio.bpm) if _finite_number(audio.bpm) else None
            )
            self._confidence = (
                min(max(float(audio.bpm_confidence), 0.0), 1.0)
                if (
                    self._bpm is not None
                    and _finite_number(audio.bpm_confidence)
                )
                else None
            )
            reliable = (
                self._bpm is not None
                and self._confidence is not None
                and self._confidence >= self.confidence_cutoff
                and feature_timestamp is not None
                and now - feature_timestamp <= FEATURE_STALE_SECONDS
            )
            self.bpm_history.append(
                (tempo_timestamp, self._bpm if reliable else None)
            )

        self._trim_history(now)

        if feature_timestamp is None:
            connection = (
                "NO SIGNAL"
                if (
                    self._has_seen_features
                    or now - self._started_at > NO_SIGNAL_GRACE_SECONDS
                )
                else "WAITING"
            )
        elif now - feature_timestamp > FEATURE_STALE_SECONDS:
            connection = "STALE DATA"
            if not self._feature_stale_gap_added:
                self.rms_history.append((now, None))
                self._feature_stale_gap_added = True
        else:
            connection = "LIVE"

        if connection != "LIVE":
            if self._has_seen_features and not self._pipeline_gap_added:
                self.bpm_history.append((now, None))
                self._pipeline_gap_added = True
            bpm = None
            confidence = None
        elif (
            tempo_timestamp is not None
            and now - tempo_timestamp > TEMPO_STALE_SECONDS
        ):
            if not self._tempo_stale_gap_added:
                self.bpm_history.append((now, None))
                self._tempo_stale_gap_added = True
            bpm = None
            confidence = None
        else:
            bpm = self._bpm
            confidence = self._confidence

        bpm_reliable = (
            bpm is not None
            and confidence is not None
            and confidence >= self.confidence_cutoff
        )

        if connection != "LIVE":
            rms = None
            active = None
        else:
            rms = self._rms
            active = self._active

        return MonitorView(
            connection=connection,
            rms=rms,
            active=active,
            bpm=bpm,
            confidence=confidence,
            bpm_reliable=bpm_reliable,
        )

    def _trim_history(self, now):
        cutoff = now - HISTORY_SECONDS
        while self.rms_history and self.rms_history[0][0] < cutoff:
            self.rms_history.popleft()
        while self.bpm_history and self.bpm_history[0][0] < cutoff:
            self.bpm_history.popleft()
