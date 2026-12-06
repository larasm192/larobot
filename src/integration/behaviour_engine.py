"""Map sensor state to musical, social, and movement responses."""

import logging
import math
import time
from datetime import datetime, timezone


_LOGGER = logging.getLogger(__name__)


EMOTION_RESPONSES = {
    "disgust": "displeased",
    "sadness": "sad",
    "anger": "angry",
    "fear": "concerned",
    "surprise": "surprised",
    "joy": "happy",
}

MIN_EMOTION_CONFIDENCE = 0.35
CONFIRMATION_WINDOWS = 1
SOCIAL_ACKNOWLEDGEMENT_SECONDS = 2.0
END_OF_SONG_QUIET_SECONDS = 3.0
DANCE_DURATION_SECONDS = 5.0


class BehaviourEngine:
    """Keep expressions, social acknowledgement, and movement independent."""

    def __init__(self):
        self.musical_response = "listening"
        self.social_response = "idle"
        self.movement_response = "idle"
        self.overall_behaviour = "listening"

        self._last_emotion_timestamp = None
        self._candidate_response = None
        self._candidate_count = 0
        self._last_wave_detected = False
        self._social_until = 0.0
        self._audio_was_active = False
        self._quiet_since = None
        self._end_of_song_triggered = False
        self._dance_until = None

    def update(self, snapshot):
        """Update behaviour from one latest-value sensor snapshot."""

        now = time.monotonic()
        transitions = []

        self._update_emotion(snapshot.audio, now, transitions)
        self._update_movement(snapshot.audio, now, transitions)
        self._update_wave(snapshot.visual, now, transitions)

        if self.social_response != "idle" and now >= self._social_until:
            self.social_response = "idle"
            self._record_transition(
                "wave acknowledgement duration elapsed",
                "acknowledgement timeout",
                now,
                transitions,
            )

        return transitions

    def get_state(self):
        """Return the current musical, social, and combined responses."""

        return {
            "musical_response": self.musical_response,
            "social_response": self.social_response,
            "movement_response": self.movement_response,
            "overall_behaviour": self.overall_behaviour,
        }

    def _update_movement(self, audio, now, transitions):
        if audio.active is True:
            self._audio_was_active = True
            self._quiet_since = None
            self._end_of_song_triggered = False
            self._dance_until = None
            self.movement_response = "idle"
            return

        if audio.active is not False:
            self._quiet_since = None
            self._finish_dance_if_due(now)
            return

        if not self._audio_was_active:
            self._quiet_since = None
            self.movement_response = "idle"
            return

        if self._end_of_song_triggered:
            self._finish_dance_if_due(now)
            self.movement_response = (
                "dancing" if self._dance_until is not None else "idle"
            )
            return

        if self._quiet_since is None:
            self._quiet_since = now

        quiet_duration = now - self._quiet_since
        if quiet_duration >= END_OF_SONG_QUIET_SECONDS:
            self._end_of_song_triggered = True
            self._dance_until = now + DANCE_DURATION_SECONDS
            self.movement_response = "dancing"
            self.musical_response = "listening"
            self._candidate_response = None
            self._candidate_count = 0
            _LOGGER.info(
                "End of song detected after %.1f seconds of quiet",
                quiet_duration,
            )
            self._record_transition(
                f"song ended after {quiet_duration:.1f} seconds of quiet",
                "end_of_song",
                now,
                transitions,
            )
        else:
            self.movement_response = "idle"

    def _finish_dance_if_due(self, now):
        if self._dance_until is not None and now >= self._dance_until:
            self._dance_until = None
            self.movement_response = "idle"

    def _update_emotion(self, audio, now, transitions):
        timestamp = audio.emotion_timestamp
        if timestamp is None or timestamp == self._last_emotion_timestamp:
            return

        self._last_emotion_timestamp = timestamp
        label = (audio.lyric_emotion or "").strip().lower()
        response = EMOTION_RESPONSES.get(label)
        confidence = audio.lyric_emotion_confidence

        if (
            response is None
            or confidence is None
            or not math.isfinite(confidence)
            or confidence < MIN_EMOTION_CONFIDENCE
        ):
            self._candidate_response = None
            self._candidate_count = 0
            return

        if response == self._candidate_response:
            self._candidate_count += 1
        else:
            self._candidate_response = response
            self._candidate_count = 1

        if (
            self._candidate_count < CONFIRMATION_WINDOWS
            or response == self.musical_response
        ):
            return

        self.musical_response = response
        self._record_transition(
            (
                f"lyric emotion {label} confidence {confidence:.3f}; "
                f"confirmed in {self._candidate_count} windows"
            ),
            f"lyric_emotion={label}, confidence={confidence:.3f}",
            now,
            transitions,
        )

    def _update_wave(self, visual, now, transitions):
        wave_detected = visual.wave_detected is True

        if wave_detected and not self._last_wave_detected:
            self.social_response = "acknowledging"
            self._social_until = now + SOCIAL_ACKNOWLEDGEMENT_SECONDS
            self._record_transition(
                "wave detected; social acknowledgement",
                "wave_detected=True",
                now,
                transitions,
            )

        self._last_wave_detected = wave_detected

    def _record_transition(self, reason, trigger, now, transitions):
        new_behaviour = self._combined_behaviour()
        if new_behaviour == self.overall_behaviour:
            return

        previous_behaviour = self.overall_behaviour
        self.overall_behaviour = new_behaviour
        transitions.append(
            {
                "timestamp_monotonic": now,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "previous_behaviour": previous_behaviour,
                "new_behaviour": new_behaviour,
                "trigger": trigger,
                "reason": reason,
                "musical_response": self.musical_response,
                "social_response": self.social_response,
                "overall_behaviour": new_behaviour,
            }
        )

    def _combined_behaviour(self):
        if self.social_response != "idle":
            return f"{self.social_response} + {self.musical_response}"
        return self.musical_response
