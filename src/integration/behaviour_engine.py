"""Map sensor state to musical, social, and movement responses."""

import logging
import math
import time
from datetime import datetime, timezone
from enum import Enum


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
PERFORMER_ARRIVAL_RESPONSE_SECONDS = 3.0
END_OF_SONG_QUIET_SECONDS = 3.0
DANCE_DURATION_SECONDS = 5.0
END_OF_SONG_COOLDOWN_SECONDS = 1.5
PLAYBACK_REARM_SECONDS = 1.0


class _EndOfSongState(Enum):
    PLAYING = "PLAYING"
    SERVO_ACTIVE = "SERVO_ACTIVE"
    COOLDOWN = "COOLDOWN"
    WAITING_FOR_PLAYBACK = "WAITING_FOR_PLAYBACK"


class BehaviourEngine:
    """Keep expressions, social acknowledgement, and movement independent."""

    def __init__(self, cooldown_seconds=END_OF_SONG_COOLDOWN_SECONDS):
        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be finite and non-negative")

        self.musical_response = "listening"
        self.social_response = "idle"
        self.arrival_response = "idle"
        self.movement_response = "idle"
        self.overall_behaviour = "listening"
        self._cooldown_seconds = float(cooldown_seconds)

        self._last_emotion_timestamp = None
        self._candidate_response = None
        self._candidate_count = 0
        self._last_wave_detected = False
        self._last_arrival_timestamp = None
        self._arrival_until = None
        self._social_until = 0.0
        self._detection_state = _EndOfSongState.PLAYING
        self._audio_was_active = False
        self._quiet_since = None
        self._dance_until = None
        self._servo_active_since = None
        self._servo_active_until = None
        self._reset_musical_response_after_servo = False
        self._cooldown_until = None
        self._playback_active_since = None

    def update(self, snapshot):
        """Update behaviour from one latest-value sensor snapshot."""

        now = time.monotonic()
        transitions = []

        arrival_was_active = self.arrival_response == "surprised"
        self._update_emotion(snapshot.audio, now, transitions)
        self._update_arrival(snapshot.visual, now)
        self.arrival_response = (
            "surprised"
            if self._arrival_until is not None and now < self._arrival_until
            else "idle"
        )
        self._update_wave(snapshot.visual, now, transitions)

        if self.social_response != "idle" and now >= self._social_until:
            self.social_response = "idle"
            self._record_transition(
                "wave acknowledgement duration elapsed",
                "acknowledgement timeout",
                now,
                transitions,
            )

        if self.arrival_response == "surprised" and not arrival_was_active:
            self._record_transition(
                "performer arrival response started",
                "performer_arrived=True",
                now,
                transitions,
            )
        elif arrival_was_active and self.arrival_response == "idle":
            self._record_transition(
                "performer arrival response expired",
                "performer_arrival_timeout",
                now,
                transitions,
            )

        self._update_movement(snapshot.audio, now, transitions)
        return transitions

    def get_state(self):
        """Return the current musical, social, and combined responses."""

        return {
            "musical_response": self.musical_response,
            "social_response": self.social_response,
            "arrival_response": self.arrival_response,
            "movement_response": self.movement_response,
            "overall_behaviour": self.overall_behaviour,
        }

    @property
    def servo_active(self):
        """Whether the servo is currently in its active movement window."""

        return self._detection_state is _EndOfSongState.SERVO_ACTIVE

    def _update_movement(self, audio, now, transitions):
        if self._detection_state is _EndOfSongState.SERVO_ACTIVE:
            if self._dance_until is not None and now < self._dance_until:
                self.movement_response = "dancing"
            else:
                self.movement_response = "idle"
                self._dance_until = None

            if now < self._servo_active_until:
                return

            servo_duration = now - self._servo_active_since
            self._servo_active_since = None
            self._servo_active_until = None
            self._audio_was_active = False
            self._quiet_since = None
            self._playback_active_since = None
            self._cooldown_until = now + self._cooldown_seconds
            self._set_detection_state(
                _EndOfSongState.COOLDOWN,
                (
                    f"servo stopped after {servo_duration:.1f}s; "
                    f"cooldown {self._cooldown_seconds:.1f}s started"
                ),
            )
            if self._reset_musical_response_after_servo:
                self._reset_musical_response_after_servo = False
                self.musical_response = "listening"
                self._record_transition(
                    "servo motion completed; end-of-song response reset",
                    "servo_motion_complete",
                    now,
                    transitions,
                )

        if self._detection_state is _EndOfSongState.COOLDOWN:
            self.movement_response = "idle"
            if now < self._cooldown_until:
                return

            self._cooldown_until = None
            self._set_detection_state(
                _EndOfSongState.WAITING_FOR_PLAYBACK,
                f"cooldown of {self._cooldown_seconds:.1f}s elapsed",
            )

        if self._detection_state is _EndOfSongState.WAITING_FOR_PLAYBACK:
            self.movement_response = "idle"
            if audio.active is not True:
                self._playback_active_since = None
                return

            if self._playback_active_since is None:
                self._playback_active_since = now
                return

            active_duration = now - self._playback_active_since
            if active_duration < PLAYBACK_REARM_SECONDS:
                return

            self._audio_was_active = True
            self._quiet_since = None
            self._playback_active_since = None
            self._set_detection_state(
                _EndOfSongState.PLAYING,
                (
                    "audio remained active for "
                    f"{active_duration:.1f}s"
                ),
            )
            return

        if audio.active is True:
            self._audio_was_active = True
            self._quiet_since = None
            self._dance_until = None
            self.movement_response = "idle"
            return

        if audio.active is not False:
            self._quiet_since = None
            return

        if not self._audio_was_active:
            self._quiet_since = None
            self.movement_response = "idle"
            return

        if self._quiet_since is None:
            self._quiet_since = now

        quiet_duration = now - self._quiet_since
        if quiet_duration >= END_OF_SONG_QUIET_SECONDS:
            self._dance_until = now + DANCE_DURATION_SECONDS
            self.movement_response = "dancing"
            self.musical_response = "excited"
            self._reset_musical_response_after_servo = True
            self._candidate_response = None
            self._candidate_count = 0
            _LOGGER.info(
                "End of song detected after %.1f seconds of quiet",
                quiet_duration,
            )
            self._start_servo_activity(
                now,
                self._dance_until,
                f"{quiet_duration:.1f}s of continuous silence after audio",
            )
            self._record_transition(
                f"song ended after {quiet_duration:.1f} seconds of quiet",
                "end_of_song",
                now,
                transitions,
            )
        else:
            self.movement_response = "idle"

    def _start_servo_activity(self, now, active_until, reason):
        if self._detection_state is not _EndOfSongState.SERVO_ACTIVE:
            self._servo_active_since = now
            self._servo_active_until = active_until
            self._cooldown_until = None
            self._set_detection_state(_EndOfSongState.SERVO_ACTIVE, reason)
        else:
            self._servo_active_until = max(
                self._servo_active_until,
                active_until,
            )

        self._audio_was_active = False
        self._quiet_since = None
        self._playback_active_since = None

    def _set_detection_state(self, new_state, reason):
        previous_state = self._detection_state
        self._detection_state = new_state
        _LOGGER.info(
            "End-of-song detector: %s -> %s (%s)",
            previous_state.value,
            new_state.value,
            reason,
        )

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
            self._start_servo_activity(
                now,
                self._social_until,
                (
                    "wave acknowledgement; "
                    f"servo active for {SOCIAL_ACKNOWLEDGEMENT_SECONDS:.1f}s"
                ),
            )
            self._record_transition(
                "wave detected; social acknowledgement",
                "wave_detected=True",
                now,
                transitions,
            )

        self._last_wave_detected = wave_detected

    def _update_arrival(self, visual, now):
        timestamp = visual.performer_arrival_timestamp
        if timestamp is None or (
            self._last_arrival_timestamp is not None
            and timestamp <= self._last_arrival_timestamp
        ):
            return

        self._last_arrival_timestamp = timestamp
        arrival_until = timestamp + PERFORMER_ARRIVAL_RESPONSE_SECONDS
        if arrival_until > now:
            self._arrival_until = arrival_until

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
                "arrival_response": self.arrival_response,
                "overall_behaviour": new_behaviour,
            }
        )

    def _combined_behaviour(self):
        if self.social_response != "idle":
            return f"{self.social_response} + {self.musical_response}"
        if self.arrival_response == "surprised":
            return "surprised"
        return self.musical_response
