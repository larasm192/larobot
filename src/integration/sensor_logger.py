"""Write timestamped latest sensor and behaviour state to a unified CSV."""

import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from .behaviour_engine import BehaviourEngine


OUTPUT_FILE = Path("sensor_log.csv")
LOG_INTERVAL_SECONDS = 0.25

_LOGGER = logging.getLogger(__name__)

_AUDIO_VALUE_FIELDS = (
    "rms",
    "bpm",
    "raw_bpm",
    "bpm_confidence",
    "active",
    "lyrics",
    "lyric_emotion",
    "lyric_emotion_confidence",
)
_VISUAL_VALUE_FIELDS = (
    "face_detected",
    "person_present",
    "performer_arrival_timestamp",
    "hand_detected",
    "palm_open",
    "wave_detected",
)

FIELDNAMES = (
    "timestamp_utc",
    "monotonic_time",
    "snapshot_timestamp_utc",
    "snapshot_monotonic_time",
    "audio_timestamp_utc",
    "audio_monotonic_time",
    "audio_features_timestamp_utc",
    "audio_features_monotonic_time",
    "audio_tempo_timestamp_utc",
    "audio_tempo_monotonic_time",
    "lyrics_timestamp_utc",
    "lyrics_monotonic_time",
    "emotion_timestamp_utc",
    "emotion_monotonic_time",
    *_AUDIO_VALUE_FIELDS,
    "visual_timestamp_utc",
    "visual_monotonic_time",
    *_VISUAL_VALUE_FIELDS,
    "musical_response",
    "social_response",
    "arrival_response",
    "movement_response",
    "overall_behaviour",
    "transition_timestamp_utc",
    "transition_monotonic_time",
    "transition_previous_behaviour",
    "transition_new_behaviour",
    "transition_trigger",
    "transition_reason",
)


def _build_row(snapshot, behaviour, transition=None):
    """Build a flat CSV row, leaving unavailable values empty."""

    audio = snapshot.audio
    visual = snapshot.visual
    transition = transition or {}
    behaviour_at_transition = {
        field: transition.get(field, value)
        for field, value in behaviour.items()
    }

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "monotonic_time": time.monotonic(),
        "snapshot_timestamp_utc": snapshot.timestamp_utc,
        "snapshot_monotonic_time": snapshot.timestamp,
        "audio_timestamp_utc": audio.timestamp_utc,
        "audio_monotonic_time": (
            audio.timestamp if audio.timestamp_utc is not None else None
        ),
        "audio_features_timestamp_utc": audio.features_timestamp_utc,
        "audio_features_monotonic_time": audio.features_timestamp,
        "audio_tempo_timestamp_utc": audio.tempo_timestamp_utc,
        "audio_tempo_monotonic_time": audio.tempo_timestamp,
        "lyrics_timestamp_utc": audio.lyrics_timestamp_utc,
        "lyrics_monotonic_time": audio.lyrics_timestamp,
        "emotion_timestamp_utc": audio.emotion_timestamp_utc,
        "emotion_monotonic_time": audio.emotion_timestamp,
        "visual_timestamp_utc": visual.timestamp_utc,
        "visual_monotonic_time": (
            visual.timestamp if visual.timestamp_utc is not None else None
        ),
        **behaviour_at_transition,
        "transition_timestamp_utc": transition.get("timestamp_utc"),
        "transition_monotonic_time": transition.get(
            "timestamp_monotonic"
        ),
        "transition_previous_behaviour": transition.get(
            "previous_behaviour"
        ),
        "transition_new_behaviour": transition.get("new_behaviour"),
        "transition_trigger": transition.get("trigger"),
        "transition_reason": transition.get("reason"),
    }

    for field in _AUDIO_VALUE_FIELDS:
        row[field] = getattr(audio, field)

    for field in _VISUAL_VALUE_FIELDS:
        row[field] = getattr(visual, field)

    return row


def _snapshot_signature(snapshot, behaviour):
    return (
        tuple(vars(snapshot.audio).items()),
        tuple(vars(snapshot.visual).items()),
        tuple(behaviour.items()),
    )


def run_sensor_logger(
    sensor_manager,
    stop_event,
    behaviour_engine=None,
    output_file=OUTPUT_FILE,
    interval_seconds=LOG_INTERVAL_SECONDS,
    on_behaviour_update=None,
):
    """Log sensor state and publish behaviour outside sensing threads."""

    if behaviour_engine is None:
        behaviour_engine = BehaviourEngine()

    output_file = Path(output_file)
    _LOGGER.info("Unified sensor CSV logging to %s", output_file.resolve())

    try:
        with output_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
            writer.writeheader()
            csv_file.flush()

            last_signature = None

            while not stop_event.is_set():
                snapshot = sensor_manager.get_snapshot()
                transitions = behaviour_engine.update(snapshot)
                sensor_manager.set_servo_active(
                    behaviour_engine.servo_active
                )
                behaviour = behaviour_engine.get_state()
                signature = _snapshot_signature(snapshot, behaviour)

                if on_behaviour_update is not None:
                    on_behaviour_update(behaviour)

                for transition in transitions:
                    _LOGGER.info(
                        "Behaviour transition: %s -> %s (%s)",
                        transition["previous_behaviour"],
                        transition["new_behaviour"],
                        transition["reason"],
                    )

                if transitions or signature != last_signature:
                    rows = transitions or [None]
                    for transition in rows:
                        writer.writerow(
                            _build_row(snapshot, behaviour, transition)
                        )
                    csv_file.flush()
                    last_signature = signature

                stop_event.wait(interval_seconds)

    except OSError:
        _LOGGER.exception("Unable to write unified sensor CSV")
        stop_event.set()
        raise

    _LOGGER.info("Unified sensor CSV closed")
