"""Tempo Detector (for Robot Emotion + Dance)"""

import time
from collections import deque

import librosa
import numpy as np

from ..audio.key_config import (
    MIN_RMS,
    SAMPLE_RATE,
    TEMPO_WINDOW_SECONDS,
    UDP_PORT,
)
from ..audio.udp_audio import AudioRingBuffer, UDPAudioReceiver


WINDOW_SECONDS = TEMPO_WINDOW_SECONDS
UPDATE_INTERVAL = 2

CANDIDATE_REQUIRED = 3
CANDIDATE_TOLERANCE = 5
TEMPO_CHANGE_THRESHOLD = 20
HALF_DOUBLE_TIME_TOLERANCE = 5


def is_audio_active(samples):
    """Check whether the audio has sufficient energy."""
    rms = float(np.sqrt(np.mean(samples**2)))
    return rms >= MIN_RMS, rms


def estimate_tempo(samples):
    """Estimate the tempo of an audio window."""
    tempo, _ = librosa.beat.beat_track(
        y=samples,
        sr=SAMPLE_RATE,
        tightness=100,
        trim=False,
    )

    return float(np.asarray(tempo).reshape(-1)[0])


def is_half_double_time(bpm, previous_bpm):
    """Check whether two estimates may represent half/double time."""
    return (
        abs(bpm * 2 - previous_bpm) < HALF_DOUBLE_TIME_TOLERANCE
        or abs(bpm - previous_bpm * 2) < HALF_DOUBLE_TIME_TOLERANCE
    )


def update_tempo(bpm, tempo_history, candidate_bpm, candidate_count):
    """Confirm tempo changes and smooth accepted estimates."""
    if tempo_history:
        previous_bpm = float(np.median(tempo_history))

        if is_half_double_time(bpm, previous_bpm):
            message = (
                f"Possible half/double-time estimate: {bpm:.1f} BPM, "
                f"keeping {previous_bpm:.1f} BPM"
            )
            return message, candidate_bpm, candidate_count

        if abs(bpm - previous_bpm) > TEMPO_CHANGE_THRESHOLD:
            if (
                candidate_bpm is not None
                and abs(bpm - candidate_bpm) <= CANDIDATE_TOLERANCE
            ):
                candidate_count += 1
                candidate_bpm = (candidate_bpm + bpm) / 2
            else:
                candidate_bpm = bpm
                candidate_count = 1

            if candidate_count < CANDIDATE_REQUIRED:
                message = (
                    f"Possible new tempo: {bpm:.1f} BPM "
                    f"({candidate_count}/{CANDIDATE_REQUIRED})"
                )
                return message, candidate_bpm, candidate_count

            # Confirm the new tempo and discard the old history.
            tempo_history.clear()
            candidate_bpm = None
            candidate_count = 0
        else:
            candidate_bpm = None
            candidate_count = 0

    tempo_history.append(bpm)
    stable_bpm = float(np.median(tempo_history))

    message = f"Raw: {bpm:.1f} BPM | Smoothed: {stable_bpm:.1f} BPM"
    return message, candidate_bpm, candidate_count


def main():
    """Run the live tempo detector."""

    tempo_history = deque(maxlen=5)
    candidate_bpm = None
    candidate_count = 0

    last_update = time.monotonic()
    audio_buffer = AudioRingBuffer(SAMPLE_RATE * WINDOW_SECONDS)
    receiver = UDPAudioReceiver(UDP_PORT, ring_buffer=audio_buffer)

    print("Listening to ESP32 mic stream... Press Ctrl+C to stop.")

    try:
        while True:
            now = time.monotonic()
            available_seconds, samples = audio_buffer.snapshot(WINDOW_SECONDS)
            ready = available_seconds >= WINDOW_SECONDS
            time_to_update = now - last_update >= UPDATE_INTERVAL

            if ready and time_to_update:
                active, rms = is_audio_active(samples)

                if not active:
                    print(f"Quiet audio (RMS: {rms:.4f}), " "keeping last tempo")
                else:
                    bpm = estimate_tempo(samples)

                    # Acoustic music doesn't usually go above 160bpm
                    if bpm > 160:
                        bpm /= 2

                    message, candidate_bpm, candidate_count = update_tempo(
                        bpm,
                        tempo_history,
                        candidate_bpm,
                        candidate_count,
                    )
                    print(message)

                last_update = now

            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopped listening.")
    finally:
        receiver.stop()


if __name__ == "__main__":
    main()
