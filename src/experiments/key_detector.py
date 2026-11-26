"""Live key detection entry point."""

import time

import numpy as np

from ..audio.key_config import (
    ANALYSIS_SECONDS,
    MIN_AUDIO_SECONDS,
    SAMPLE_RATE,
    SILENCE_RESET_TICKS,
    SILENCE_THRESHOLD,
    UDP_PORT,
    UPDATE_INTERVAL,
)
from .tonal_analysis import (
    TonalState,
    determine_key_and_mode,
    extract_tonal_features,
    preprocess_audio,
    state,
)
from ..audio.udp_audio import AudioRingBuffer, UDPAudioReceiver


MAX_SAMPLES = SAMPLE_RATE * ANALYSIS_SECONDS
audio_buffer = AudioRingBuffer(MAX_SAMPLES)


def audio_callback(chunk):
    """Compatibility callback for callers that write one float32 PCM chunk."""
    audio_buffer.write(chunk)


def live_key_detector():
    receiver = UDPAudioReceiver(UDP_PORT, ring_buffer=audio_buffer)

    print("Listening to ESP32 mic stream... Start playing!")
    try:
        while True:
            time.sleep(UPDATE_INTERVAL)

            available_seconds, raw_audio = audio_buffer.snapshot(ANALYSIS_SECONDS)
            if available_seconds < MIN_AUDIO_SECONDS:
                print(
                    "Gathering musical context... "
                    f"({available_seconds:.1f}s/{MIN_AUDIO_SECONDS}s)"
                )
                continue

            clean_audio = preprocess_audio(raw_audio)
            overall_rms = float(np.sqrt(np.mean(clean_audio**2)))

            if overall_rms < SILENCE_THRESHOLD:
                state.silence_ticks += 1
                if (
                    state.silence_ticks >= SILENCE_RESET_TICKS
                    and state.lt_chroma is not None
                ):
                    print(
                        "Song ended (silence detected) — "
                        "resetting tonal memory for next song."
                    )
                    state.reset()
                    audio_buffer.reset()
                else:
                    print(
                        f"Overall RMS: {overall_rms:.4f} | "
                        "Waiting for music..."
                    )
                continue

            state.silence_ticks = 0
            window_chroma, window_bass, window_triads = extract_tonal_features(
                clean_audio,
                SAMPLE_RATE,
            )
            if window_chroma is None:
                print("Waiting for sustained harmonic notes...")
                continue

            best_key, overall_mode, score, margin = determine_key_and_mode(
                window_chroma,
                window_bass,
                window_triads,
            )
            print(
                f"RMS: {overall_rms:.4f} | Mode: {overall_mode:5s} | "
                f"Key: {best_key:9s} "
                f"(Score: {score:.2f}, Margin: {margin:+.2f})"
            )
    finally:
        receiver.stop()


if __name__ == "__main__":
    try:
        live_key_detector()
    except KeyboardInterrupt:
        print("\nStopped listening.")
