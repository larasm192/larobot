"""Tempo Detector (for Robot Emotion + Dance)"""

import time
from collections import deque

import librosa
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 22050
BLOCK_SIZE = 1024
WINDOW_SECONDS = 12
UPDATE_INTERVAL = 2
MIN_RMS = 0.001

CANDIDATE_BPM = None
CANDIDATE_COUNT = 0
CANDIDATE_REQUIRED = 3
CANDIDATE_TOLERANCE = 5

TEMPO_CHANGE_THRESHOLD = 20

audio_buffer = deque(maxlen=SAMPLE_RATE * WINDOW_SECONDS)
tempo_history = deque(maxlen=5)


def audio_callback(indata, _frames, _time_info, status):
    """Callback function for audio input stream."""
    if status:
        print(status)

    # Keep the most recent audio samples.
    audio_buffer.extend(indata[:, 0])


def main():
    """Main function to run the audio tempo detector."""
    candidate_bpm = None
    candidate_count = 0

    last_update = time.monotonic()

    print("Listening for music... Press Ctrl+C to stop.")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            callback=audio_callback,
        ):
            while True:
                now = time.monotonic()

                if (
                    len(audio_buffer) == audio_buffer.maxlen
                    and now - last_update >= UPDATE_INTERVAL
                ):
                    # Copy the recent audio before analysing it.
                    samples = np.array(audio_buffer, dtype=np.float32)

                    # Check audio energy above threshold
                    rms = np.sqrt(np.mean(samples**2))

                    if rms < MIN_RMS:
                        print(f"Quiet audio (RMS: {rms:.4f}), " "keeping last tempo")
                        last_update = now
                        sd.sleep(50)
                        continue

                    # Estimate tempo.
                    tempo, _ = librosa.beat.beat_track(
                        y=samples,
                        sr=SAMPLE_RATE,
                        tightness=100,
                        trim=False,
                    )

                    bpm = float(np.asarray(tempo).reshape(-1)[0])

                    # Acoustic music is often not faster than 160 BPM
                    # so we can halve the estimate if it's above that
                    if bpm > 160:
                        bpm /= 2

                    # Check significant tempo changes
                    if tempo_history:
                        previous_bpm = float(np.median(tempo_history))

                        # Detect likely half-time or double-time interpretations
                        if (
                            abs(bpm * 2 - previous_bpm) < 5
                            or abs(bpm - previous_bpm * 2) < 5
                        ):
                            print(
                                f"Possible half/double-time estimate: {bpm:.1f} BPM, "
                                f"keeping {previous_bpm:.1f} BPM"
                            )
                            last_update = now
                            continue

                        if abs(bpm - previous_bpm) > TEMPO_CHANGE_THRESHOLD:
                            # See whether this is a consistent new tempo.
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
                                print(
                                    f"Possible new tempo: {bpm:.1f} BPM "
                                    f"({candidate_count}/"
                                    f"{CANDIDATE_REQUIRED})"
                                )
                                last_update = now
                                sd.sleep(50)
                                continue

                            # Confirm the new tempo and discard old history
                            tempo_history.clear()
                            candidate_bpm = None
                            candidate_count = 0

                        else:
                            # Estimate agrees with the current tempo
                            candidate_bpm = None
                            candidate_count = 0

                    # Smooth accepted estimates
                    tempo_history.append(bpm)
                    stable_bpm = float(np.median(tempo_history))

                    print(f"Raw: {bpm:.1f} BPM | " f"Smoothed: {stable_bpm:.1f} BPM")

                    last_update = now

                sd.sleep(50)

    except KeyboardInterrupt:
        print("\nStopped listening.")


if __name__ == "__main__":
    main()
