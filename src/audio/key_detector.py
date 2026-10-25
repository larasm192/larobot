"""Detect the first stable chord for GROOVE's initial mood estimate."""

import time
from collections import deque

import essentia.standard as es
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 22050
BLOCK_SIZE = 1024
WINDOW_SECONDS = 15
FRAME_SIZE = 4096
HOP_SIZE = 2048
MIN_RMS = 0.001
MIN_STABLE_FRAMES = 3

audio_buffer = deque(maxlen=SAMPLE_RATE * WINDOW_SECONDS)

windowing = es.Windowing(type="blackmanharris62")
spectrum = es.Spectrum()
spectral_peaks = es.SpectralPeaks(
    sampleRate=SAMPLE_RATE,
    maxPeaks=100,
)
hpcp = es.HPCP(
    sampleRate=SAMPLE_RATE,
    size=12,
    referenceFrequency=440,
)
chord_detector = es.ChordsDetection()


def audio_callback(indata, _frames, _time_info, status):
    """Collect microphone samples."""
    if status:
        print(status)

    audio_buffer.extend(indata[:, 0])


def detect_chords(samples):
    """Detect chords across the captured audio."""
    chroma_frames = []

    for frame in es.FrameGenerator(
        samples,
        frameSize=FRAME_SIZE,
        hopSize=HOP_SIZE,
        startFromZero=True,
    ):
        if len(frame) != FRAME_SIZE:
            continue

        spectrum_values = spectrum(windowing(frame))
        frequencies, magnitudes = spectral_peaks(spectrum_values)
        chroma_frames.append(hpcp(frequencies, magnitudes))

    if not chroma_frames:
        return [], []

    hpcp_matrix = np.asarray(chroma_frames, dtype=np.float32)
    chords, strengths = chord_detector(hpcp_matrix)

    return list(chords), list(strengths)


def classify_chord(chord):
    """Return major, minor, or None."""
    if not chord:
        return None

    chord = str(chord).strip()
    label = chord.lower()

    if label in ("n", "none", "no chord", ""):
        return None

    # Minor labels such as Bm, F#m, Ebm, or B:min
    if label.endswith("m") or ":min" in label:
        return "minor"

    # Major labels such as C:maj
    if ":maj" in label:
        return "major"

    # Bare chord roots are major in Essentia's usual output.
    if chord in {
        "C",
        "C#",
        "Db",
        "D",
        "D#",
        "Eb",
        "E",
        "F",
        "F#",
        "Gb",
        "G",
        "G#",
        "Ab",
        "A",
        "A#",
        "Bb",
        "B",
    }:
        return "major"

    return None


def find_first_stable_chord(chords, strengths):
    """Find the earliest chord repeated across consecutive estimates."""
    run_chord = None
    run_length = 0
    run_strengths = []

    for chord, strength in zip(chords, strengths):
        quality = classify_chord(chord)

        if quality is None:
            run_chord = None
            run_length = 0
            run_strengths = []
            continue

        if chord == run_chord:
            run_length += 1
            run_strengths.append(float(strength))
        else:
            run_chord = chord
            run_length = 1
            run_strengths = [float(strength)]

        if run_length >= MIN_STABLE_FRAMES:
            average_strength = sum(run_strengths) / len(run_strengths)

            return {
                "chord": chord,
                "quality": quality,
                "stable_frames": run_length,
                "average_strength": average_strength,
            }

    return None


def main():
    """Listen once, then report the first stable chord."""
    print("GROOVE is listening... 🎧")
    print(f"Collecting {WINDOW_SECONDS} seconds of music.")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            callback=audio_callback,
        ):
            while len(audio_buffer) < audio_buffer.maxlen:
                sd.sleep(50)

        samples = np.asarray(audio_buffer, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples**2)))

        if rms < MIN_RMS:
            print("Not enough audio detected. Try again with louder music.")
            return

        print("Analysing the opening harmony...")

        chords, strengths = detect_chords(samples)

        print("Detected chords:", chords)

        result = find_first_stable_chord(chords, strengths)

        if result is None:
            print("Opening chord: undetermined")
            print("Try another listening window or clearer music.")
            return

        print(f"First stable chord: {result['chord']}")
        print(f"Chord quality: {result['quality']}")
        print(f"Average detection strength: {result['average_strength']:.3f}")
        print("GROOVE has finished listening.")

    except KeyboardInterrupt:
        print("\nStopped listening.")


if __name__ == "__main__":
    main()
