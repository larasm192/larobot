"""Energy Detector (for Robot Emotion + Clapping)"""

import sounddevice as sd
import numpy as np

THRESHOLD = 0.01  # Threshold for detecting significant energy


def audio_callback(indata, _frames, _time_info, _status):
    """Callback function for audio input stream."""
    rms = np.sqrt(np.mean(indata**2))
    print(f"RMS Energy: {rms:.6f}")
    if rms > THRESHOLD:  # Threshold for detecting significant energy
        print("Significant energy detected!")


if __name__ == "__main__":
    SAMPLE_RATE = 44100  # Sample rate in Hz
    BLOCK_SIZE = 1024  # Block size for audio processing

    with sd.InputStream(
        callback=audio_callback,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
    ):
        print("Recording audio...")
        sd.sleep(10000)
        print("Recording finished.")
