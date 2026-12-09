"""Record audio from Larobot's INMP441 microphone via UDP."""

import time
import wave
import numpy as np

from ..audio.key_config import SAMPLE_RATE, UDP_PORT
from ..audio.udp_audio import AudioRingBuffer, UDPAudioReceiver


def save_wav(samples, filename):
    """Save normalised float samples as mono 16-bit PCM WAV."""

    samples = np.asarray(samples, dtype=np.float32)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype("<i2")

    with wave.open(filename, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def main():
    duration = 60
    filename = "inmp441_recording.wav"

    audio_buffer = AudioRingBuffer(SAMPLE_RATE * duration)
    receiver = UDPAudioReceiver(
        UDP_PORT,
        ring_buffer=audio_buffer,
    )

    try:
        print(f"Waiting for microphone audio...")
        print(f"Recording will capture {duration} seconds.")

        while True:
            available, _ = audio_buffer.snapshot(duration)

            if available >= duration:
                break

            time.sleep(0.1)

        _, samples = audio_buffer.snapshot(duration)

        save_wav(samples, filename)

        print(f"Recording saved: {filename}")

    except KeyboardInterrupt:
        print("Recording cancelled.")

    finally:
        receiver.stop()


if __name__ == "__main__":
    main()
