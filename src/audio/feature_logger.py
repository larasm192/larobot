
"""Live audio feature logger using the ESP32 UDP microphone stream."""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
from essentia.standard import TempoCNN

from .key_config import SAMPLE_RATE, UDP_PORT
from .udp_audio import AudioRingBuffer, UDPAudioReceiver


# Configuration
BUFFER_SECONDS = 12
FEATURE_WINDOW_SECONDS = 1
FEATURE_UPDATE_INTERVAL = 0.25
TEMPO_UPDATE_INTERVAL = 2
MIN_RMS = 0.005

OUTPUT_FILE = Path("audio_features.csv")

audio_buffer = AudioRingBuffer(SAMPLE_RATE * BUFFER_SECONDS)


def calculate_features(samples):
    """Calculate short-window acoustic features."""

    rms = float(np.sqrt(np.mean(samples**2)))

    if rms < MIN_RMS:
        return {
            "rms": rms,
            "onset_strength": 0.0,
            "spectral_centroid": 0.0,
            "active": False,
        }

    onset = librosa.onset.onset_strength(
        y=samples,
        sr=SAMPLE_RATE,
    )

    centroid = librosa.feature.spectral_centroid(
        y=samples,
        sr=SAMPLE_RATE,
    )

    return {
        "rms": rms,
        "onset_strength": float(np.mean(onset)),
        "spectral_centroid": float(np.mean(centroid)),
        "active": True,
    }


def estimate_tempo(samples, tempo_cnn):
    """Estimate tempo using Essentia TempoCNN."""

    # Essentia TempoCNN expects 11025 Hz audio.
    audio_11025 = librosa.resample(
        samples.astype(np.float32),
        orig_sr=SAMPLE_RATE,
        target_sr=11025,
    )

    global_bpm, local_bpm, local_probs = tempo_cnn(audio_11025)

    confidence = (
        float(np.mean(local_probs))
        if len(local_probs) > 0
        else 0.0
    )

    return float(global_bpm), confidence



def main():
    receiver = UDPAudioReceiver(
        UDP_PORT,
        ring_buffer=audio_buffer,
    )

    last_feature_update = 0.0
    last_tempo_update = 0.0
    latest_bpm = None
    confidence = None

    model_path = Path(__file__).resolve().parent / "deeptemp-k16-3.pb"

    tempo_cnn = TempoCNN(
        graphFilename=str(model_path)
    )

    print("Essentia TempoCNN loaded!")
    print("Starting live audio feature logger...")
    print(f"Expected sample rate: {SAMPLE_RATE} Hz")
    print(f"Saving data to: {OUTPUT_FILE.resolve()}")

    try:
        with OUTPUT_FILE.open("w", newline="") as csv_file:
            fieldnames = [
                "timestamp_utc",
                "monotonic_time",
                "rms",
                "onset_strength",
                "spectral_centroid",
                "bpm",
                "confidence",
                "active",
            ]

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )
            writer.writeheader()

            while True:
                now = time.monotonic()

                if now - last_feature_update < FEATURE_UPDATE_INTERVAL:
                    time.sleep(0.02)
                    continue

                available, short_audio = audio_buffer.snapshot(
                    FEATURE_WINDOW_SECONDS
                )

                if available < FEATURE_WINDOW_SECONDS:
                    time.sleep(0.02)
                    continue

                features = calculate_features(short_audio)

                if now - last_tempo_update >= TEMPO_UPDATE_INTERVAL:
                    available, long_audio = audio_buffer.snapshot(
                        BUFFER_SECONDS
                    )

                    if (
                        available >= BUFFER_SECONDS
                        and features["active"]
                    ):
                        latest_bpm, confidence = estimate_tempo(
                            long_audio,
                            tempo_cnn,
                        )

                    last_tempo_update = now

                timestamp = datetime.now(
                    timezone.utc
                ).isoformat()

                row = {
                    "timestamp_utc": timestamp,
                    "monotonic_time": now,
                    "rms": features["rms"],
                    "onset_strength": features["onset_strength"],
                    "spectral_centroid": features["spectral_centroid"],
                    "bpm": latest_bpm,
                    "confidence": confidence,
                    "active": features["active"],
                }

                writer.writerow(row)
                csv_file.flush()

                bpm_display = (
                    f"{latest_bpm:.1f}"
                    if latest_bpm is not None
                    else "Estimating"
                )

                confidence_display = (
                    f"{confidence:.3f}"
                    if confidence is not None
                    else "Estimating"
                )

                print(
                    f"RMS: {features['rms']:.4f} | "
                    f"Onset: {features['onset_strength']:.3f} | "
                    f"Centroid: {features['spectral_centroid']:.1f} Hz | "
                    f"BPM: {bpm_display} | "
                    f"Confidence: {confidence_display}"
                )

                last_feature_update = now

    except KeyboardInterrupt:
        print("\nStopping feature logger.")

    finally:
        receiver.stop()


if __name__ == "__main__":
    main()
