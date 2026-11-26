
"""Live audio feature logger using the ESP32 UDP microphone stream."""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
from essentia.standard import TempoCNN

import threading
import re
from collections import deque
import queue

from faster_whisper import WhisperModel

from .key_config import SAMPLE_RATE, UDP_PORT
from .udp_audio import AudioRingBuffer, UDPAudioReceiver

from .emotion_decider import (
    EmotionDecider,
    load_emotion_classifier,
)

from ..integration.sensor_manager import SensorManager


# Configuration
BUFFER_SECONDS = 12
AUDIO_BUFFER_SECONDS = 30
TRANSCRIPTION_WINDOW_SECONDS = 20
TRANSCRIPTION_INTERVAL_SECONDS = 15
FEATURE_WINDOW_SECONDS = 1
FEATURE_UPDATE_INTERVAL = 0.25
TEMPO_UPDATE_INTERVAL = 2
MIN_RMS = 0.0015
BPM_INACTIVITY_DELAY_SECONDS = 1.5

OUTPUT_FILE = Path("audio_features.csv")

audio_buffer = AudioRingBuffer(
    SAMPLE_RATE * AUDIO_BUFFER_SECONDS
)

lyrics_queue = queue.Queue()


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


def normalise_text(text):
    """Normalise text to help identify repeated transcription segments."""

    return re.sub(
        r"[^a-z0-9 ]",
        "",
        text.lower(),
    ).strip()


def transcription_worker(
    audio_buffer,
    whisper_model,
    stop_event,
    lyrics_queue,
    sensor_manager,
):
    """Continuously transcribe overlapping chunks from the shared buffer."""

    last_window_end_sample = 0
    last_emitted_end_sample = 0

    recent_text = deque(maxlen=20)
    interval_samples = TRANSCRIPTION_INTERVAL_SECONDS * SAMPLE_RATE

    print("Whisper transcription worker started!")

    while not stop_event.is_set():

        available, audio, start_sample = (
            audio_buffer.snapshot_with_position(
                TRANSCRIPTION_WINDOW_SECONDS
            )
        )

        end_sample = start_sample + len(audio)

        # Wait until the first complete window is available.
        if available < TRANSCRIPTION_WINDOW_SECONDS:
            stop_event.wait(0.25)
            continue

        # Only process a new window after the required stream interval.
        if (
            last_window_end_sample != 0
            and end_sample - last_window_end_sample < interval_samples
        ):
            stop_event.wait(0.25)
            continue

        last_window_end_sample = end_sample

        print("\n[Whisper] Transcribing audio...")

        try:
            # Validate incoming audio.
            audio = np.asarray(audio, dtype=np.float32)

            if not np.isfinite(audio).all():
                print("[Whisper] Invalid audio samples detected. Skipping.")
                stop_event.wait(0.25)
                continue

            input_rms = float(np.sqrt(np.mean(audio ** 2)))
            peak = float(np.max(np.abs(audio)))

            print(
                f"[Whisper] Input RMS: {input_rms:.5f} | "
                f"Peak: {peak:.5f}"
            )

            # Normalise audio for Whisper.
            TARGET_RMS = 0.05
            MAX_GAIN = 8.0
            MIN_INPUT_RMS = 0.0005

            if input_rms < MIN_INPUT_RMS:
                print("[Whisper] Audio too quiet. Skipping.")
                stop_event.wait(0.25)
                continue

            gain = min(TARGET_RMS / input_rms, MAX_GAIN)

            audio_for_whisper = audio * gain

            # Prevent clipping.
            audio_for_whisper = np.clip(
                audio_for_whisper,
                -1.0,
                1.0,
            )

            audio_for_whisper = np.ascontiguousarray(
                audio_for_whisper,
                dtype=np.float32,
            )

            normalised_rms = float(
                np.sqrt(np.mean(audio_for_whisper ** 2))
            )

            print(
                f"[Whisper] Normalised RMS: {normalised_rms:.5f} | "
                f"Gain: {gain:.2f}x"
            )

            print(
                f"[Whisper] RMS: {input_rms:.5f} | "
                f"Gain: {gain:.2f}x"
            )

            print(
                f"[Whisper Debug] Shape: {audio_for_whisper.shape} | "
                f"Dtype: {audio_for_whisper.dtype} | "
                f"Min: {audio_for_whisper.min():.5f} | "
                f"Max: {audio_for_whisper.max():.5f} | "
                f"Finite: {np.isfinite(audio_for_whisper).all()}"
            )

            segments, info = whisper_model.transcribe(
                audio_for_whisper,
                language="en",
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=False,
            )

            # faster-whisper generates segments lazily.
            segments = list(segments)

            for segment in segments:
                absolute_start = (
                    start_sample / SAMPLE_RATE
                    + segment.start
                )

                absolute_end = (
                    start_sample / SAMPLE_RATE
                    + segment.end
                )

                end_sample_absolute = int(
                    absolute_end * SAMPLE_RATE
                )

                text = segment.text.strip()
                normalised = normalise_text(text)

                if not normalised:
                    continue

                # Skip segments already covered by an earlier window.
                if end_sample_absolute <= last_emitted_end_sample:
                    continue

                # Additional protection against repeated text.
                if normalised in recent_text:
                    continue

                recent_text.append(normalised)
                last_emitted_end_sample = end_sample_absolute

                lyric_segment = {
                    "start": absolute_start,
                    "end": absolute_end,
                    "text": text,
                }

                lyrics_queue.put(lyric_segment)

                # Publish the latest recognised lyrics.
                sensor_manager.update_audio(
                    lyrics=text,
                )

                print(
                    f"[Lyrics {absolute_start:.1f}s - "
                    f"{absolute_end:.1f}s] {text}"
                )

                print(
                    f"[Whisper Debug] {segment.text.strip()} | "
                    f"No speech: {segment.no_speech_prob:.3f} | "
                    f"Log prob: {segment.avg_logprob:.3f} | "
                    f"Compression: {segment.compression_ratio:.3f}"
                )

        except Exception as error:
            print(f"[Whisper] Transcription error: {error}")

    print("Whisper transcription worker stopped.")


def emotion_worker(
    lyrics_queue,
    emotion_decider,
    stop_event,
    sensor_manager,
):
    """Process incoming lyrics and publish their emotional content."""

    print("Emotion worker started!")

    while not stop_event.is_set():

        try:
            segment = lyrics_queue.get(timeout=0.25)

        except queue.Empty:
            continue

        try:
            classification = emotion_decider.add_segment(segment)

            # Publish only when a new emotion window is classified.
            if classification is not None:
                sensor_manager.update_audio(
                    lyric_emotion=classification["label"],
                    lyric_emotion_confidence=classification["score"],
                )

        except Exception as error:
            print(f"[Emotion] Analysis error: {error}")

        finally:
            lyrics_queue.task_done()

    print("Emotion worker stopped.")


def main(sensor_manager=None, stop_event=None):
    """Run audio sensing, optionally using shared sensor state and shutdown."""

    # Create these only when running this module independently.
    if sensor_manager is None:
        sensor_manager = SensorManager()
    if stop_event is None:
        stop_event = threading.Event()

    receiver = UDPAudioReceiver(
        UDP_PORT,
        ring_buffer=audio_buffer,
    )

    last_feature_update = 0.0
    last_tempo_update = 0.0
    latest_bpm = None
    confidence = None
    inactive_since = None
    bpm_inactive = False

    model_path = Path(__file__).resolve().parent / "deeptemp-k16-3.pb"

    tempo_cnn = TempoCNN(
        graphFilename=str(model_path)
    )

    print("Loading Whisper model...")

    whisper_model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8",
    )

    print("Whisper loaded!")

    emotion_classifier = load_emotion_classifier()
    emotion_decider = EmotionDecider(emotion_classifier)

    transcription_thread = threading.Thread(
        target=transcription_worker,
        args=(
            audio_buffer,
            whisper_model,
            stop_event,
            lyrics_queue,
            sensor_manager,
        ),
        daemon=True,
    )

    emotion_thread = threading.Thread(
        target=emotion_worker,
        args=(
            lyrics_queue,
            emotion_decider,
            stop_event,
            sensor_manager,
        ),
        daemon=True,
    )

    transcription_thread.start()
    emotion_thread.start()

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

            while not stop_event.is_set():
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

                # Keep the last BPM briefly during short pauses, but clear it
                # once the audio has been inactive for long enough.
                if features["active"]:
                    inactive_since = None
                    bpm_inactive = False
                else:
                    if inactive_since is None:
                        inactive_since = now

                    if now - inactive_since >= BPM_INACTIVITY_DELAY_SECONDS:
                        latest_bpm = None
                        confidence = 0.0
                        bpm_inactive = True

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

                # Publish the latest acoustic features.
                sensor_manager.update_audio(
                    rms=features["rms"],
                    onset_strength=features["onset_strength"],
                    spectral_centroid=features["spectral_centroid"],
                    bpm=latest_bpm,
                    bpm_confidence=confidence,
                    active=features["active"],
                )

                writer.writerow(row)
                csv_file.flush()

                bpm_display = (
                    "Inactive"
                    if bpm_inactive
                    else (
                        f"{latest_bpm:.1f}"
                        if latest_bpm is not None
                        else "Estimating"
                    )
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
        stop_event.set()

        transcription_thread.join(timeout=5)
        emotion_thread.join(timeout=5)

        receiver.stop()


if __name__ == "__main__":
    main()
