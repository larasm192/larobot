
"""Live audio sensing using the ESP32 UDP microphone stream."""

import logging
import time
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


_LOGGER = logging.getLogger(__name__)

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
KNOWN_HALLUCINATIONS = {"thank you for watching", "see you in the next video", "thank you very much for your time, and i'll see you in the next video"}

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


def is_known_hallucination(text):
    """Return whether text matches a known non-speech Whisper hallucination."""

    return normalise_text(text) in KNOWN_HALLUCINATIONS


def _log_rms_state(rms, was_zero):
    """Log transitions into and out of exact-zero RMS."""

    is_zero = rms == 0.0
    if is_zero and not was_zero:
        _LOGGER.warning("Audio RMS is exactly 0.0; input is silent")
    elif was_zero and not is_zero:
        _LOGGER.info("Audio RMS is no longer 0.0")

    return is_zero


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

    _LOGGER.info("Whisper transcription worker started")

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

        try:
            # Validate incoming audio.
            audio = np.asarray(audio, dtype=np.float32)

            if not np.isfinite(audio).all():
                _LOGGER.warning(
                    "Whisper input contains non-finite samples; skipping"
                )
                stop_event.wait(0.25)
                continue

            input_rms = float(
                np.sqrt(np.mean(np.square(audio, dtype=np.float64)))
            )

            # Normalise audio for Whisper.
            TARGET_RMS = 0.05
            MAX_GAIN = 8.0
            MIN_INPUT_RMS = 0.0005

            if input_rms < MIN_INPUT_RMS:
                _LOGGER.debug("Whisper input is too quiet; skipping")
                stop_event.wait(0.25)
                continue

            if not np.isfinite(input_rms):
                _LOGGER.warning(
                    "Whisper input RMS is non-finite; skipping"
                )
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

                if is_known_hallucination(text):
                    _LOGGER.debug(
                        "Ignoring known Whisper hallucination: %s",
                        text,
                    )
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

                _LOGGER.info(
                    "Transcription %.1f-%.1fs: %s",
                    absolute_start,
                    absolute_end,
                    text,
                )

        except Exception as error:
            _LOGGER.exception("Whisper transcription error: %s", error)

    _LOGGER.info("Whisper transcription worker stopped")


def emotion_worker(
    lyrics_queue,
    emotion_decider,
    stop_event,
    sensor_manager,
):
    """Process incoming lyrics and publish their emotional content."""

    _LOGGER.info("Emotion worker started")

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
            _LOGGER.exception("Emotion analysis error: %s", error)

        finally:
            lyrics_queue.task_done()

    _LOGGER.info("Emotion worker stopped")


def main(sensor_manager=None, stop_event=None, on_bpm_update=None):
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
    rms_was_zero = False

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
    tempo_measurements_changed = False

    try:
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
            rms_was_zero = _log_rms_state(
                features["rms"],
                rms_was_zero,
            )

            if features["active"]:
                inactive_since = None
                bpm_inactive = False
            else:
                if inactive_since is None:
                    inactive_since = now

                if now - inactive_since >= BPM_INACTIVITY_DELAY_SECONDS:
                    if not bpm_inactive:
                        latest_bpm = None
                        confidence = None
                        tempo_measurements_changed = True
                    bpm_inactive = True

            if now - last_tempo_update >= TEMPO_UPDATE_INTERVAL:
                available, long_audio = audio_buffer.snapshot(
                    BUFFER_SECONDS
                )

                if available >= BUFFER_SECONDS and features["active"]:
                    latest_bpm, confidence = estimate_tempo(
                        long_audio,
                        tempo_cnn,
                    )
                    tempo_measurements_changed = True

                last_tempo_update = now

            audio_measurements = {
                "rms": features["rms"],
                "onset_strength": features["onset_strength"],
                "spectral_centroid": features["spectral_centroid"],
                "active": features["active"],
            }
            if tempo_measurements_changed:
                audio_measurements.update(
                    bpm=latest_bpm,
                    bpm_confidence=confidence,
                )

                if on_bpm_update is not None:
                    on_bpm_update(latest_bpm)

                tempo_measurements_changed = False

            sensor_manager.update_audio(**audio_measurements)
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
