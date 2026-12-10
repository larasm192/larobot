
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

from .key_config import (
    BPM_HISTORY_SIZE,
    BPM_INACTIVITY_DELAY_SECONDS,
    MIN_RMS,
    SAMPLE_RATE,
    TEMPO_CHANGE_CONFIRMATION_COUNT,
    TEMPO_CHANGE_CANDIDATE_TOLERANCE,
    TEMPO_CHANGE_THRESHOLD,
    TEMPO_UPDATE_INTERVAL,
    TEMPO_WINDOW_SECONDS,
    UDP_PORT,
)
from .udp_audio import AudioRingBuffer, UDPAudioReceiver

from .emotion_decider import (
    EmotionDecider,
    load_emotion_classifier,
)

from ..integration.sensor_manager import SensorManager


_LOGGER = logging.getLogger(__name__)

# Configuration
BUFFER_SECONDS = TEMPO_WINDOW_SECONDS
AUDIO_BUFFER_SECONDS = 30
TRANSCRIPTION_WINDOW_SECONDS = 20
TRANSCRIPTION_INTERVAL_SECONDS = 15
FEATURE_WINDOW_SECONDS = 1
FEATURE_UPDATE_INTERVAL = 0.25
HALF_DOUBLE_TIME_TOLERANCE = 5.0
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
            "active": False,
        }

    return {
        "rms": rms,
        "active": True,
    }


def estimate_tempo(samples, tempo_cnn):
    """Estimate tempo using Essentia TempoCNN."""

    if samples is None:
        return None, None

    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0 or not np.isfinite(samples).all():
        return None, None

    # Essentia TempoCNN expects 11025 Hz audio.
    audio_11025 = librosa.resample(
        samples,
        orig_sr=SAMPLE_RATE,
        target_sr=11025,
    )

    global_bpm, local_bpm, local_probs = tempo_cnn(audio_11025)

    global_bpm = float(global_bpm)
    if not np.isfinite(global_bpm) or global_bpm <= 0:
        return None, None

    local_probs = np.asarray(local_probs).reshape(-1)
    finite_probs = local_probs[np.isfinite(local_probs)]
    confidence = (
        float(np.mean(finite_probs))
        if finite_probs.size > 0
        else 0.0
    )

    return global_bpm, confidence


class BpmTracker:
    """Rolling median with conservative confirmation of tempo changes.

    The median stabilizes small fluctuations. A change is provisional until
    three estimates differ from the accepted tempo and remain within the
    configurable candidate tolerance. This delays a genuine change briefly,
    but avoids promoting isolated outliers. Half/double-time alternatives are
    ignored rather than treated as genuine tempo changes.
    """

    def __init__(
        self,
        history_size=BPM_HISTORY_SIZE,
        change_threshold=TEMPO_CHANGE_THRESHOLD,
        confirmation_count=TEMPO_CHANGE_CONFIRMATION_COUNT,
        candidate_tolerance=TEMPO_CHANGE_CANDIDATE_TOLERANCE,
    ):
        self.history_size = max(1, int(history_size))
        self.change_threshold = float(change_threshold)
        self.confirmation_count = max(1, int(confirmation_count))
        self.candidate_tolerance = float(candidate_tolerance)
        self.history = deque(maxlen=self.history_size)
        self.accepted_bpm = None
        self.raw_bpm = None
        self.confidence = None
        self.candidate_bpm = None
        self.candidate_count = 0

    @staticmethod
    def _valid_bpm(value):
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
            and float(value) > 0
        )

    @staticmethod
    def _valid_confidence(value):
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
        )

    def _is_half_double_time(self, bpm):
        if self.accepted_bpm is None:
            return False

        return (
            abs(bpm * 2 - self.accepted_bpm)
            < HALF_DOUBLE_TIME_TOLERANCE
            or abs(bpm - self.accepted_bpm * 2)
            < HALF_DOUBLE_TIME_TOLERANCE
        )

    def update(self, raw_bpm, confidence=None):
        """Return (raw BPM, accepted BPM, model confidence) for one estimate."""

        if not self._valid_bpm(raw_bpm):
            self.raw_bpm = None
            self.confidence = None
            return self.raw_bpm, self.accepted_bpm, self.confidence

        raw_bpm = float(raw_bpm)
        if self._valid_confidence(confidence):
            confidence = float(confidence)
        else:
            confidence = None

        self.raw_bpm = raw_bpm
        self.confidence = confidence

        if self._is_half_double_time(raw_bpm):
            return self.raw_bpm, self.accepted_bpm, self.confidence

        self.history.append(raw_bpm)

        if self.accepted_bpm is None:
            self.accepted_bpm = float(np.median(np.asarray(self.history)))
            return self.raw_bpm, self.accepted_bpm, self.confidence

        median_bpm = float(np.median(np.asarray(self.history)))
        if abs(raw_bpm - self.accepted_bpm) < self.change_threshold:
            self.candidate_bpm = None
            self.candidate_count = 0
            self.accepted_bpm = median_bpm
            return self.raw_bpm, self.accepted_bpm, self.confidence

        if (
            self.candidate_bpm is not None
            and abs(raw_bpm - self.candidate_bpm)
            <= self.candidate_tolerance
        ):
            self.candidate_count += 1
            self.candidate_bpm = (
                self.candidate_bpm + raw_bpm
            ) / 2.0
        else:
            self.candidate_bpm = raw_bpm
            self.candidate_count = 1

        if self.candidate_count >= self.confirmation_count:
            self.accepted_bpm = float(self.candidate_bpm)
            self.candidate_bpm = None
            self.candidate_count = 0

        return self.raw_bpm, self.accepted_bpm, self.confidence

    def reset(self):
        self.history.clear()
        self.accepted_bpm = None
        self.raw_bpm = None
        self.confidence = None
        self.candidate_bpm = None
        self.candidate_count = 0


def should_estimate_tempo(
    now,
    last_tempo_update,
    update_interval,
    available_seconds,
    window_seconds,
    active,
    servo_active=False,
    servo_resume_at=None,
):
    """Return whether a complete, active window is ready for inference."""

    return (
        active is True
        and not servo_active
        and (servo_resume_at is None or now >= servo_resume_at)
        and available_seconds >= window_seconds
        and now - last_tempo_update >= update_interval
    )


def normalise_text(text):
    """Normalise text to help identify repeated transcription segments."""

    return re.sub(
        r"[^a-z0-9 ]",
        "",
        text.lower(),
    ).strip()


def _normalised_audio_rms(samples):
    """Return RMS for audio samples already normalised to [-1.0, 1.0]."""

    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _skip_low_rms_segment(rms, start_sample, end_sample):
    """Log and reject transcription windows below the active-audio threshold."""

    if rms >= MIN_RMS:
        return False

    _LOGGER.info(
        "Skipping Whisper transcription: RMS %.4f below minimum %.4f "
        "(%.1f-%.1fs); reason: below minimum RMS threshold",
        rms,
        MIN_RMS,
        start_sample / SAMPLE_RATE,
        end_sample / SAMPLE_RATE,
    )
    return True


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

            input_rms = _normalised_audio_rms(audio)

            if not np.isfinite(input_rms):
                _LOGGER.warning(
                    "Whisper input RMS is non-finite; skipping"
                )
                stop_event.wait(0.25)
                continue

            if _skip_low_rms_segment(
                input_rms,
                start_sample,
                end_sample,
            ):
                stop_event.wait(0.25)
                continue

            # Normalise audio for Whisper.
            TARGET_RMS = 0.05
            MAX_GAIN = 8.0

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

            queued_audio_rms = _normalised_audio_rms(audio)
            if not np.isfinite(queued_audio_rms):
                _LOGGER.warning(
                    "Whisper input RMS is non-finite before submission; "
                    "skipping"
                )
                stop_event.wait(0.25)
                continue

            if _skip_low_rms_segment(
                queued_audio_rms,
                start_sample,
                end_sample,
            ):
                stop_event.wait(0.25)
                continue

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


def main(
    sensor_manager=None,
    stop_event=None,
    tempo_window_seconds=TEMPO_WINDOW_SECONDS,
    tempo_update_interval=TEMPO_UPDATE_INTERVAL,
    inactivity_delay_seconds=BPM_INACTIVITY_DELAY_SECONDS,
    bpm_tracker=None,
):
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
    last_tempo_update = -tempo_update_interval
    latest_bpm = None
    raw_bpm = None
    confidence = None
    inactive_since = None
    bpm_inactive = False
    rms_was_zero = False
    servo_was_active = False
    servo_resume_at = None
    if bpm_tracker is None:
        bpm_tracker = BpmTracker()

    model_path = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "deeptemp-k16-3.pb"
    )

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
            servo_active = sensor_manager.servo_active
            if servo_active and not servo_was_active:
                latest_bpm = None
                raw_bpm = None
                confidence = None
                bpm_tracker.reset()
                tempo_measurements_changed = True
                servo_resume_at = None
            elif servo_was_active and not servo_active:
                servo_resume_at = now + tempo_window_seconds
            servo_was_active = servo_active

            if features["active"]:
                inactive_since = None
                bpm_inactive = False
            else:
                if inactive_since is None:
                    inactive_since = now

                if now - inactive_since >= inactivity_delay_seconds:
                    if not bpm_inactive:
                        latest_bpm = None
                        raw_bpm = None
                        confidence = None
                        bpm_tracker.reset()
                        tempo_measurements_changed = True
                    bpm_inactive = True

            available, long_audio = audio_buffer.snapshot(
                tempo_window_seconds
            )
            if should_estimate_tempo(
                now,
                last_tempo_update,
                tempo_update_interval,
                available,
                tempo_window_seconds,
                features["active"],
                servo_active=servo_active,
                servo_resume_at=servo_resume_at,
            ):
                raw_prediction, model_confidence = estimate_tempo(
                    long_audio,
                    tempo_cnn,
                )
                raw_bpm, latest_bpm, confidence = bpm_tracker.update(
                    raw_prediction,
                    model_confidence,
                )
                if raw_prediction is not None:
                    tempo_measurements_changed = True

                last_tempo_update = now

            audio_measurements = {
                "rms": features["rms"],
                "active": features["active"],
            }
            if tempo_measurements_changed:
                audio_measurements.update(
                    bpm=latest_bpm,
                    raw_bpm=raw_bpm,
                    bpm_confidence=confidence,
                )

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
