import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from ..audio.key_config import SAMPLE_RATE, SILENCE_THRESHOLD


MAJOR_TEMPLATE = np.array(
    [1.00, 0.00, 0.42, 0.00, 0.53, 0.37, 0.00, 0.77, 0.00, 0.38, 0.21, 0.30],
    dtype=np.float32,
)
MINOR_AEOLIAN_TEMPLATE = np.array(
    [1.00, 0.00, 0.36, 0.42, 0.00, 0.38, 0.00, 0.74, 0.32, 0.00, 0.44, 0.16],
    dtype=np.float32,
)
MINOR_HARMONIC_TEMPLATE = np.array(
    [1.00, 0.00, 0.36, 0.42, 0.00, 0.38, 0.00, 0.74, 0.32, 0.00, 0.20, 0.38],
    dtype=np.float32,
)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

HP_SOS = butter(2, 35.0, btype="highpass", fs=SAMPLE_RATE, output="sos")


def _zscore(values):
    return (values - np.mean(values)) / (np.std(values) + 1e-8)


MAJOR_NORM = _zscore(MAJOR_TEMPLATE)
MINOR_AEO_NORM = _zscore(MINOR_AEOLIAN_TEMPLATE)
MINOR_HARM_NORM = _zscore(MINOR_HARMONIC_TEMPLATE)


class TonalState:
    """Holds long-term harmonic memory, opening anchor, and hysteresis lock."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.lt_chroma = None
        self.lt_bass = None
        self.lt_triads = None
        self.smoothed_scores = np.zeros(24, dtype=np.float32)
        self.anchor_scores = None
        self.updates_count = 0
        self.locked_idx = None
        self.challenger_idx = None
        self.challenger_streak = 0
        self.silence_ticks = 0


state = TonalState()


def preprocess_audio(y):
    """Remove DC offset and sub-35 Hz MEMS microphone rumble."""
    y = y - np.mean(y)
    return sosfilt(HP_SOS, y).astype(np.float32)


def extract_tonal_features(y, sr):
    """Extract full chroma, bass chroma, and per-frame tonic-triad evidence."""
    y_harm = librosa.effects.hpss(y, margin=2.0)[0]
    bins_per_octave = 36
    hop_length = 512
    tuning = librosa.estimate_tuning(
        y=y_harm,
        sr=sr,
        bins_per_octave=bins_per_octave,
    )
    rms = librosa.feature.rms(y=y_harm, hop_length=hop_length)[0]

    chroma_cqt = np.abs(
        librosa.cqt(
            y=y_harm,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.note_to_hz("C1"),
            n_bins=6 * bins_per_octave,
            bins_per_octave=bins_per_octave,
            tuning=tuning,
        )
    )

    n_frames = min(len(rms), chroma_cqt.shape[1])
    rms = rms[:n_frames]
    chroma_cqt = chroma_cqt[:, :n_frames]

    active_mask = rms > max(SILENCE_THRESHOLD, np.percentile(rms, 30))
    if np.sum(active_mask) < 12:
        return None, None, None

    ref_peak = np.percentile(chroma_cqt[:, active_mask], 99) + 1e-8
    c_scaled = np.maximum(0.0, (chroma_cqt / ref_peak) - 0.03)
    c_log = np.log1p(15.0 * c_scaled)

    chroma_bass = librosa.feature.chroma_cqt(
        C=c_log[: 2 * bins_per_octave, :],
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.note_to_hz("C1"),
        n_octaves=2,
        bins_per_octave=bins_per_octave,
        norm=None,
    )
    chroma_full = librosa.feature.chroma_cqt(
        C=c_log[bins_per_octave:, :],
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.note_to_hz("C2"),
        n_octaves=5,
        bins_per_octave=bins_per_octave,
        norm=None,
    )

    weights = rms[active_mask]
    weights = weights / (np.sum(weights) + 1e-8)
    mean_full = np.sum(chroma_full[:, active_mask] * weights, axis=1)
    mean_bass = np.sum(chroma_bass[:, active_mask] * weights, axis=1)

    active_full = chroma_full[:, active_mask]
    c_frame = active_full / (np.max(active_full, axis=0, keepdims=True) + 1e-8)
    triad_evidence = np.zeros(24, dtype=np.float32)

    for i in range(12):
        major_triad = np.cbrt(
            c_frame[i] * c_frame[(i + 4) % 12] * c_frame[(i + 7) % 12]
        )
        vi_leak = np.maximum(0.0, c_frame[(i + 9) % 12] - c_frame[(i + 7) % 12])
        major_activity = np.maximum(0.0, major_triad - 0.55 * vi_leak)

        minor_triad = np.cbrt(
            c_frame[i] * c_frame[(i + 3) % 12] * c_frame[(i + 7) % 12]
        )
        bvi_leak = np.maximum(0.0, c_frame[(i + 8) % 12] - c_frame[(i + 7) % 12])
        minor_activity = np.maximum(0.0, minor_triad - 0.55 * bvi_leak)

        triad_evidence[i] = np.sum(major_activity * weights)
        triad_evidence[i + 12] = np.sum(minor_activity * weights)

    mean_full /= np.linalg.norm(mean_full) + 1e-8
    mean_bass /= np.max(mean_bass) + 1e-8
    triad_evidence /= np.max(triad_evidence) + 1e-8

    return mean_full, mean_bass, triad_evidence


def are_relative_keys(index_a, index_b):
    """Return whether two 24-key indices are a relative major/minor pair."""
    if (index_a < 12) == (index_b < 12):
        return False
    major_root = index_a if index_a < 12 else index_b
    minor_root = index_b - 12 if index_a < 12 else index_a - 12
    return (major_root - minor_root) % 12 == 3


def determine_key_and_mode(window_chroma, window_bass, window_triads, tonal_state=None):
    """Integrate tonal features and apply smoothing and hysteresis."""
    tonal_state = tonal_state or state
    memory_alpha = 0.20

    if tonal_state.lt_chroma is None:
        tonal_state.lt_chroma = window_chroma.copy()
        tonal_state.lt_bass = window_bass.copy()
        tonal_state.lt_triads = window_triads.copy()
    else:
        tonal_state.lt_chroma = (
            (1.0 - memory_alpha) * tonal_state.lt_chroma
            + memory_alpha * window_chroma
        )
        tonal_state.lt_bass = (
            (1.0 - memory_alpha) * tonal_state.lt_bass
            + memory_alpha * window_bass
        )
        tonal_state.lt_triads = (
            (1.0 - memory_alpha) * tonal_state.lt_triads
            + memory_alpha * window_triads
        )

    tonal_state.updates_count += 1
    chroma_norm = _zscore(tonal_state.lt_chroma)
    bass_norm = tonal_state.lt_bass / (np.max(tonal_state.lt_bass) + 1e-8)
    triad_norm = tonal_state.lt_triads / (
        np.max(tonal_state.lt_triads) + 1e-8
    )

    raw_scores = np.zeros(24, dtype=np.float32)
    for i in range(12):
        major_correlation = (
            np.dot(chroma_norm, np.roll(MAJOR_NORM, i)) / 12.0
        )
        minor_aeolian = (
            np.dot(chroma_norm, np.roll(MINOR_AEO_NORM, i)) / 12.0
        )
        minor_harmonic = (
            np.dot(chroma_norm, np.roll(MINOR_HARM_NORM, i)) / 12.0
        )
        minor_correlation = max(minor_aeolian, minor_harmonic)
        bass_bonus = 0.12 * bass_norm[i] + 0.04 * bass_norm[(i + 7) % 12]

        raw_scores[i] = (
            major_correlation + bass_bonus + 0.14 * triad_norm[i]
        )
        raw_scores[i + 12] = (
            minor_correlation + bass_bonus + 0.14 * triad_norm[i + 12]
        )

    if tonal_state.updates_count <= 3:
        if tonal_state.anchor_scores is None:
            tonal_state.anchor_scores = raw_scores.copy()
        else:
            tonal_state.anchor_scores = (
                0.5 * tonal_state.anchor_scores + 0.5 * raw_scores
            )

    if tonal_state.anchor_scores is not None:
        anchor_norm = np.maximum(0.0, tonal_state.anchor_scores) / (
            np.max(tonal_state.anchor_scores) + 1e-8
        )
        raw_scores += 0.06 * anchor_norm

    score_alpha = 0.25
    if np.all(tonal_state.smoothed_scores == 0):
        tonal_state.smoothed_scores = raw_scores.copy()
    else:
        tonal_state.smoothed_scores = (
            score_alpha * raw_scores
            + (1.0 - score_alpha) * tonal_state.smoothed_scores
        )

    candidate_idx = int(np.argmax(tonal_state.smoothed_scores))
    if tonal_state.locked_idx is None:
        tonal_state.locked_idx = candidate_idx
    elif candidate_idx != tonal_state.locked_idx:
        diff = (
            tonal_state.smoothed_scores[candidate_idx]
            - tonal_state.smoothed_scores[tonal_state.locked_idx]
        )
        is_relative = are_relative_keys(candidate_idx, tonal_state.locked_idx)
        required_margin = 0.07 if is_relative else 0.04
        required_streak = 3 if is_relative else 2

        if diff > required_margin:
            if tonal_state.challenger_idx == candidate_idx:
                tonal_state.challenger_streak += 1
            else:
                tonal_state.challenger_idx = candidate_idx
                tonal_state.challenger_streak = 1

            if tonal_state.challenger_streak >= required_streak:
                tonal_state.locked_idx = candidate_idx
                tonal_state.challenger_idx = None
                tonal_state.challenger_streak = 0
        else:
            tonal_state.challenger_idx = None
            tonal_state.challenger_streak = 0
    else:
        tonal_state.challenger_idx = None
        tonal_state.challenger_streak = 0

    best_idx = tonal_state.locked_idx
    best_score = float(tonal_state.smoothed_scores[best_idx])
    runner_up_score = float(
        np.max(np.delete(tonal_state.smoothed_scores, best_idx))
    )
    margin = best_score - runner_up_score

    if best_idx < 12:
        best_key = f"{NOTE_NAMES[best_idx]} Major"
        overall_mode = "MAJOR"
    else:
        best_key = f"{NOTE_NAMES[best_idx - 12]} Minor"
        overall_mode = "MINOR"

    return best_key, overall_mode, best_score, margin
