
from faster_whisper import WhisperModel
from transformers import pipeline
from pathlib import Path

# Configuration
AUDIO_FILE = Path("ceilings.wav")
WHISPER_MODEL = "small"

WINDOW_SECONDS = 20
WINDOW_STEP = 10

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"


def load_models():
    print("Loading Whisper...")

    whisper = WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
    )

    print("Loading emotion classifier...")

    emotion_classifier = pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        top_k=None,
    )

    print("Models loaded!")

    return whisper, emotion_classifier


def transcribe_audio(whisper, audio_file):
    """Transcribe audio and preserve segment timestamps."""

    segments, info = whisper.transcribe(
        str(audio_file),
        language="en",
        beam_size=5,
    )

    segments = list(segments)

    print(f"Detected language: {info.language}")

    return segments


def create_lyrics_windows(segments):
    """Group timestamped Whisper segments into overlapping windows."""

    if not segments:
        return []

    duration = max(segment.end for segment in segments)

    windows = []
    start = 0.0

    while start < duration:
        end = start + WINDOW_SECONDS

        # Include segments that overlap this time window.
        window_segments = [
            segment for segment in segments
            if segment.end > start and segment.start < end
        ]

        text = " ".join(
            segment.text.strip()
            for segment in window_segments
        ).strip()

        if text:
            windows.append({
                "start": start,
                "end": min(end, duration),
                "text": text,
            })

        start += WINDOW_STEP

    return windows


def analyse_emotion(classifier, text):
    """Return emotion scores sorted by highest score."""

    results = classifier(text)[0]

    return sorted(
        results,
        key=lambda result: result["score"],
        reverse=True,
    )


def analyse_timeline(classifier, windows):
    """Analyse the emotional content of each lyrics window."""

    timeline = []

    for i, window in enumerate(windows):
        emotions = analyse_emotion(
            classifier,
            window["text"],
        )

        dominant = emotions[0]

        result = {
            "start": window["start"],
            "end": window["end"],
            "text": window["text"],
            "dominant_emotion": dominant["label"],
            "dominant_score": dominant["score"],
            "emotion_scores": {
                item["label"]: item["score"]
                for item in emotions
            },
        }

        timeline.append(result)

        print(
            f"\n[{window['start']:.1f}s - "
            f"{window['end']:.1f}s]"
        )

        print(f"Lyrics: {window['text']}")
        print(
            f"Dominant emotion: {dominant['label']} "
            f"({dominant['score']:.3f})"
        )

        print("All scores:")

        for emotion in emotions:
            print(
                f"  {emotion['label']}: "
                f"{emotion['score']:.3f}"
            )

    return timeline


def main():
    whisper, classifier = load_models()

    print("\nTranscribing audio...")
    segments = transcribe_audio(
        whisper,
        AUDIO_FILE,
    )

    windows = create_lyrics_windows(segments)

    print(f"\nAnalysing {len(windows)} lyrics windows...")

    timeline = analyse_timeline(
        classifier,
        windows,
    )

    print("\nEmotion analysis complete!")


if __name__ == "__main__":
    main()
