
"""Live emotion analysis of timestamped lyrics."""

from transformers import pipeline


# Configuration
WINDOW_SECONDS = 20
WINDOW_STEP = 10

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"


def load_emotion_classifier():
    """Load the pretrained emotion classification model."""

    print("Loading emotion classifier...")

    classifier = pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        top_k=None,
    )

    print("Emotion classifier loaded!")

    return classifier


def analyse_emotion(classifier, text):
    """Return emotion scores sorted from highest to lowest."""

    results = classifier(text, truncation=True)[0]

    return sorted(
        results,
        key=lambda result: result["score"],
        reverse=True,
    )


class EmotionDecider:
    """Analyse incoming timestamped lyrics in overlapping windows."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.segments = []
        self.next_window_start = 0.0
        self.latest_emotion = None

    def add_segment(self, segment):
        """Add a new lyric segment and process completed windows.

        Returns the latest classification if a window was processed.
        """

        self.segments.append(segment)

        latest_end = segment["end"]
        classification = None

        while latest_end >= self.next_window_start + WINDOW_SECONDS:

            window_start = self.next_window_start
            window_end = window_start + WINDOW_SECONDS

            # Select segments overlapping this window.
            window_segments = [
                item for item in self.segments
                if item["end"] > window_start
                and item["start"] < window_end
            ]

            text = " ".join(
                item["text"].strip()
                for item in window_segments
            ).strip()

            if text:
                classification = self._classify_window(
                    window_start,
                    window_end,
                    text,
                )

                self.latest_emotion = classification

            self.next_window_start += WINDOW_STEP

            # Remove segments no longer needed by future windows.
            self.segments = [
                item for item in self.segments
                if item["end"] > self.next_window_start
            ]

        return classification

    def get_latest_emotion(self):
        """Return the most recent emotion classification."""

        return self.latest_emotion

    def _classify_window(self, start, end, text):
        """Classify and return the emotion of a lyrics window."""

        emotions = analyse_emotion(
            self.classifier,
            text,
        )

        dominant = emotions[0]

        print(f"\n[Emotion {start:.1f}s - {end:.1f}s]")
        print(f"Lyrics: {text}")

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

        return {
            "start": start,
            "end": end,
            "text": text,
            "label": dominant["label"],
            "score": float(dominant["score"]),
        }
