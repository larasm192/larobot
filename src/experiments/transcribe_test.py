
from faster_whisper import WhisperModel
from pathlib import Path
import time

AUDIO_FILE = Path("separated/htdemucs/ceilings/vocals.wav")
MODEL_SIZE = "small"

def main():
    print("Loading Whisper model...")

    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
    )

    print("Model loaded!")

    start = time.time()

    segments, info = model.transcribe(
        str(AUDIO_FILE),
        language="en",
        beam_size=5,
    )

    print(f"\nDetected language: {info.language}")
    print("\nTRANSCRIPTION:\n")

    for segment in segments:
        print(
            f"[{segment.start:.1f}s - {segment.end:.1f}s] "
            f"{segment.text}"
        )

    print(f"\nProcessing time: {time.time() - start:.2f}s")

if __name__ == "__main__":
    main()
