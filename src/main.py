
"""Main entry point for the Larobot sensing system."""

import threading

from src.integration.sensor_manager import SensorManager
from src.audio.feature_logger import main as run_audio
from src.camera.camera import main as run_camera


def main():
    """Run audio and visual sensing with shared sensor state."""

    # Shared sensor state for both pipelines.
    sensor_manager = SensorManager()

    # Shared shutdown signal.
    stop_event = threading.Event()

    # Start audio processing in a background thread.
    audio_thread = threading.Thread(
        target=run_audio,
        args=(sensor_manager, stop_event),
        name="AudioPipeline",
        daemon=True,
    )

    print("Starting Larobot sensing system...")

    try:
        audio_thread.start()

        print("Audio pipeline started.")
        print("Starting visual pipeline...")

        # Run camera on the main thread for OpenCV display.
        run_camera(sensor_manager, stop_event)

    except KeyboardInterrupt:
        print("\nStopping Larobot sensing system...")

    finally:
        # Signal both pipelines to stop.
        stop_event.set()

        if audio_thread.is_alive():
            audio_thread.join(timeout=10)

        print("Larobot sensing system stopped.")


if __name__ == "__main__":
    main()
