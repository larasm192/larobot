
"""Main entry point for the Larobot sensing system."""

import logging
import threading

from src.integration.sensor_logger import (
    OUTPUT_FILE,
    run_sensor_logger,
)
from src.integration.sensor_manager import SensorManager
from src.audio.feature_logger import main as run_audio
from src.camera.camera import main as run_camera


def main():
    """Run audio and visual sensing with shared sensor state."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Shared sensor state for both pipelines.
    sensor_manager = SensorManager()

    # Shared shutdown signal.
    stop_event = threading.Event()

    sensor_logger_thread = threading.Thread(
        target=run_sensor_logger,
        args=(sensor_manager, stop_event),
        name="SensorLogger",
        daemon=True,
    )

    # Start audio processing in a background thread.
    audio_thread = threading.Thread(
        target=run_audio,
        args=(sensor_manager, stop_event),
        name="AudioPipeline",
        daemon=True,
    )

    print("Starting Larobot sensing system...")

    try:
        sensor_logger_thread.start()
        print(f"Unified sensor log: {OUTPUT_FILE.resolve()}")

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

        if sensor_logger_thread.is_alive():
            sensor_logger_thread.join()

        print("Larobot sensing system stopped.")


if __name__ == "__main__":
    main()
