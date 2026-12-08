
"""Main entry point for the Larobot sensing system."""

import logging
import os
import threading

from src.integration.sensor_logger import (
    OUTPUT_FILE,
    run_sensor_logger,
)
from src.integration.oled_client import DEFAULT_PORT, OLEDClient
from src.integration.sensor_manager import SensorManager
from src.audio.feature_logger import main as run_audio
from src.camera.camera import main as run_camera


_LOGGER = logging.getLogger(__name__)


def main(dashboard=False):
    """Run audio and visual sensing with shared sensor state."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Shared sensor state for both pipelines.
    sensor_manager = SensorManager()

    oled_client = None
    oled_host = os.environ.get("LAROBOT_OLED_HOST", "192.168.1.213")
    if oled_host:
        try:
            oled_client = OLEDClient(oled_host)
        except (OSError, ValueError) as error:
            _LOGGER.error("OLED output disabled: %s", error)
    else:
        _LOGGER.info(
            "OLED output disabled; set LAROBOT_OLED_HOST to the ESP32 IP"
        )

    # Shared shutdown signal.
    stop_event = threading.Event()

    dashboard_app = None
    dashboard_window = None
    behaviour_relay = None
    if dashboard:
        from PySide6.QtCore import Qt

        from src.dashboard.window import (
            BehaviourUpdateRelay,
            create_dashboard,
        )

        dashboard_app, dashboard_window = create_dashboard(
            sensor_manager,
            stop_event,
        )
        behaviour_relay = BehaviourUpdateRelay()
        behaviour_relay.updated.connect(
            dashboard_window.set_behaviour_state,
            Qt.ConnectionType.QueuedConnection,
        )

    sensor_logger_kwargs = {}
    if oled_client is not None or behaviour_relay is not None:
        def on_behaviour_update(behaviour):
            if oled_client is not None:
                oled_client.send_behaviour(behaviour)
            if behaviour_relay is not None:
                behaviour_relay.updated.emit(dict(behaviour))

        if oled_client is not None:
            _LOGGER.info(
                "OLED output enabled for %s:%d",
                oled_host,
                DEFAULT_PORT,
            )
        sensor_logger_kwargs["on_behaviour_update"] = on_behaviour_update

    sensor_logger_thread = threading.Thread(
        target=run_sensor_logger,
        args=(sensor_manager, stop_event),
        kwargs=sensor_logger_kwargs,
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
        if dashboard_app is None:
            run_camera(sensor_manager, stop_event)
        else:
            dashboard_window.show()
            run_camera(
                sensor_manager,
                stop_event,
                event_pump=dashboard_app.processEvents,
                on_preview_frame=dashboard_window.set_camera_frame,
            )

    except KeyboardInterrupt:
        print("\nStopping Larobot sensing system...")

    finally:
        # Signal both pipelines to stop.
        stop_event.set()

        if audio_thread.is_alive():
            audio_thread.join(timeout=10)

        if sensor_logger_thread.is_alive():
            sensor_logger_thread.join()

        if oled_client is not None:
            oled_client.close()

        if dashboard_window is not None:
            dashboard_window.close()

        print("Larobot sensing system stopped.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Larobot sensing.")
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="show the optional Larobot Live Monitor",
    )
    main(dashboard=parser.parse_args().dashboard)
