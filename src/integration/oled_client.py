"""Send behaviour expressions to the Larobot OLED controller over UDP."""

import ipaddress
import logging
import socket
from collections.abc import Mapping
from typing import Optional


DEFAULT_PORT = 10000
_LOGGER = logging.getLogger(__name__)
_EXPRESSIONS = frozenset(
    {
        "LISTENING",
        "HAPPY",
        "SAD",
        "ANGRY",
        "CONCERNED",
        "SURPRISED",
        "DISPLEASED",
        "EXCITED",
    }
)


def expression_for_behaviour(behaviour: Mapping[str, object]) -> str:
    """Translate the engine's combined state into one supported face command."""

    overall_behaviour = behaviour.get("overall_behaviour")
    if not isinstance(overall_behaviour, str):
        raise ValueError("Behaviour state has no overall_behaviour string")

    if overall_behaviour.startswith("acknowledging + "):
        return "EXCITED"

    expression = overall_behaviour.strip().upper()
    if expression not in _EXPRESSIONS:
        raise ValueError(
            f"Unsupported overall behaviour: {overall_behaviour!r}"
        )
    return expression


class OLEDClient:
    """Non-blocking UDP sender that suppresses repeated expressions."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self.host = str(ipaddress.IPv4Address(host))
        self.port = port
        self._address = (self.host, self.port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._last_bpm = None
        try:
            self._socket.setblocking(False)
        except OSError:
            self._socket.close()
            raise
        self._last_expression = None

    def send_behaviour(self, behaviour: Mapping[str, object]) -> bool:
        """Send a changed expression; leave failed sends eligible for retry."""

        try:
            expression = expression_for_behaviour(behaviour)
        except ValueError as error:
            _LOGGER.error("Cannot send OLED behaviour: %s", error)
            return False

        if expression == self._last_expression:
            return True

        payload = expression.encode("ascii")
        try:
            sent = self._socket.sendto(payload, self._address)
        except OSError as error:
            _LOGGER.warning(
                "Unable to send OLED command %s to %s:%d: %s",
                expression,
                self.host,
                self.port,
                error,
            )
            return False

        if sent != len(payload):
            _LOGGER.warning(
                "Incomplete OLED command send to %s:%d (%d of %d bytes)",
                self.host,
                self.port,
                sent,
                len(payload),
            )
            return False

        self._last_expression = expression
        _LOGGER.debug("Sent OLED expression %s", expression)
        return True

    def send_bpm(self, bpm: Optional[float]) -> bool:
        """Send a changed BPM estimate to the ESP32."""

        # None or invalid BPM means music is inactive.
        if bpm is None or bpm <= 0:
            bpm = 0.0

        # Avoid repeatedly transmitting the same value.
        if bpm == self._last_bpm:
            return True

        payload = f"BPM:{bpm:.1f}".encode("ascii")

        try:
            sent = self._socket.sendto(payload, self._address)
        except OSError as error:
            _LOGGER.warning(
                "Unable to send BPM to %s:%d: %s",
                self.host,
                self.port,
                error,
            )
            return False

        if sent != len(payload):
            return False

        self._last_bpm = bpm
        _LOGGER.debug("Sent BPM %.1f", bpm)

        return True

    def close(self):
        """Release the UDP socket."""

        self._socket.close()
