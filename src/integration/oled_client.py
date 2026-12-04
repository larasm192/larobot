"""Send expressions and servo commands to the Larobot ESP32 over UDP."""

import ipaddress
import logging
import socket
from collections.abc import Mapping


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
_MOVEMENT_COMMANDS = {
    "idle": "STOP",
    "dancing": "DANCE",
}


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


def movement_command_for_behaviour(
    behaviour: Mapping[str, object],
) -> str:
    """Select a servo command, giving a wave acknowledgement priority."""

    social_response = behaviour.get("social_response", "idle")
    if social_response == "acknowledging":
        return "WAVE"
    if social_response != "idle":
        raise ValueError(f"Unsupported social response: {social_response!r}")

    movement_response = behaviour.get("movement_response", "idle")
    if not isinstance(movement_response, str):
        raise ValueError("Behaviour state has no movement_response string")
    command = _MOVEMENT_COMMANDS.get(movement_response)
    if command is None:
        raise ValueError(
            f"Unsupported movement response: {movement_response!r}"
        )
    return command


class OLEDClient:
    """Non-blocking UDP sender that suppresses repeated commands."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self.host = str(ipaddress.IPv4Address(host))
        self.port = port
        self._address = (self.host, self.port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setblocking(False)
        except OSError:
            self._socket.close()
            raise
        self._last_commands = {"expression": None, "movement": None}

    def send_behaviour(self, behaviour: Mapping[str, object]) -> bool:
        """Send changed face and movement commands, retrying failed sends."""

        success = True
        try:
            expression = expression_for_behaviour(behaviour)
        except ValueError as error:
            _LOGGER.error("Cannot send OLED behaviour: %s", error)
            success = False
        else:
            success = self._send_command(
                expression,
                "expression",
                "OLED",
            ) and success

        try:
            movement_command = movement_command_for_behaviour(behaviour)
        except ValueError as error:
            _LOGGER.error("Cannot send servo behaviour: %s", error)
            success = False
        else:
            success = self._send_command(
                movement_command,
                "movement",
                "servo",
            ) and success

        return success

    def _send_command(self, command: str, kind: str, label: str) -> bool:
        if command == self._last_commands[kind]:
            return True

        payload = command.encode("ascii")
        try:
            sent = self._socket.sendto(payload, self._address)
        except OSError as error:
            _LOGGER.warning(
                "Unable to send %s command %s to %s:%d: %s",
                label,
                command,
                self.host,
                self.port,
                error,
            )
            return False

        if sent != len(payload):
            _LOGGER.warning(
                "Incomplete %s command send to %s:%d (%d of %d bytes)",
                label,
                self.host,
                self.port,
                sent,
                len(payload),
            )
            return False

        self._last_commands[kind] = command
        _LOGGER.debug("Sent %s command %s", label, command)
        return True

    def close(self):
        """Release the UDP socket."""

        self._socket.close()
