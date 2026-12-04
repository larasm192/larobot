import unittest
from unittest.mock import patch

from src.integration.oled_client import (
    OLEDClient,
    expression_for_behaviour,
    movement_command_for_behaviour,
)


class OLEDClientTests(unittest.TestCase):
    def test_supports_each_behaviour_expression(self):
        expressions = (
            "LISTENING",
            "HAPPY",
            "SAD",
            "ANGRY",
            "CONCERNED",
            "SURPRISED",
            "DISPLEASED",
            "EXCITED",
        )

        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertEqual(
                    expression_for_behaviour(
                        {"overall_behaviour": expression.lower()}
                    ),
                    expression,
                )

    def test_acknowledgement_expression_preserves_music_response(self):
        behaviour = {
            "overall_behaviour": "acknowledging + sad",
            "musical_response": "sad",
            "social_response": "acknowledging",
        }

        self.assertEqual(expression_for_behaviour(behaviour), "EXCITED")
        self.assertEqual(behaviour["musical_response"], "sad")

    def test_wave_takes_priority_over_dance_then_dance_resumes(self):
        self.assertEqual(
            movement_command_for_behaviour(
                {
                    "social_response": "acknowledging",
                    "movement_response": "dancing",
                }
            ),
            "WAVE",
        )
        self.assertEqual(
            movement_command_for_behaviour(
                {
                    "social_response": "idle",
                    "movement_response": "dancing",
                }
            ),
            "DANCE",
        )
        self.assertEqual(
            movement_command_for_behaviour(
                {
                    "social_response": "idle",
                    "movement_response": "idle",
                }
            ),
            "STOP",
        )

    def test_movement_commands_do_not_prevent_expression_changes(self):
        with patch("src.integration.oled_client.socket.socket") as socket_factory:
            socket_factory.return_value.sendto.side_effect = (
                lambda payload, _address: len(payload)
            )
            client = OLEDClient("192.0.2.1")

        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "happy",
                    "social_response": "idle",
                    "movement_response": "idle",
                }
            )
        )
        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "happy",
                    "social_response": "idle",
                    "movement_response": "dancing",
                }
            )
        )
        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "sad",
                    "social_response": "idle",
                    "movement_response": "dancing",
                }
            )
        )
        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "acknowledging + sad",
                    "social_response": "acknowledging",
                    "movement_response": "dancing",
                }
            )
        )
        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "sad",
                    "social_response": "idle",
                    "movement_response": "dancing",
                }
            )
        )
        self.assertTrue(
            client.send_behaviour(
                {
                    "overall_behaviour": "sad",
                    "social_response": "idle",
                    "movement_response": "idle",
                }
            )
        )

        self.assertEqual(
            [
                call.args[0]
                for call in socket_factory.return_value.sendto.call_args_list
            ],
            [
                b"HAPPY",
                b"STOP",
                b"DANCE",
                b"SAD",
                b"EXCITED",
                b"WAVE",
                b"SAD",
                b"DANCE",
                b"STOP",
            ],
        )
        client.close()

    def test_only_sends_changed_expressions(self):
        with patch("src.integration.oled_client.socket.socket") as socket_factory:
            socket_factory.return_value.sendto.side_effect = [5, 4, 3]
            client = OLEDClient("192.0.2.1")

        state = {"overall_behaviour": "happy"}
        self.assertTrue(client.send_behaviour(state))
        self.assertTrue(client.send_behaviour(state))
        self.assertTrue(
            client.send_behaviour({"overall_behaviour": "sad"})
        )

        self.assertEqual(
            [
                call.args[0]
                for call in socket_factory.return_value.sendto.call_args_list
            ],
            [b"HAPPY", b"STOP", b"SAD"],
        )
        client.close()

    def test_failed_send_is_logged_and_retried(self):
        with patch("src.integration.oled_client.socket.socket") as socket_factory:
            sock = socket_factory.return_value
            sock.sendto.side_effect = [
                OSError("network unavailable"),
                4,
                5,
            ]
            client = OLEDClient("192.0.2.1")

        state = {"overall_behaviour": "happy"}
        self.assertFalse(client.send_behaviour(state))
        self.assertTrue(client.send_behaviour(state))
        self.assertEqual(sock.sendto.call_count, 3)
        client.close()

    def test_rejects_an_invalid_overall_behaviour(self):
        with self.assertRaises(ValueError):
            expression_for_behaviour({"overall_behaviour": "unknown"})


if __name__ == "__main__":
    unittest.main()
