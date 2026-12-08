import socket
import time
import unittest
from unittest.mock import patch

import numpy as np

from src.audio.udp_audio import AudioRingBuffer, UDPAudioReceiver


class UDPAudioTests(unittest.TestCase):
    @patch("src.audio.udp_audio._AUDIO_SENDER_IP", "127.0.0.1")
    def test_receiver_rejects_invalid_payload_lengths(self):
        ring_buffer = AudioRingBuffer(16000)
        receiver = UDPAudioReceiver(
            port=0,
            ring_buffer=ring_buffer,
        )
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            invalid_packets = (
                b"",
                b"\x00",
                b"\x00\x01\xff",
                np.zeros(513, dtype="<i2").tobytes(),
            )
            with self.assertLogs(
                "src.audio.udp_audio",
                level="WARNING",
            ) as log:
                for packet in invalid_packets:
                    sender.sendto(
                        packet,
                        ("127.0.0.1", receiver.sock.getsockname()[1]),
                    )

                deadline = time.monotonic() + 2.0
                while (
                    receiver.packets_rejected_invalid_length
                    < len(invalid_packets)
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)

            self.assertEqual(
                receiver.packets_rejected_invalid_length,
                len(invalid_packets),
            )
            self.assertEqual(receiver.packets_received, 0)
            self.assertEqual(ring_buffer.samples_written, 0)
            self.assertIn("127.0.0.1:", log.output[0])
            self.assertIn("(0 bytes)", log.output[0])
        finally:
            sender.close()
            receiver.stop()

    def test_receiver_rejects_unexpected_sender_before_buffering(self):
        ring_buffer = AudioRingBuffer(16000)
        receiver = UDPAudioReceiver(
            port=0,
            ring_buffer=ring_buffer,
        )
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            packet = bytes(256)
            with self.assertLogs(
                "src.audio.udp_audio",
                level="WARNING",
            ) as log:
                sender.sendto(
                    packet,
                    ("127.0.0.1", receiver.sock.getsockname()[1]),
                )

                deadline = time.monotonic() + 2.0
                while (
                    receiver.packets_rejected_sender_ip == 0
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)

            self.assertEqual(receiver.packets_rejected_sender_ip, 1)
            self.assertEqual(receiver.packets_rejected_invalid_length, 0)
            self.assertEqual(receiver.packets_received, 0)
            self.assertEqual(ring_buffer.samples_written, 0)
            self.assertIn("unexpected sender IP", log.output[0])
            self.assertIn(
                f"127.0.0.1:{sender.getsockname()[1]}",
                log.output[0],
            )
            self.assertIn("(256 bytes)", log.output[0])
        finally:
            sender.close()
            receiver.stop()


if __name__ == "__main__":
    unittest.main()
