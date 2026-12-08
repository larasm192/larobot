import csv
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.audio.udp_audio import AudioRingBuffer, UDPAudioReceiver


class AudioRingBufferDiagnosticsTests(unittest.TestCase):
    def test_diagnostic_snapshot_reports_available_samples_and_latest_window(self):
        ring_buffer = AudioRingBuffer(4)
        ring_buffer.write(np.array([0.1, 0.2, 0.3], dtype=np.float32))
        ring_buffer.write(np.array([0.4, 0.5], dtype=np.float32))

        total, available, capacity, samples = ring_buffer.diagnostic_snapshot(
            1.0
        )

        self.assertEqual(total, 5)
        self.assertEqual(available, 4)
        self.assertEqual(capacity, 4)
        np.testing.assert_allclose(samples, [0.2, 0.3, 0.4, 0.5])


class UDPAudioDiagnosticTests(unittest.TestCase):
    @patch("src.audio.udp_audio._AUDIO_SENDER_IP", "127.0.0.1")
    def test_receiver_logs_packet_and_rolling_buffer_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            diagnostics_path = Path(directory) / "packets.csv"
            receiver = UDPAudioReceiver(
                port=0,
                ring_buffer=AudioRingBuffer(16000),
                diagnostics_path=diagnostics_path,
            )
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

            try:
                packet = np.array(
                    [-32768, 0, 32767],
                    dtype="<i2",
                ).tobytes()
                sender.sendto(
                    packet,
                    ("127.0.0.1", receiver.sock.getsockname()[1]),
                )

                deadline = time.monotonic() + 2.0
                while (
                    receiver.packets_received == 0
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                self.assertEqual(receiver.packets_received, 1)
            finally:
                sender.close()
                receiver.stop()

            with diagnostics_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(int(row["datagram_bytes"]), 6)
        self.assertEqual(int(row["decoded_samples"]), 3)
        self.assertEqual(int(row["min_int16"]), -32768)
        self.assertEqual(int(row["max_int16"]), 32767)
        self.assertAlmostEqual(float(row["packet_rms_normalized"]), 0.8165, 4)
        self.assertEqual(int(row["ring_samples_received_total"]), 3)
        self.assertEqual(int(row["rolling_window_samples"]), 3)
        self.assertEqual(row["rolling_window_ready"], "False")

    @patch("src.audio.udp_audio._AUDIO_SENDER_IP", "127.0.0.1")
    def test_receiver_rejects_invalid_payload_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            diagnostics_path = Path(directory) / "packets.csv"
            ring_buffer = AudioRingBuffer(16000)
            receiver = UDPAudioReceiver(
                port=0,
                ring_buffer=ring_buffer,
                diagnostics_path=diagnostics_path,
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

            with diagnostics_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(rows, [])

    def test_receiver_rejects_unexpected_sender_before_buffering(self):
        ring_buffer = AudioRingBuffer(16000)
        receiver = UDPAudioReceiver(
            port=0,
            ring_buffer=ring_buffer,
            diagnostics_enabled=False,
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
