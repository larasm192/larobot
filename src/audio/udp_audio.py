import logging
import socket
import threading
import time

import numpy as np

from .key_config import SAMPLE_RATE, UDP_PORT


_LOGGER = logging.getLogger(__name__)
_AUDIO_SENDER_IP = "192.168.1.62"
_MIN_AUDIO_DATAGRAM_BYTES = 2
_MAX_AUDIO_DATAGRAM_BYTES = 512 * 2
_REJECTION_LOG_INTERVAL = 100


class AudioRingBuffer:
    """Thread-safe fixed-size buffer for incoming PCM audio."""

    def __init__(self, max_samples):
        self._buffer = np.zeros(max_samples, dtype=np.float32)
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self.samples_written = 0

    def write(self, chunk):
        n = len(chunk)
        with self._lock:
            if n >= self._max_samples:
                self._buffer[:] = chunk[-self._max_samples:]
            else:
                self._buffer[:-n] = self._buffer[n:]
                self._buffer[-n:] = chunk
            self.samples_written += n

    def snapshot(self, seconds):
        """Return the most recent requested number of seconds of audio."""

        with self._lock:
            requested_samples = int(seconds * SAMPLE_RATE)

            valid_samples = min(
                self.samples_written,
                self._max_samples,
                requested_samples,
            )

            available_seconds = valid_samples / SAMPLE_RATE

            if valid_samples > 0:
                audio = self._buffer[-valid_samples:].copy()
            else:
                audio = np.empty(0, dtype=np.float32)

            return available_seconds, audio

    def snapshot_with_position(self, seconds):
        """Return recent audio and its position in the full stream."""

        with self._lock:
            requested_samples = int(seconds * SAMPLE_RATE)

            valid_samples = min(
                self.samples_written,
                self._max_samples,
                requested_samples,
            )

            end_sample = self.samples_written
            available_seconds = valid_samples / SAMPLE_RATE

            if valid_samples > 0:
                audio = self._buffer[-valid_samples:].copy()
            else:
                audio = np.empty(0, dtype=np.float32)

            start_sample = end_sample - valid_samples

            return available_seconds, audio, start_sample

    def reset(self):
        with self._lock:
            self._buffer.fill(0)
            self.samples_written = 0


class UDPAudioReceiver:
    """Receives int16 PCM packets from the ESP32 and writes them to an audio buffer."""

    def __init__(
        self,
        port=UDP_PORT,
        ring_buffer=None,
    ):
        if ring_buffer is None:
            ring_buffer = AudioRingBuffer(SAMPLE_RATE * 8)
        self.ring_buffer = ring_buffer
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        try:
            self.sock.bind(("0.0.0.0", port))
        except OSError:
            self.sock.close()
            raise
        self.sock.settimeout(1.0)
        self.running = True
        self.packets_received = 0
        self.packets_rejected_sender_ip = 0
        self.packets_rejected_invalid_length = 0
        self._rate_start_time = None
        self._rate_samples = 0
        self._rate_checked = False

        self._reader_thread = threading.Thread(
            target=self._reader,
            name="UDPAudioReceiver",
            daemon=True,
        )
        self._reader_thread.start()

    def _log_rejected_packet(self, reason, source, datagram_bytes):
        rejected_total = (
            self.packets_rejected_sender_ip
            + self.packets_rejected_invalid_length
        )
        if (
            rejected_total == 1
            or rejected_total % _REJECTION_LOG_INTERVAL == 0
        ):
            _LOGGER.warning(
                "Rejected UDP audio packet (%s) from %s:%d (%d bytes); "
                "rejected totals: sender IP=%d, invalid length=%d",
                reason,
                source[0],
                source[1],
                datagram_bytes,
                self.packets_rejected_sender_ip,
                self.packets_rejected_invalid_length,
            )

    def _reader(self):
        print(f"Listening for UDP audio on port {self.sock.getsockname()[1]}...")
        while self.running:
            try:
                data, source = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            datagram_bytes = len(data)
            if source[0] != _AUDIO_SENDER_IP:
                self.packets_rejected_sender_ip += 1
                self._log_rejected_packet(
                    "unexpected sender IP",
                    source,
                    datagram_bytes,
                )
                continue

            if (
                datagram_bytes < _MIN_AUDIO_DATAGRAM_BYTES
                or datagram_bytes > _MAX_AUDIO_DATAGRAM_BYTES
                or datagram_bytes % 2 != 0
            ):
                self.packets_rejected_invalid_length += 1
                self._log_rejected_packet(
                    "invalid payload length",
                    source,
                    datagram_bytes,
                )
                continue

            samples_i16 = np.frombuffer(data, dtype="<i2")
            samples_f32 = samples_i16.astype(np.float32) / 32768.0

            now = time.monotonic()
            if self._rate_start_time is None:
                self._rate_start_time = now
            else:
                self._rate_samples += len(samples_f32)
                elapsed = now - self._rate_start_time
                if not self._rate_checked and elapsed >= 5.0:
                    self._report_stream_rate(samples_f32)

            self.ring_buffer.write(samples_f32)
            self.packets_received += 1
            if self.packets_received == 1:
                print("First audio packet received from ESP32!")

    def _report_stream_rate(self, latest_samples):
        elapsed = time.monotonic() - self._rate_start_time
        measured_sr = self._rate_samples / elapsed
        dc_offset = float(np.mean(latest_samples))
        err_ratio = abs(measured_sr - SAMPLE_RATE) / SAMPLE_RATE

        if err_ratio > 0.04:
            semitone_err = 12.0 * np.log2(SAMPLE_RATE / max(measured_sr, 1.0))
            print(
                f"\n[WARNING] Measured ESP32 stream rate is ~{measured_sr:.0f} samples/s "
                f"(expected {SAMPLE_RATE})! Keys will be shifted by {semitone_err:+.2f} semitones.\n"
                " -> Check mic_task.cpp sample_rate, stereo vs mono I2S channel_format, "
                "or 32-bit vs 16-bit I2S samples.\n"
            )
        else:
            print(
                f"[STREAM OK] Measured rate: ~{measured_sr:.0f} Hz | "
                f"Raw DC offset: {dc_offset:+.4f}"
            )
        self._rate_checked = True

    def stop(self):
        self.running = False
        self.sock.close()
        if self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2)
            if self._reader_thread.is_alive():
                _LOGGER.warning(
                    "UDP audio reader did not stop within 2 seconds"
                )
