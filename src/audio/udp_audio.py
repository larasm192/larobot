import socket
import threading
import time

import numpy as np

from .key_config import SAMPLE_RATE, UDP_PORT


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

    def __init__(self, port=UDP_PORT, ring_buffer=None):
        if ring_buffer is None:
            ring_buffer = AudioRingBuffer(SAMPLE_RATE * 8)
        self.ring_buffer = ring_buffer
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(1.0)
        self.running = True
        self.packets_received = 0
        self._rate_start_time = None
        self._rate_samples = 0
        self._rate_checked = False
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        print(f"Listening for UDP audio on port {UDP_PORT}...")
        while self.running:
            try:
                data, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) < 2:
                continue

            if len(data) % 2 != 0:
                data = data[:-1]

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
