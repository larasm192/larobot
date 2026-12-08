import csv
import logging
import os
import queue
import socket
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .key_config import SAMPLE_RATE, UDP_PORT


_LOGGER = logging.getLogger(__name__)
_DIAGNOSTIC_WINDOW_SECONDS = 1.0
_AUDIO_SENDER_IP = "192.168.1.62"
_MIN_AUDIO_DATAGRAM_BYTES = 2
_MAX_AUDIO_DATAGRAM_BYTES = 512 * 2
_REJECTION_LOG_INTERVAL = 100
_DIAGNOSTIC_FIELDS = (
    "capture_id",
    "arrival_monotonic_ns",
    "arrival_interval_ns",
    "source_ip",
    "source_port",
    "datagram_bytes",
    "discarded_trailing_byte",
    "decoded_samples",
    "min_int16",
    "max_int16",
    "mean_int16",
    "mean_normalized",
    "packet_rms_normalized",
    "ring_samples_received_total",
    "ring_samples_available",
    "ring_capacity_samples",
    "ring_full",
    "rolling_window_samples",
    "rolling_window_ready",
    "rolling_window_rms_normalized",
    "dropped_diagnostic_records",
)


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

    def diagnostic_snapshot(self, seconds):
        """Return buffer counts and a copy of the latest diagnostic window."""

        with self._lock:
            total_samples = self.samples_written
            available_samples = min(total_samples, self._max_samples)
            requested_samples = int(seconds * SAMPLE_RATE)
            window_samples = min(available_samples, requested_samples)

            if window_samples:
                audio = self._buffer[-window_samples:].copy()
            else:
                audio = np.empty(0, dtype=np.float32)

            return (
                total_samples,
                available_samples,
                self._max_samples,
                audio,
            )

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
        diagnostics_path=None,
        diagnostics_enabled=None,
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
        self._last_packet_arrival_ns = None
        if diagnostics_enabled is None:
            diagnostics_enabled = (
                os.environ.get("LAROBOT_AUDIO_DIAGNOSTICS", "1") != "0"
            )

        self._capture_id = uuid.uuid4().hex
        self._diagnostic_queue = None
        self._diagnostic_thread = None
        self._diagnostic_file = None
        self._diagnostic_dropped_records = 0
        self._diagnostics_failed = threading.Event()
        if diagnostics_enabled:
            if diagnostics_path is None:
                diagnostics_path = os.environ.get(
                    "LAROBOT_AUDIO_DIAGNOSTICS_CSV",
                    "audio_packet_diagnostics.csv",
                )
            try:
                self._start_diagnostics(diagnostics_path)
            except OSError:
                self.sock.close()
                raise

        self._reader_thread = threading.Thread(
            target=self._reader,
            name="UDPAudioReceiver",
            daemon=True,
        )
        self._reader_thread.start()

    def _start_diagnostics(self, diagnostics_path):
        path = Path(diagnostics_path)
        file_is_empty = not path.exists() or path.stat().st_size == 0
        self._diagnostic_file = path.open(
            "a",
            newline="",
            encoding="utf-8",
        )
        self._diagnostic_writer = csv.DictWriter(
            self._diagnostic_file,
            fieldnames=_DIAGNOSTIC_FIELDS,
        )
        if file_is_empty:
            self._diagnostic_writer.writeheader()
            self._diagnostic_file.flush()

        self._diagnostic_queue = queue.Queue(maxsize=1024)
        self._diagnostic_thread = threading.Thread(
            target=self._write_diagnostics,
            name="AudioDiagnosticsWriter",
            daemon=True,
        )
        self._diagnostic_thread.start()

    def _write_diagnostics(self):
        rows_since_flush = 0
        try:
            while True:
                record = self._diagnostic_queue.get()
                if record is None:
                    break
                self._diagnostic_writer.writerow(record)
                rows_since_flush += 1
                if rows_since_flush >= 32:
                    self._diagnostic_file.flush()
                    rows_since_flush = 0
            self._diagnostic_file.flush()
        except OSError:
            _LOGGER.exception("Audio packet diagnostics CSV write failed")
            self._diagnostics_failed.set()
        finally:
            self._diagnostic_file.close()

    def _record_diagnostics(
        self,
        arrival_monotonic_ns,
        arrival_interval_ns,
        source,
        datagram_bytes,
        samples_i16=None,
        samples_f32=None,
        discarded_trailing_byte=False,
    ):
        if (
            self._diagnostic_queue is None
            or self._diagnostics_failed.is_set()
        ):
            return

        total_samples, available_samples, capacity, window = (
            self.ring_buffer.diagnostic_snapshot(
                _DIAGNOSTIC_WINDOW_SECONDS
            )
        )
        rolling_rms = (
            float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
            if window.size
            else None
        )

        if samples_i16 is not None and samples_i16.size:
            record = {
                "decoded_samples": int(samples_i16.size),
                "min_int16": int(np.min(samples_i16)),
                "max_int16": int(np.max(samples_i16)),
                "mean_int16": float(np.mean(samples_i16, dtype=np.float64)),
                "mean_normalized": float(
                    np.mean(samples_f32, dtype=np.float64)
                ),
                "packet_rms_normalized": float(
                    np.sqrt(
                        np.mean(
                            np.square(samples_f32, dtype=np.float64)
                        )
                    )
                ),
            }
        else:
            record = {
                "decoded_samples": 0,
                "min_int16": None,
                "max_int16": None,
                "mean_int16": None,
                "mean_normalized": None,
                "packet_rms_normalized": None,
            }

        record.update({
            "capture_id": self._capture_id,
            "arrival_monotonic_ns": arrival_monotonic_ns,
            "arrival_interval_ns": arrival_interval_ns,
            "source_ip": source[0],
            "source_port": source[1],
            "datagram_bytes": datagram_bytes,
            "discarded_trailing_byte": discarded_trailing_byte,
            "ring_samples_received_total": total_samples,
            "ring_samples_available": available_samples,
            "ring_capacity_samples": capacity,
            "ring_full": available_samples == capacity,
            "rolling_window_samples": int(window.size),
            "rolling_window_ready": (
                window.size
                >= int(_DIAGNOSTIC_WINDOW_SECONDS * SAMPLE_RATE)
            ),
            "rolling_window_rms_normalized": rolling_rms,
            "dropped_diagnostic_records": (
                self._diagnostic_dropped_records
            ),
        })

        try:
            self._diagnostic_queue.put_nowait(record)
        except queue.Full:
            self._diagnostic_dropped_records += 1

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

            arrival_monotonic_ns = time.monotonic_ns()
            arrival_interval_ns = (
                None
                if self._last_packet_arrival_ns is None
                else arrival_monotonic_ns - self._last_packet_arrival_ns
            )
            self._last_packet_arrival_ns = arrival_monotonic_ns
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
            self._record_diagnostics(
                arrival_monotonic_ns,
                arrival_interval_ns,
                source,
                datagram_bytes,
                samples_i16,
                samples_f32,
            )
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

        if (
            self._diagnostic_thread is not None
            and self._diagnostic_thread.is_alive()
        ):
            while (
                self._diagnostic_thread.is_alive()
                and not self._diagnostics_failed.is_set()
            ):
                try:
                    self._diagnostic_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue
            self._diagnostic_thread.join(timeout=5)
            if self._diagnostic_thread.is_alive():
                _LOGGER.error(
                    "Audio diagnostics writer did not stop within 5 seconds"
                )
