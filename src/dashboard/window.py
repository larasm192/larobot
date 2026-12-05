"""Qt presentation for the read-only Larobot live monitor."""

import math
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ..audio.key_config import MIN_RMS
from ..integration.sensor_manager import SensorManager
from .state import MonitorState


_BACKGROUND = "#101318"
_CARD = "#191e26"
_GRID = "#303744"
_MUTED = "#8993a3"
_TEXT = "#eef2f8"
_TEAL = "#63dfc0"
_BLUE = "#83a9ff"
_AMBER = "#f3bd68"
_RED = "#fa7e83"


class HistoryChart(QWidget):
    """Small rolling chart painted directly by Qt."""

    def __init__(self, title, y_label, color, area=False, threshold=None):
        super().__init__()
        self.title = title
        self.y_label = y_label
        self.color = QColor(color)
        self.area = area
        self.threshold = threshold
        self.samples = ()
        self.now = time.monotonic()
        self.setMinimumHeight(220)
        self.setMinimumWidth(360)

    def set_samples(self, samples, now):
        self.samples = tuple(samples)
        self.now = now
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(
            QFontDatabase.systemFont(
                QFontDatabase.SystemFont.GeneralFont
            )
        )

        left, right, top, bottom = 58, 18, 38, 34
        plot = self.rect().adjusted(left, top, -right, -bottom)
        painter.setPen(QColor(_TEXT))
        painter.drawText(16, 23, self.title)
        painter.setPen(QColor(_MUTED))
        painter.drawText(16, 36, self.y_label)

        values = [
            value for _, value in self.samples
            if value is not None and math.isfinite(value)
        ]
        if self.area:
            y_min = 0.0
            y_max = max(
                max(values, default=0.0) * 1.15,
                (self.threshold or 0.0) * 2.0,
                0.001,
            )
        elif values:
            low, high = min(values), max(values)
            padding = max((high - low) * 0.15, 5.0)
            y_min, y_max = low - padding, high + padding
        else:
            y_min, y_max = 0.0, 1.0

        painter.setPen(QPen(QColor(_GRID), 1))
        for index in range(5):
            ratio = index / 4
            y = plot.bottom() - ratio * plot.height()
            painter.drawLine(plot.left(), round(y), plot.right(), round(y))
            label_value = y_min + ratio * (y_max - y_min)
            painter.setPen(QColor(_MUTED))
            painter.drawText(
                2,
                round(y) + 4,
                f"{label_value:.3f}" if self.area else f"{label_value:.0f}",
            )
            painter.setPen(QPen(QColor(_GRID), 1))

        for seconds_ago, label in ((60, "-60s"), (30, "-30s"), (0, "now")):
            x = plot.left() + (60 - seconds_ago) / 60 * plot.width()
            painter.drawLine(round(x), plot.top(), round(x), plot.bottom())
            painter.setPen(QColor(_MUTED))
            painter.drawText(round(x) - 16, self.height() - 8, label)
            painter.setPen(QPen(QColor(_GRID), 1))

        if self.threshold is not None and y_min <= self.threshold <= y_max:
            ratio = (self.threshold - y_min) / (y_max - y_min)
            y = plot.bottom() - ratio * plot.height()
            painter.setPen(QPen(QColor(_AMBER), 1, Qt.PenStyle.DashLine))
            painter.drawLine(plot.left(), round(y), plot.right(), round(y))

        def point_for(timestamp, value):
            x_ratio = max(0.0, min(1.0, (timestamp - self.now + 60) / 60))
            y_ratio = (value - y_min) / (y_max - y_min)
            return (
                plot.left() + x_ratio * plot.width(),
                plot.bottom() - y_ratio * plot.height(),
            )

        segments = []
        current_segment = []
        for timestamp, value in self.samples:
            if value is None or not math.isfinite(value):
                if current_segment:
                    segments.append(current_segment)
                    current_segment = []
                continue
            current_segment.append(point_for(timestamp, value))
        if current_segment:
            segments.append(current_segment)

        for segment in segments:
            if self.area:
                area_path = QPainterPath()
                area_path.moveTo(segment[0][0], plot.bottom())
                for x, y in segment:
                    area_path.lineTo(x, y)
                area_path.lineTo(segment[-1][0], plot.bottom())
                area_path.closeSubpath()
                fill = QColor(self.color)
                fill.setAlpha(48)
                painter.fillPath(area_path, fill)

            path = QPainterPath()
            path.moveTo(*segment[0])
            for point in segment[1:]:
                path.lineTo(*point)
            painter.setPen(QPen(self.color, 2))
            painter.drawPath(path)
            if len(segment) == 1:
                x, y = segment[0]
                painter.setBrush(self.color)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(round(x) - 3, round(y) - 3, 6, 6)
        _event.accept()


class LiveMonitorWindow(QWidget):
    """Dark-themed monitor that only reads shared sensor snapshots."""

    def __init__(
        self,
        sensor_manager: SensorManager,
        stop_event,
        confidence_cutoff=0.70,
    ):
        super().__init__()
        self.sensor_manager = sensor_manager
        self.stop_event = stop_event
        self.state = MonitorState(confidence_cutoff=confidence_cutoff)
        self.setWindowTitle("Larobot Live Monitor")
        self.resize(1040, 760)
        self.setMinimumSize(820, 640)
        self._build_ui()

        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _build_ui(self):
        self.setStyleSheet(
            f"""
            QWidget {{ background: {_BACKGROUND}; color: {_TEXT}; }}
            QFrame#card {{ background: {_CARD}; border: 1px solid #252c36;
                border-radius: 14px; }}
            QLabel#muted {{ color: {_MUTED}; }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        header = QHBoxLayout()
        branding = QVBoxLayout()
        brand = QLabel("LAROBOT")
        brand.setStyleSheet(f"color: {_TEAL}; font-size: 13px; font-weight: 700;")
        subtitle = QLabel("LIVE MONITOR")
        subtitle.setStyleSheet("font-size: 22px; font-weight: 600;")
        branding.addWidget(brand)
        branding.addWidget(subtitle)
        header.addLayout(branding)
        header.addStretch()
        self.connection_label = QLabel("WAITING")
        self.connection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.connection_label.setMinimumWidth(132)
        self.connection_label.setStyleSheet(
            f"color: {_MUTED}; border: 1px solid {_GRID};"
            "border-radius: 12px; padding: 8px 14px; font-weight: 700;"
        )
        header.addWidget(self.connection_label)
        root.addLayout(header)

        metrics = QGridLayout()
        metrics.setSpacing(16)
        bpm_card, bpm_layout = self._card()
        self.bpm_value = QLabel("--")
        self.bpm_value.setObjectName("bpmValue")
        self.bpm_value.setStyleSheet(
            f"font-size: 66px; font-weight: 600; color: {_BLUE};"
        )
        bpm_layout.addWidget(QLabel("TEMPO"))
        bpm_layout.addWidget(self.bpm_value)
        self.bpm_note = QLabel("Waiting for a tempo estimate")
        self.bpm_note.setObjectName("muted")
        bpm_layout.addWidget(self.bpm_note)
        self.confidence_label = QLabel("Confidence  --")
        self.confidence_label.setStyleSheet(f"color: {_MUTED}; font-size: 14px;")
        bpm_layout.addWidget(self.confidence_label)
        metrics.addWidget(bpm_card, 0, 0)

        rms_card, rms_layout = self._card()
        self.rms_value = QLabel("--")
        self.rms_value.setStyleSheet(
            f"font-size: 48px; font-weight: 600; color: {_TEAL};"
        )
        rms_layout.addWidget(QLabel("NORMALISED RMS"))
        rms_layout.addWidget(self.rms_value)
        self.activity_label = QLabel("Audio status unavailable")
        self.activity_label.setObjectName("muted")
        rms_layout.addWidget(self.activity_label)
        threshold_label = QLabel(f"Active at RMS ≥ {MIN_RMS:.4f}")
        threshold_label.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        rms_layout.addWidget(threshold_label)
        metrics.addWidget(rms_card, 0, 1)
        root.addLayout(metrics)

        self.bpm_chart = HistoryChart("Tempo history", "BPM", _BLUE)
        self.rms_chart = HistoryChart(
            "Audio energy history",
            "Normalised RMS",
            _TEAL,
            area=True,
            threshold=MIN_RMS,
        )
        root.addWidget(self._chart_card(self.bpm_chart))
        root.addWidget(self._chart_card(self.rms_chart))
        root.addStretch()

    @staticmethod
    def _card():
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(8)
        return frame, layout

    @staticmethod
    def _chart_card(chart):
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 8, 8, 4)
        layout.addWidget(chart)
        return frame

    def refresh(self):
        now = time.monotonic()
        view = self.state.update(self.sensor_manager.get_snapshot(), now)

        status_colors = {
            "LIVE": _TEAL,
            "STALE DATA": _AMBER,
            "NO SIGNAL": _RED,
            "WAITING": _MUTED,
        }
        color = status_colors[view.connection]
        self.connection_label.setText(view.connection)
        self.connection_label.setStyleSheet(
            f"color: {color}; border: 1px solid {color};"
            "border-radius: 12px; padding: 8px 14px; font-weight: 700;"
        )

        if view.bpm is None:
            self.bpm_value.setText("--")
            self.bpm_value.setStyleSheet(
                f"font-size: 66px; font-weight: 600; color: {_MUTED};"
            )
            self.bpm_note.setText("No recent tempo estimate")
            self.bpm_note.setStyleSheet(f"color: {_MUTED};")
        elif view.bpm_reliable:
            self.bpm_value.setText(f"{view.bpm:.0f}")
            self.bpm_value.setStyleSheet(
                f"font-size: 66px; font-weight: 600; color: {_BLUE};"
            )
            self.bpm_note.setText("BPM · confirmed")
            self.bpm_note.setStyleSheet(f"color: {_MUTED};")
        else:
            self.bpm_value.setText(f"{view.bpm:.0f}")
            self.bpm_value.setStyleSheet(
                f"font-size: 66px; font-weight: 600; color: {_AMBER};"
            )
            self.bpm_note.setText("LOW CONFIDENCE · tentative")
            self.bpm_note.setStyleSheet(f"color: {_AMBER};")

        if view.confidence is None:
            self.confidence_label.setText("Confidence  --")
        else:
            self.confidence_label.setText(
                f"Confidence  {view.confidence:.0%}"
            )

        self.rms_value.setText(
            "--" if view.rms is None else f"{view.rms:.5f}"
        )
        if view.connection != "LIVE":
            self.activity_label.setText("Audio activity unavailable")
            self.activity_label.setStyleSheet(f"color: {_MUTED};")
        elif view.active:
            self.activity_label.setText("AUDIO ACTIVE")
            self.activity_label.setStyleSheet(f"color: {_TEAL}; font-weight: 700;")
        else:
            self.activity_label.setText("AUDIO INACTIVE")
            self.activity_label.setStyleSheet(f"color: {_MUTED}; font-weight: 700;")

        self.bpm_chart.set_samples(self.state.bpm_history, now)
        self.rms_chart.set_samples(self.state.rms_history, now)

    def closeEvent(self, event):
        self.timer.stop()
        self.stop_event.set()
        event.accept()


def create_dashboard(sensor_manager, stop_event):
    """Create the Qt application and dashboard without starting its loop."""

    app = QApplication.instance()
    if app is None:
        app = QApplication(["Larobot Live Monitor"])
    app.setApplicationName("Larobot Live Monitor")
    window = LiveMonitorWindow(sensor_manager, stop_event)
    return app, window
