"""Calibrated confidence as a labelled gauge. Roadmap Chunk 7.2 task 3.

Drawn rather than assembled from a `QProgressBar` for one reason: the gauge has
to show **where the decision threshold is**. VOXA's operating threshold is
0.7358, not a half, so a bare 62% bar looks like "probably ransomware" to anyone
who assumes the usual midpoint, when in fact it is a benign verdict. The tick
mark is what makes the verdict and the number agree to the eye.

The word "calibrated" is in the label on purpose: this is a calibrated
probability (Chunk 4.3 task 1), not a raw model score, and the distinction is
the reason the number can be read as a likelihood at all.
"""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from voxa.ui.gui.theme import BORDER, SURFACE_ALT, TEXT_MUTED, verdict_color

TRACK_HEIGHT = 18
LABEL_GAP = 6


class ConfidenceGauge(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0.0
        self._threshold: float | None = None
        self._verdict = "benign"
        self._enabled = True
        self.setMinimumHeight(TRACK_HEIGHT + 34)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, value: float, verdict: str, threshold: float | None = None) -> None:
        """`threshold` is optional because a `ScanResult` does not carry it --
        it lives on the bundle. When it is unknown the tick is simply omitted
        rather than guessed at, since a tick in the wrong place would be worse
        than none."""
        self._value = max(0.0, min(1.0, float(value)))
        self._verdict = verdict
        self._threshold = threshold
        self._enabled = True
        self.setAccessibleName(f"Calibrated confidence {self._value:.1%}")
        self.update()

    def clear(self) -> None:
        """For an error result: there is no confidence to report, and drawing an
        empty bar labelled 0.0% would read as "certainly benign" rather than
        "unknown"."""
        self._enabled = False
        self._value = 0.0
        self.setAccessibleName("Confidence unavailable")
        self.update()

    @property
    def value(self) -> float:
        return self._value

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        label_font = QFont(self.font())
        label_font.setPointSize(max(label_font.pointSize() - 1, 7))

        width = self.width()
        track = QRectF(0, 18, width, TRACK_HEIGHT)

        painter.setPen(QPen(QColor(BORDER)))
        painter.setBrush(QColor(SURFACE_ALT))
        painter.drawRoundedRect(track, 4, 4)

        if self._enabled and self._value > 0:
            filled = QRectF(track)
            filled.setWidth(max(track.width() * self._value, 2.0))
            painter.setBrush(QColor(verdict_color(self._verdict)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(filled, 4, 4)

        painter.setFont(label_font)
        painter.setPen(QColor(TEXT_MUTED))
        caption = (
            f"Calibrated confidence  {self._value:.1%}"
            if self._enabled
            else "Calibrated confidence  unavailable"
        )
        painter.drawText(QRectF(0, 0, width, 16), Qt.AlignmentFlag.AlignLeft, caption)

        if self._enabled and self._threshold is not None:
            x = width * max(0.0, min(1.0, self._threshold))
            painter.setPen(QPen(QColor(TEXT_MUTED), 2, Qt.PenStyle.DashLine))
            painter.drawLine(int(x), 14, int(x), int(track.bottom() + 4))
            painter.setPen(QColor(TEXT_MUTED))
            painter.drawText(
                QRectF(max(0.0, x - 60), track.bottom() + LABEL_GAP, 120, 14),
                Qt.AlignmentFlag.AlignHCenter,
                f"threshold {self._threshold:.2f}",
            )
        painter.end()


__all__ = ["ConfidenceGauge"]
