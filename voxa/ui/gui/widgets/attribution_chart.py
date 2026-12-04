"""Top-5 SHAP contributions as a horizontal bar chart. Roadmap Chunk 7.2 task 4.

**Deviation from the roadmap's suggested technology, stated rather than
hidden.** The chunk says "pyqtgraph or a Matplotlib canvas". This draws the bars
with `QPainter` instead, because:

- pyqtgraph is not a declared dependency of this project at all;
- Matplotlib *is* installed, but only as part of the optional `eda` extra used
  by the training notebooks. Promoting it to a core runtime dependency for five
  bars would add tens of megabytes to the PyInstaller build, and the roadmap
  itself flags heavy dependencies inside PyInstaller as the classic late risk
  for Phase 9 (§Integration dependencies to watch);
- five labelled bars is about sixty lines of painting, and a chart library's
  value is in the things this chart does not need -- axes, zooming, autoscaling,
  interaction.

The bars **diverge from a centre line** rather than growing from the left,
because SHAP values are signed and the sign is the whole point: a bar to the
right pushed the model toward ransomware, a bar to the left pushed it toward
benign. Growing every bar from the left would render magnitude and discard
direction, which is the more informative half.

Bars share one scale, set by the largest absolute value in the set, so the
lengths are comparable *within* a result. They are not comparable across
results, and the widget makes no claim that they are.
"""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget

from voxa.core.models.scan_result import ExplanationEntry
from voxa.ui.gui.theme import (
    BORDER,
    PUSHES_TOWARD_BENIGN,
    PUSHES_TOWARD_RANSOMWARE,
    TEXT_MUTED,
)

BAR_COLUMN_WIDTH = 150
BAR_HEIGHT = 16


class _BarCell(QWidget):
    """One signed bar, diverging from a centre line."""

    def __init__(self, value: float, scale: float, parent=None):
        super().__init__(parent)
        self._value = value
        # Guard against a degenerate all-zero set, where every bar would be a
        # division by zero rather than simply flat.
        self._scale = scale if scale > 0 else 1.0
        self.setFixedWidth(BAR_COLUMN_WIDTH)
        self.setMinimumHeight(BAR_HEIGHT + 6)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        direction = "increases" if value > 0 else "decreases"
        self.setAccessibleName(f"Contribution {value:+.4f}, {direction} the ransomware score")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width, height = self.width(), self.height()
        centre = width / 2
        half = (width / 2) - 1
        length = half * (abs(self._value) / self._scale)
        top = (height - BAR_HEIGHT) / 2

        if self._value >= 0:
            rect = QRectF(centre, top, max(length, 1.0), BAR_HEIGHT)
            colour = PUSHES_TOWARD_RANSOMWARE
        else:
            rect = QRectF(centre - max(length, 1.0), top, max(length, 1.0), BAR_HEIGHT)
            colour = PUSHES_TOWARD_BENIGN

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colour))
        painter.drawRect(rect)

        painter.setPen(QPen(QColor(BORDER), 1))
        painter.drawLine(int(centre), 0, int(centre), height)
        painter.end()


class AttributionChart(QWidget):
    """Shows the ranked attributions, each with its bar and its plain-English
    sentence. Rebuilt wholesale on `set_entries` -- five rows is far too few for
    incremental updates to be worth the bug surface."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setHorizontalSpacing(10)
        self._layout.setVerticalSpacing(6)
        self._layout.setColumnStretch(2, 1)
        self._entries: tuple[ExplanationEntry, ...] = ()
        self._empty = QLabel("No explanation available for this file.")
        self._empty.setStyleSheet(f"color: {TEXT_MUTED};")
        self._empty.hide()
        self._layout.addWidget(self._empty, 0, 0, 1, 3)

    @property
    def entries(self) -> tuple[ExplanationEntry, ...]:
        return self._entries

    def set_entries(self, entries: Sequence[ExplanationEntry]) -> None:
        self._clear()
        self._entries = tuple(entries)

        if not self._entries:
            # An error result has no explanation, and so does a scan run with
            # explanation disabled. Saying so beats an empty panel.
            self._empty.show()
            return
        self._empty.hide()

        scale = max(abs(entry.attribution_value) for entry in self._entries)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(max(self.font().pointSize() - 1, 7))

        for row, entry in enumerate(self._entries):
            name = QLabel(f"{entry.rank}. {entry.feature_name}")
            name.setFont(mono)
            name.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._layout.addWidget(name, row, 0)

            self._layout.addWidget(_BarCell(entry.attribution_value, scale), row, 1)

            # Task 4: "the plain-English sentence beside each". Already rendered
            # by voxa/core/explanations/templates.py and safe to show verbatim.
            sentence = QLabel(entry.rendered_text)
            sentence.setWordWrap(True)
            sentence.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self._layout.addWidget(sentence, row, 2)

    def _clear(self) -> None:
        for index in reversed(range(self._layout.count())):
            item = self._layout.itemAt(index)
            widget = item.widget() if item is not None else None
            if widget is not None and widget is not self._empty:
                self._layout.removeWidget(widget)
                widget.setParent(None)
                widget.deleteLater()
        self._entries = ()


__all__ = ["AttributionChart"]
