"""A collapsible section. Roadmap Chunk 7.2 task 5.

Task 5 wants the suspicious-characteristics list and the full 23-feature table
in a collapsible section, and the chunk's Definition of Done wants all FR-8
fields for the primary result visible "without scrolling past the fold". Those
pull against each other, and collapsing is how they are both satisfied: the
verdict, confidence, both model scores and the explanation stay above the fold;
the 23-row table is one click away and starts closed.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QToolButton, QVBoxLayout, QWidget

from voxa.ui.gui.theme import TEXT_MUTED


class CollapsibleSection(QWidget):
    toggled_open = pyqtSignal(bool)

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title

        self._button = QToolButton()
        self._button.setText(title)
        self._button.setCheckable(True)
        self._button.setChecked(False)
        self._button.setStyleSheet(
            f"QToolButton {{ border: none; color: {TEXT_MUTED}; font-weight: bold; }}"
        )
        self._button.clicked.connect(self._on_clicked)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(16, 4, 0, 4)
        self._content.setVisible(False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        outer.addWidget(self._button)
        outer.addWidget(self._content)

        self._update_arrow()

    def add_widget(self, widget: QWidget) -> None:
        self._content_layout.addWidget(widget)

    @property
    def is_open(self) -> bool:
        return self._button.isChecked()

    def set_open(self, is_open: bool) -> None:
        self._button.setChecked(is_open)
        self._apply()

    def _on_clicked(self) -> None:
        self._apply()
        self.toggled_open.emit(self.is_open)

    def _apply(self) -> None:
        self._content.setVisible(self.is_open)
        self._update_arrow()

    def _update_arrow(self) -> None:
        marker = "▾" if self.is_open else "▸"
        self._button.setText(f"{marker}  {self._title}")


__all__ = ["CollapsibleSection"]
