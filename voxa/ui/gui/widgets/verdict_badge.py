"""The prominent verdict badge. Roadmap Chunk 7.2 task 3.

"Prominent verdict badge with colour" -- but colour is never the only carrier:
the badge also states the verdict in words, because red/green is precisely the
distinction a red-green colour-blind user cannot make, and this is the single
most important fact on the screen.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel

from voxa.ui.gui.theme import verdict_background, verdict_color, verdict_word


class VerdictBadge(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.font()
        font.setPointSize(max(font.pointSize() + 8, 20))
        font.setBold(True)
        self.setFont(font)
        self.setMinimumHeight(64)
        self._verdict = "benign"
        self.set_verdict("benign")

    @property
    def verdict(self) -> str:
        return self._verdict

    def set_verdict(self, verdict: str) -> None:
        self._verdict = verdict
        self.setText(verdict_word(verdict))
        self.setStyleSheet(
            f"color: {verdict_color(verdict)};"
            f"background-color: {verdict_background(verdict)};"
            f"border: 2px solid {verdict_color(verdict)};"
            "border-radius: 6px; padding: 10px;"
        )
        # Screen readers and tooltips get the same fact as the colour conveys.
        self.setAccessibleName(f"Verdict: {verdict_word(verdict)}")


__all__ = ["VerdictBadge"]
