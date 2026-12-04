"""File picker with drag-and-drop. Roadmap Chunk 7.2 task 1.

**FR-2 note:** accepting a dropped file here means reading its path, nothing
more. Nothing in this widget opens, launches, or previews the file -- the only
thing that ever touches the bytes is the static extractor, and
`scripts/check_execution_guard.py` covers `voxa/ui` precisely because an
interface is where "just open it for the user" is a tempting one-liner.

A dropped selection of several files is refused with a message rather than
silently scanning the first one: the scan view shows one result at a time, and
quietly ignoring four of five dropped files would be worse than saying so.
Directory scanning is `voxa scan-dir` on the CLI.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QFrame, QLabel, QSizePolicy, QVBoxLayout

from voxa.ui.gui.theme import BORDER, SURFACE_ALT, TEXT_MUTED

ACCEPTED_SUFFIXES = (".exe", ".dll")

PROMPT = "Drop a Windows .exe or .dll here, or click to browse"


class DropArea(QFrame):
    file_chosen = pyqtSignal(object)  # Path
    rejected = pyqtSignal(str)  # a user-facing reason

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        self._label = QLabel(PROMPT)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        layout.addWidget(self._label)

        self._style(active=False)

    def _style(self, active: bool) -> None:
        colour = "#1a73e8" if active else BORDER
        self.setStyleSheet(
            f"QFrame {{ border: 2px dashed {colour}; border-radius: 8px;"
            f"background-color: {SURFACE_ALT}; }}"
            f"QLabel {{ color: {TEXT_MUTED}; border: none; background: transparent; }}"
        )

    def set_prompt(self, text: str) -> None:
        self._label.setText(text)

    # -- drag and drop -----------------------------------------------------

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._style(active=True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        self._style(active=False)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        self._style(active=False)
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if not paths:
            self.rejected.emit("That does not look like a file on this computer.")
            return
        if len(paths) > 1:
            self.rejected.emit(
                f"{len(paths)} files were dropped. Drop one file at a time, or use "
                "`voxa scan-dir` to scan a whole folder."
            )
            return
        self._offer(paths[0])
        event.acceptProposedAction()

    # -- click to browse ---------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        if event.button() == Qt.MouseButton.LeftButton:
            self.browse()

    def browse(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a Windows executable",
            "",
            "Windows executables (*.exe *.dll);;All files (*)",
        )
        if chosen:
            self._offer(Path(chosen))

    def _offer(self, path: Path) -> None:
        """The suffix check is a courtesy, not a security boundary: the real
        decision is `voxa/core/validator.py`'s, which reads the file's actual
        header. Catching the obvious case here just gives a faster, clearer
        message than a round trip through the scanner."""
        if path.is_dir():
            self.rejected.emit(
                "That is a folder. Use `voxa scan-dir` on the command line to scan a folder."
            )
            return
        if not path.exists():
            self.rejected.emit(f"{path.name} no longer exists.")
            return
        if path.suffix.lower() not in ACCEPTED_SUFFIXES:
            self.rejected.emit(
                f"{path.name} is not a .exe or .dll. VOXA analyses Windows " "executables only."
            )
            return
        self.file_chosen.emit(path)


__all__ = ["ACCEPTED_SUFFIXES", "PROMPT", "DropArea"]
