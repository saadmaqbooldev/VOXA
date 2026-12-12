"""The application window. Roadmap Chunk 7.2 task 1.

Deliberately thin: it owns the window chrome, the `ScanController`'s lifetime
and the shutdown handshake, and hosts `ScanView`. Chunk 7.3's history view
becomes a second tab here, which is why the central widget is a `QTabWidget`
with one tab rather than the scan view directly -- adding the second tab should
not mean restructuring the window.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMainWindow, QMenu, QStatusBar, QTabWidget

from voxa.core.models.scan_result import ScanResult
from voxa.ui.gui.history_view import HistoryView, repository_factory
from voxa.ui.gui.scan_view import ScanView
from voxa.ui.gui.worker import ScanController, ServiceFactory, default_service_factory

WINDOW_TITLE = "VOXA — pre-execution ransomware triage"
# Tall enough that the verdict, confidence, both model scores and the
# explanation chart are all above the fold, which is the chunk's Definition of
# Done.
DEFAULT_SIZE = (960, 820)


class MainWindow(QMainWindow):
    def __init__(
        self,
        db_path: Path | None = None,
        service_factory: ServiceFactory = default_service_factory,
        save: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*DEFAULT_SIZE)

        self._controller = ScanController(
            db_path=db_path, service_factory=service_factory, save=save, parent=self
        )
        self.scan_view = ScanView(self._controller)
        self.scan_view.scan_completed.connect(self._on_scan_completed)

        # Chunk 7.3's history screen, as the second tab the one-tab QTabWidget
        # was built for.
        self.history_view = HistoryView(repository_factory(db_path))
        self.history_view.result_opened.connect(self._on_history_result_opened)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.scan_view, "Scan")
        self.tabs.addTab(self.history_view, "History")
        self.setCentralWidget(self.tabs)

        # Held on the instance rather than fetched through `statusBar()` /
        # `menuBar()` each time: those are typed as returning Optional, because
        # Qt genuinely can return null for a window that has none, and threading
        # an ignore comment through every call site to work around a bar we just
        # created ourselves is noise.
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready.")
        self._build_menu()

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()
        if menu_bar is None:  # pragma: no cover - QMainWindow always creates one
            return
        file_menu = QMenu("&File", self)
        menu_bar.addMenu(file_menu)

        open_action = QAction("&Open file…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.scan_view.browse)
        file_menu.addAction(open_action)

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _on_scan_completed(self, result: ScanResult) -> None:
        if result.verdict == "error":
            self.status.showMessage(f"{result.file_name} could not be analysed.")
        else:
            self.status.showMessage(
                f"{result.file_name}: {result.verdict} "
                f"({result.ensemble_confidence:.1%}) in {result.duration_ms:.0f} ms"
            )
        # The scan just wrote a row; a history tab still showing the previous
        # query would be stale the moment the user switched to it.
        self.history_view.refresh()

    def _on_history_result_opened(self, result: ScanResult) -> None:
        """Chunk 7.3 task 2: reopen a stored result in the scan view and bring
        that view forward, so "clicking a row" lands somewhere visible rather
        than silently updating a tab the user is not looking at."""
        self.scan_view.show_result(result)
        self.tabs.setCurrentWidget(self.scan_view)
        self.status.showMessage(
            f"Reopened {result.file_name} from history "
            f"({result.scanned_at.isoformat(sep=' ', timespec='seconds')})."
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's naming
        """Wait for a running scan's thread before the window goes away.
        Without this, Qt destroys the thread's parent mid-run and the process
        exits with a "QThread: Destroyed while thread is still running" abort --
        which looks like a crash to a user who simply closed the window during a
        scan."""
        self._controller.wait()
        super().closeEvent(event)


__all__ = ["DEFAULT_SIZE", "WINDOW_TITLE", "MainWindow"]
