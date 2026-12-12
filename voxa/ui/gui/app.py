"""Launching the desktop interface. Roadmap Chunk 7.2.

Kept apart from `main_window.py` so a test can build a window without ever
constructing a `QApplication` of its own (pytest-qt supplies one), and so the
CLI's `voxa gui` command has one obvious thing to call.
"""

from __future__ import annotations

import sys
from pathlib import Path

from voxa.ui.gui.worker import ServiceFactory, default_service_factory


def run_gui(
    db_path: Path | None = None,
    service_factory: ServiceFactory = default_service_factory,
    file_to_scan: Path | None = None,
) -> int:
    """Blocks until the window closes; returns the process exit code.

    PyQt6 is imported inside the function so that importing this module (which
    `voxa/ui/cli.py` does only when `voxa gui` is actually invoked) cannot fail
    on a machine without a Qt platform plugin. A headless server should still be
    able to run `voxa scan`.
    """
    from PyQt6.QtWidgets import QApplication

    from voxa.ui.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(db_path=db_path, service_factory=service_factory)
    window.show()

    if file_to_scan is not None:
        # `voxa gui path.exe` preselects but does not auto-scan: starting work
        # the user has not confirmed on a file they may have mistyped is the
        # wrong default for a tool that handles suspected malware.
        window.scan_view.select_file(file_to_scan)

    return app.exec()


__all__ = ["run_gui"]
