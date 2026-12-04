"""Scanning off the GUI thread. Roadmap Chunk 7.2 task 2.

The requirement is "run scanning on a `QThread` worker so the interface never
freezes". The non-obvious part is *what* has to move off the main thread: not
just the scan, but the **model load**. Constructing a `ScanService` builds the
inference engine, which reads an XGBoost booster, a TabNet archive, two
calibrators and a SHAP explainer from disk -- seconds of work, once per process.
If the service were built on the GUI thread and only `scan()` dispatched to the
worker, the window would freeze solid on the first scan and look responsive
forever after, which is the most confusing possible version of this bug. So the
worker builds the service inside `run()`, in its own thread, and reports
"Loading detection models" as a distinct stage.

The database session is opened in the worker thread too, because a SQLAlchemy
session is not safe to use from a thread other than the one that created it.

`ScanController` owns the thread lifecycle so no widget has to. Widgets connect
to its signals and call `start()`; everything about `QThread` stays here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal

from voxa.core.models.scan_result import ScanResult
from voxa.db.session import open_repository
from voxa.ui.messages import failure_message

# What the worker reports while it works. Separate stages matter because the
# first scan of a session is dominated by the model load, and a progress
# indicator that says "Scanning" for eight seconds reads as a hang.
STAGE_LOADING = "Loading detection models"
STAGE_SCANNING = "Analysing"

ServiceFactory = Callable[[Any], Any]


def default_service_factory(repository: Any) -> Any:
    """Imported lazily for the same reason the CLI does it: pulling in
    `voxa.services.scan_service` costs ~3s of torch and xgboost import, and the
    GUI must be on screen before that happens, not after."""
    from voxa.services.scan_service import ScanService

    return ScanService(repository=repository)


class ScanWorker(QObject):
    """Lives in the worker thread. Emits only immutable values (`ScanResult` is
    a frozen pydantic model, the rest are strings), so nothing crosses the
    thread boundary that either side could mutate underneath the other.

    `run()` is deliberately callable directly, without a thread, which is what
    lets the tests assert on the signal sequence synchronously as well as
    through a real `QThread`.
    """

    stage = pyqtSignal(str)
    completed = pyqtSignal(object)  # ScanResult
    failed = pyqtSignal(str, str)  # message, hint
    done = pyqtSignal()  # always last, whatever happened

    def __init__(
        self,
        path: Path,
        db_path: Path | None = None,
        service_factory: ServiceFactory = default_service_factory,
        save: bool = True,
    ):
        super().__init__()
        self._path = Path(path)
        self._db_path = db_path
        self._service_factory = service_factory
        self._save = save

    def run(self) -> None:
        try:
            if self._save:
                with open_repository(self._db_path) as repository:
                    self._scan(repository)
            else:
                self._scan(None)
        except Exception as exc:  # noqa: BLE001 - the boundary; nothing may escape
            # A worker thread that raises takes the signal chain with it and the
            # window waits forever on a completion that never comes. Every
            # failure becomes a `failed` signal with text from the same mapping
            # the CLI uses (voxa/ui/messages.py).
            failure = failure_message(exc)
            self.failed.emit(failure.message, failure.hint)
        finally:
            # In `finally` so the controller can always tear the thread down,
            # including after a failure.
            self.done.emit()

    def _scan(self, repository: Any) -> None:
        self.stage.emit(STAGE_LOADING)
        service = self._service_factory(repository)
        self.stage.emit(STAGE_SCANNING)
        result: ScanResult = service.scan(self._path)
        # A failed *file* is a normal `ScanResult` with verdict "error", not a
        # `failed` signal -- the view renders it as a result, and it is saved to
        # history like any other (Chunk 6.3 task 5).
        self.completed.emit(result)


class ScanController(QObject):
    """Thread lifecycle, so no widget has to own a `QThread`.

    One scan at a time: `start()` returns False if a scan is already running,
    rather than quietly queueing or spawning a second engine load. The view
    disables its controls while busy, so this is a guard against a race, not the
    primary mechanism.
    """

    stage = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str, str)
    finished = pyqtSignal()  # the thread is gone; controls may re-enable

    def __init__(
        self,
        db_path: Path | None = None,
        service_factory: ServiceFactory = default_service_factory,
        save: bool = True,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._db_path = db_path
        self._service_factory = service_factory
        self._save = save
        self._thread: QThread | None = None
        self._worker: ScanWorker | None = None

    @property
    def is_busy(self) -> bool:
        return self._thread is not None

    def start(self, path: Path) -> bool:
        if self.is_busy:
            return False

        thread = QThread()
        worker = ScanWorker(
            path,
            db_path=self._db_path,
            service_factory=self._service_factory,
            save=self._save,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.stage.connect(self.stage)
        worker.completed.connect(self.completed)
        worker.failed.connect(self.failed)
        # DirectConnection, and the reason is a deadlock that was reproduced
        # before this argument was added: `done` is emitted on the worker
        # thread, but `thread` belongs to the GUI thread, so the default
        # automatic connection *queues* `quit()` onto the GUI thread's event
        # loop. `closeEvent` then calls `wait()`, which blocks that very event
        # loop -- so `quit()` is never delivered, the worker's event loop never
        # exits, `wait()` burns its whole timeout and returns False, and Qt
        # aborts the process over a thread destroyed while still running. A
        # direct connection runs `quit()` on the worker thread itself, which
        # `QThread::quit` is documented to allow, and the wait returns at once.
        # The ignore is the PyQt6 stub's gap, not a lie: `pyqtBoundSignal.connect`
        # is typed as taking only a slot, while the runtime has always accepted a
        # connection type. Verified working -- the deadlock above is reproducible
        # without this argument and gone with it.
        worker.done.connect(  # type: ignore[call-arg]
            thread.quit, Qt.ConnectionType.DirectConnection
        )
        thread.finished.connect(self._cleanup)

        # Held on the instance so neither is garbage-collected mid-scan, which
        # would abort the thread and hang the window on a signal that never
        # arrives.
        self._thread = thread
        self._worker = worker
        thread.start()
        return True

    def _cleanup(self) -> None:
        thread, worker = self._thread, self._worker
        self._thread = None
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        self.finished.emit()

    def wait(self, timeout_ms: int = 30_000) -> bool:
        """Block until the running scan's thread exits. For application shutdown
        and for tests -- a view must never call this, since blocking the GUI
        thread is the freeze this whole module exists to prevent."""
        if self._thread is None:
            return True
        return self._thread.wait(timeout_ms)


__all__ = [
    "STAGE_LOADING",
    "STAGE_SCANNING",
    "ScanController",
    "ScanWorker",
    "ServiceFactory",
    "default_service_factory",
]
