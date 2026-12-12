"""The history screen. Roadmap Chunk 7.3, FR-9.

Tasks 1-3, 5 and 6: a sortable, filterable table of past scans; clicking a row
reopens the full stored result without re-scanning; search by file name and by
SHA-256; delete and bulk-clear behind confirmation; aggregate statistics.

Two decisions worth stating:

**Filtering happens in SQL, not in the table model.** A `QSortFilterProxyModel`
over a loaded page would be less code, but it filters whatever happened to be
loaded -- so "show me the last 200 ransomware detections" would silently return
however many of the last 200 *scans* were detections. `ScanRepository.search`
takes the criteria instead, and the model holds the answer.

**Sorting happens in the model, not in SQL.** The opposite choice, for the
opposite reason: sorting reorders a set without changing which rows are in it, so
doing it client-side costs nothing and makes clicking a column header instant.

Reopening a row (task 2) needs no query at all: `search()` already returned
complete `ScanResult` objects, explanations and all, because that is what the
repository deals in. The "without re-scanning" requirement is satisfied by
construction rather than by remembering not to.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

from PyQt6.QtCore import QAbstractTableModel, QDate, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from voxa.core.models.scan_result import ScanResult
from voxa.services.report_service import write_json, write_pdf
from voxa.ui.formatters import format_size
from voxa.ui.gui.theme import GAP, PAD, TEXT_MUTED, verdict_color, verdict_word

ANY_VERDICT = "Any verdict"
DEFAULT_LIMIT = 500

COLUMNS = ("Scanned", "File", "Verdict", "Confidence", "XGBoost", "TabNet", "Size")


class HistoryModel(QAbstractTableModel):
    """Holds `ScanResult`s, not ORM rows -- the repository is the only thing that
    touches the ORM, and a table model that knew about `Scan` would make the
    schema impossible to change behind a migration."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._results: list[ScanResult] = []

    # -- Qt model interface ------------------------------------------------

    # `parent=None` rather than Qt's usual `parent=QModelIndex()` default: a
    # mutable-looking call in a default argument is a real footgun in general,
    # and Qt always passes the index positionally, so the default is only ever
    # used by our own code. A flat table has no parent indexes anyway -- a valid
    # parent means "children of a row", of which there are none.
    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802 - Qt's naming
        return 0 if parent is not None and parent.isValid() else len(self._results)

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802 - Qt's naming
        return 0 if parent is not None and parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole or orientation != Qt.Orientation.Horizontal:
            return None
        return COLUMNS[section]

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        result = self._results[index.row()]
        column = index.column()

        if role == Qt.ItemDataRole.DisplayRole:
            return self._display(result, column)
        if role == Qt.ItemDataRole.ForegroundRole and column == 2:
            return QColor(verdict_color(result.verdict))
        if role == Qt.ItemDataRole.TextAlignmentRole and column in (3, 4, 5, 6):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ToolTipRole:
            return result.file_path
        return None

    def _display(self, result: ScanResult, column: int) -> str:
        if column == 0:
            return result.scanned_at.isoformat(sep=" ", timespec="seconds")
        if column == 1:
            return result.file_name
        if column == 2:
            return verdict_word(result.verdict)
        # An error result's probabilities are placeholders, so they show as a
        # dash rather than as 0.0000, which would read as a measurement.
        if result.verdict == "error":
            return "—" if column in (3, 4, 5) else format_size(result.file_size)
        if column == 3:
            return f"{result.ensemble_confidence:.1%}"
        if column == 4:
            return f"{result.xgb_probability:.4f}"
        if column == 5:
            return f"{result.tabnet_probability:.4f}"
        return format_size(result.file_size)

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        """Sorts on the underlying value, not the rendered string -- otherwise
        "100.0 KB" would sort before "99 B" and 9.9% before 15.0%."""
        keys = {
            0: lambda r: r.scanned_at,
            1: lambda r: r.file_name.lower(),
            2: lambda r: r.verdict,
            3: lambda r: r.ensemble_confidence,
            4: lambda r: r.xgb_probability,
            5: lambda r: r.tabnet_probability,
            6: lambda r: r.file_size,
        }
        key = keys.get(column)
        if key is None:
            return
        self.layoutAboutToBeChanged.emit()
        self._results.sort(key=key, reverse=order == Qt.SortOrder.DescendingOrder)
        self.layoutChanged.emit()

    # -- content ----------------------------------------------------------

    def set_results(self, results: Sequence[ScanResult]) -> None:
        self.beginResetModel()
        self._results = list(results)
        self.endResetModel()

    def result_at(self, row: int) -> ScanResult | None:
        if 0 <= row < len(self._results):
            return self._results[row]
        return None

    @property
    def results(self) -> list[ScanResult]:
        return list(self._results)


class HistoryView(QWidget):
    """Takes a repository factory rather than a repository, because a session
    must not outlive the unit of work that opened it -- each refresh, delete and
    export opens its own."""

    result_opened = pyqtSignal(object)  # ScanResult

    def __init__(self, repository_factory, parent=None):
        super().__init__(parent)
        self._repository_factory = repository_factory
        self.model = HistoryModel(self)
        self._build()
        self.refresh()

    # -- construction -----------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, PAD, PAD, PAD)
        outer.setSpacing(GAP)

        # Task 3: search by file name and by SHA-256, in one box -- a 64-char hex
        # string is unmistakable, so making the user choose a mode would be
        # pointless ceremony.
        filters = QHBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search by file name, or paste a full SHA-256…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.returnPressed.connect(self.refresh)
        self.search_box.textChanged.connect(self.refresh)
        filters.addWidget(self.search_box, 1)

        self.verdict_box = QComboBox()
        self.verdict_box.addItem(ANY_VERDICT, None)
        for verdict in ("ransomware", "benign", "error"):
            self.verdict_box.addItem(verdict_word(verdict), verdict)
        self.verdict_box.currentIndexChanged.connect(self.refresh)
        filters.addWidget(self.verdict_box)
        outer.addLayout(filters)

        # Task 1: date-range filter. Off by default, because a date filter that
        # silently defaults to "the last week" hides history the user expects to
        # see on a screen whose whole purpose is showing it.
        dates = QHBoxLayout()
        self.date_filter_enabled = QCheckBox("Limit to dates")
        self.date_filter_enabled.toggled.connect(self._on_date_filter_toggled)
        dates.addWidget(self.date_filter_enabled)

        self.date_from = QDateEdit(QDate.currentDate().addDays(-30))
        self.date_to = QDateEdit(QDate.currentDate())
        for edit in (self.date_from, self.date_to):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setEnabled(False)
            edit.dateChanged.connect(self.refresh)
        dates.addWidget(QLabel("from"))
        dates.addWidget(self.date_from)
        dates.addWidget(QLabel("to"))
        dates.addWidget(self.date_to)
        dates.addStretch(1)
        outer.addLayout(dates)

        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        # Each of these is typed Optional because Qt can genuinely return null
        # for a view with no header or no selection model; a QTableView with a
        # model set has both, so they are bound once here rather than guarded at
        # every call site.
        vertical_header = self.table.verticalHeader()
        if vertical_header is not None:
            vertical_header.setVisible(False)
        horizontal_header = self.table.horizontalHeader()
        if horizontal_header is not None:
            horizontal_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(self._on_row_activated)
        self.selection = self.table.selectionModel()
        if self.selection is not None:
            self.selection.selectionChanged.connect(self._on_selection_changed)
        outer.addWidget(self.table, 1)

        # Task 6: aggregate statistics.
        self.stats_label = QLabel()
        self.stats_label.setStyleSheet(f"color: {TEXT_MUTED};")
        outer.addWidget(self.stats_label)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.export_json_button = QPushButton("Export JSON…")
        self.export_pdf_button = QPushButton("Export PDF…")
        self.delete_button = QPushButton("Delete")
        self.clear_button = QPushButton("Clear all history…")
        self.open_button.clicked.connect(self._open_selected)
        self.export_json_button.clicked.connect(self._export_json)
        self.export_pdf_button.clicked.connect(self._export_pdf)
        self.delete_button.clicked.connect(self._delete_selected)
        self.clear_button.clicked.connect(self._clear_all)
        for button in (
            self.open_button,
            self.export_json_button,
            self.export_pdf_button,
            self.delete_button,
        ):
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.clear_button)
        outer.addLayout(actions)

    def _on_date_filter_toggled(self, enabled: bool) -> None:
        self.date_from.setEnabled(enabled)
        self.date_to.setEnabled(enabled)
        self.refresh()

    # -- loading ----------------------------------------------------------

    def refresh(self) -> None:
        """Re-queries and repopulates. Cheap enough to call on every keystroke
        against a local SQLite file with indexes on `sha256` and `scanned_at`;
        if that ever stops being true, this is the one place to debounce."""
        query = self.search_box.text().strip()
        looks_like_hash = len(query) == 64 and all(c in "0123456789abcdefABCDEF" for c in query)

        since = until = None
        if self.date_filter_enabled.isChecked():
            since = datetime.combine(self.date_from.date().toPyDate(), datetime.min.time())
            # Inclusive of the whole end day: a user picking "to 3 October"
            # means through the end of the 3rd, not up to 00:00 on it.
            end_of_day = datetime.combine(self.date_to.date().toPyDate(), datetime.min.time())
            until = end_of_day + timedelta(days=1, microseconds=-1)

        with self._repository_factory() as repository:
            results = repository.search(
                limit=DEFAULT_LIMIT,
                verdict=self.verdict_box.currentData(),
                file_name=None if looks_like_hash or not query else query,
                sha256=query if looks_like_hash else None,
                since=since,
                until=until,
            )
            stats = repository.statistics()

        self.model.set_results(results)
        self._update_stats(stats, shown=len(results))
        self._on_selection_changed()

    def _update_stats(self, stats: dict, shown: int) -> None:
        total = int(stats["scans"])
        parts = [
            f"{shown} shown of {total} scan(s)",
            f"{int(stats['detections'])} detection(s)",
            f"{int(stats['failures'])} failed",
        ]
        if total > int(stats["failures"]):
            # Stated as excluding failures, because that is what it does and a
            # bare "average confidence" would invite the wrong reading.
            parts.append(
                f"average confidence {stats['average_confidence']:.1%} (scored files only)"
            )
        self.stats_label.setText("   ·   ".join(parts))
        self.clear_button.setEnabled(total > 0)

    # -- selection --------------------------------------------------------

    @property
    def selected_result(self) -> ScanResult | None:
        if self.selection is None:
            return None
        rows = self.selection.selectedRows()
        return self.model.result_at(rows[0].row()) if rows else None

    def _on_selection_changed(self, *_args) -> None:
        has_selection = self.selected_result is not None
        for button in (
            self.open_button,
            self.export_json_button,
            self.export_pdf_button,
            self.delete_button,
        ):
            button.setEnabled(has_selection)

    def _on_row_activated(self, index: QModelIndex) -> None:
        result = self.model.result_at(index.row())
        if result is not None:
            self.result_opened.emit(result)

    def _open_selected(self) -> None:
        """Task 2. The stored `ScanResult` is complete, explanations included, so
        nothing is re-scanned and nothing is re-queried."""
        result = self.selected_result
        if result is not None:
            self.result_opened.emit(result)

    # -- export (task 4) ---------------------------------------------------

    def _export_json(self) -> None:
        self._export(write_json, "JSON", "json")

    def _export_pdf(self) -> None:
        self._export(write_pdf, "PDF report", "pdf")

    def _export(self, writer, label: str, suffix: str) -> None:
        result = self.selected_result
        if result is None:
            return
        default = f"{Path(result.file_name).stem}_voxa.{suffix}"
        chosen, _ = QFileDialog.getSaveFileName(
            self, f"Export {label}", default, f"{label} (*.{suffix})"
        )
        if not chosen:
            return
        try:
            written = writer(result, Path(chosen))
        except OSError as exc:
            QMessageBox.warning(
                self, "Export failed", f"The file could not be written.\n\n{exc.strerror or exc}"
            )
            return
        self.stats_label.setText(f"Exported {written}")

    # -- deletion (task 5) -------------------------------------------------

    def _delete_selected(self) -> None:
        result = self.selected_result
        if result is None:
            return
        if not self._confirm(
            "Delete this scan?",
            f"{result.file_name}, scanned "
            f"{result.scanned_at.isoformat(sep=' ', timespec='seconds')}.\n\n"
            "This cannot be undone.",
        ):
            return
        with self._repository_factory() as repository:
            for scan_id in repository.ids_for([result]):
                repository.delete(scan_id)
        self.refresh()

    def _clear_all(self) -> None:
        with self._repository_factory() as repository:
            total = repository.count()
        if total == 0:
            return
        if not self._confirm(
            "Clear all scan history?",
            f"All {total} scan(s) and their stored features and explanations will be "
            "removed.\n\nThis cannot be undone.",
        ):
            return
        with self._repository_factory() as repository:
            repository.delete_all()
        self.refresh()

    def _confirm(self, title: str, body: str) -> bool:
        """Task 5's confirmation. `No` is the default button on purpose: these
        are irreversible, and a reflexive Enter should not destroy history."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(title)
        box.setInformativeText(body)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes


def repository_factory(db_path: Path | None):
    """A callable the view can invoke per unit of work. Separate from
    `open_repository` only to bind the path."""
    from voxa.db.session import open_repository

    def factory():
        return open_repository(db_path)

    return factory


__all__ = [
    "ANY_VERDICT",
    "COLUMNS",
    "DEFAULT_LIMIT",
    "HistoryModel",
    "HistoryView",
    "repository_factory",
]
