"""The history screen. Roadmap Chunk 7.3, FR-9.

Validation criteria from the chunk, each covered below: "scan 20 fixtures,
confirm all 20 appear with correct data" (`test_all_twenty_scans_appear...`),
"reopened results match the original exactly"
(`test_reopening_a_row_yields_the_identical_stored_result`), and "generated PDF
opens and contains every required field" — that last one lives in
`tests/unit/test_report_service.py`, where the PDF can be read back without a
display, and what is tested here is that the view's export button reaches it.

Every test gets a real temporary SQLite file populated through the real
repository. Nothing is mocked at the persistence layer, because this screen's
whole job is showing what is actually stored.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("pytestqt", reason="pytest-qt is required for the GUI tests")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from voxa.core.features.spec import FEATURE_NAMES  # noqa: E402
from voxa.db.session import open_repository  # noqa: E402
from voxa.testing.fakes import (  # noqa: E402
    FakeScanService,
    fake_error_result,
    fake_ransomware_result,
    fake_scan_result,
)
from voxa.ui.gui.history_view import (  # noqa: E402
    ANY_VERDICT,
    COLUMNS,
    HistoryModel,
    HistoryView,
    repository_factory,
)
from voxa.ui.gui.main_window import MainWindow  # noqa: E402

BASE = datetime(2026, 9, 1, 10, 0, 0)


def _populate(db: Path, count: int = 20) -> list:
    """20 scans, mixed verdicts, one per day -- the chunk's "scan 20 fixtures"
    criterion, with the fake service standing in for the scanner so the data is
    deterministic."""
    saved = []
    with open_repository(db) as repository:
        for index in range(count):
            when = BASE + timedelta(days=index)
            if index % 5 == 0:
                result = fake_ransomware_result(
                    file_name=f"locker{index}.exe", sha256=f"{index:064d}", scanned_at=when
                )
            elif index % 7 == 0:
                result = fake_error_result(
                    file_name=f"broken{index}.exe", sha256=f"{index:064d}", scanned_at=when
                )
            else:
                result = fake_scan_result(
                    file_name=f"app{index}.exe", sha256=f"{index:064d}", scanned_at=when
                )
            repository.save(result)
            saved.append(result)
    return saved


@pytest.fixture
def db(tmp_path) -> Path:
    return tmp_path / "history.db"


@pytest.fixture
def populated(db) -> list:
    return _populate(db)


@pytest.fixture
def view(qtbot, db, populated) -> HistoryView:
    v = HistoryView(repository_factory(db))
    qtbot.addWidget(v)
    v.show()
    return v


@pytest.fixture
def empty_view(qtbot, db) -> HistoryView:
    v = HistoryView(repository_factory(db))
    qtbot.addWidget(v)
    v.show()
    return v


def _select(view: HistoryView, row: int) -> None:
    view.table.selectRow(row)


# -- task 1: the table ------------------------------------------------------


def test_all_twenty_scans_appear_with_correct_data(view, populated):
    """The chunk's own criterion. Checked field by field against what was saved,
    not just by row count."""
    assert view.model.rowCount() == 20
    assert view.model.columnCount() == len(COLUMNS)

    shown = {r.sha256: r for r in view.model.results}
    assert len(shown) == 20
    for original in populated:
        stored = shown[original.sha256]
        assert stored.file_name == original.file_name
        assert stored.verdict == original.verdict
        assert stored.ensemble_confidence == pytest.approx(original.ensemble_confidence)
        assert stored.xgb_probability == pytest.approx(original.xgb_probability)
        assert stored.scanned_at == original.scanned_at


def test_the_table_has_the_columns_the_chunk_names(view):
    """Task 1: "date, file name, verdict, confidence"."""
    headers = [
        view.model.headerData(i, Qt.Orientation.Horizontal) for i in range(view.model.columnCount())
    ]
    assert headers[:4] == ["Scanned", "File", "Verdict", "Confidence"]


def test_rows_arrive_newest_first(view):
    timestamps = [r.scanned_at for r in view.model.results]
    assert timestamps == sorted(timestamps, reverse=True)


def test_an_error_rows_probabilities_render_as_dashes_not_zeros(view):
    """Those zeros are documented placeholders; "0.0000" in a confidence column
    would be read as a measurement."""
    row = next(i for i, r in enumerate(view.model.results) if r.verdict == "error")
    for column in (3, 4, 5):
        cell = view.model.data(view.model.index(row, column), Qt.ItemDataRole.DisplayRole)
        assert "0.0" not in cell
    size_cell = view.model.data(view.model.index(row, 6), Qt.ItemDataRole.DisplayRole)
    assert "KB" in size_cell or "B" in size_cell


def test_the_verdict_column_is_coloured(view):
    row = next(i for i, r in enumerate(view.model.results) if r.verdict == "ransomware")
    colour = view.model.data(view.model.index(row, 2), Qt.ItemDataRole.ForegroundRole)
    assert colour is not None


def test_the_full_path_is_available_as_a_tooltip(view):
    tooltip = view.model.data(view.model.index(0, 1), Qt.ItemDataRole.ToolTipRole)
    assert tooltip == view.model.results[0].file_path


# -- task 1: sorting --------------------------------------------------------


def test_sorting_by_confidence_is_numeric_not_lexical(view):
    view.model.sort(3, Qt.SortOrder.AscendingOrder)
    values = [r.ensemble_confidence for r in view.model.results]
    assert values == sorted(values)
    view.model.sort(3, Qt.SortOrder.DescendingOrder)
    assert [r.ensemble_confidence for r in view.model.results] == sorted(values, reverse=True)


def test_sorting_by_size_is_numeric_not_by_rendered_string(view):
    """Sorting the displayed text would put "100.0 KB" before "99 B"."""
    view.model.sort(6, Qt.SortOrder.AscendingOrder)
    sizes = [r.file_size for r in view.model.results]
    assert sizes == sorted(sizes)


def test_sorting_by_file_name_is_case_insensitive(view):
    view.model.sort(1, Qt.SortOrder.AscendingOrder)
    names = [r.file_name.lower() for r in view.model.results]
    assert names == sorted(names)


def test_sorting_an_unknown_column_is_ignored_rather_than_raising():
    model = HistoryModel()
    model.set_results([fake_scan_result()])
    model.sort(99)
    assert model.rowCount() == 1


# -- task 1: filtering ------------------------------------------------------


def test_filtering_by_verdict_narrows_the_table(view):
    view.verdict_box.setCurrentIndex(view.verdict_box.findData("ransomware"))
    assert view.model.rowCount() == 4
    assert all(r.verdict == "ransomware" for r in view.model.results)


def test_clearing_the_verdict_filter_restores_every_row(view):
    view.verdict_box.setCurrentIndex(view.verdict_box.findData("error"))
    assert view.model.rowCount() < 20
    view.verdict_box.setCurrentIndex(view.verdict_box.findText(ANY_VERDICT))
    assert view.model.rowCount() == 20


def test_the_date_filter_is_off_by_default(view):
    """A date filter silently defaulting to "the last week" would hide history on
    the one screen whose purpose is showing it."""
    assert view.date_filter_enabled.isChecked() is False
    assert view.model.rowCount() == 20
    assert not view.date_from.isEnabled()


def test_enabling_the_date_filter_restricts_the_range(view):
    from PyQt6.QtCore import QDate

    view.date_from.setDate(QDate(2026, 9, 1))
    view.date_to.setDate(QDate(2026, 9, 5))
    view.date_filter_enabled.setChecked(True)

    assert view.date_from.isEnabled()
    assert view.model.rowCount() == 5
    assert all(r.scanned_at < datetime(2026, 9, 6) for r in view.model.results)


def test_the_date_range_includes_the_whole_end_day(view):
    """Picking "to 1 September" means through the end of the 1st, not up to
    00:00 on it -- otherwise a scan at 10:00 that day vanishes."""
    from PyQt6.QtCore import QDate

    view.date_from.setDate(QDate(2026, 9, 1))
    view.date_to.setDate(QDate(2026, 9, 1))
    view.date_filter_enabled.setChecked(True)
    assert view.model.rowCount() == 1


# -- task 3: search --------------------------------------------------------


def test_searching_by_file_name_matches_a_substring(view):
    view.search_box.setText("locker")
    assert view.model.rowCount() == 4
    assert all("locker" in r.file_name for r in view.model.results)


def test_searching_by_file_name_ignores_case(view):
    view.search_box.setText("LOCKER")
    assert view.model.rowCount() == 4


def test_pasting_a_full_sha256_finds_that_one_scan(view):
    """A 64-char hex string is unmistakable, so the single search box switches
    mode on its own rather than making the user choose."""
    view.search_box.setText(f"{5:064d}")
    assert view.model.rowCount() == 1
    assert view.model.results[0].file_name == "locker5.exe"


def test_a_hash_search_is_not_treated_as_a_file_name_substring(view):
    view.search_box.setText(f"{3:064d}")
    assert view.model.rowCount() == 1
    assert view.model.results[0].sha256 == f"{3:064d}"


def test_clearing_the_search_restores_every_row(view):
    view.search_box.setText("locker")
    view.search_box.setText("")
    assert view.model.rowCount() == 20


def test_a_search_matching_nothing_shows_an_empty_table(view):
    view.search_box.setText("no-such-file-anywhere")
    assert view.model.rowCount() == 0


def test_search_and_verdict_filter_combine(view):
    view.search_box.setText("app")
    view.verdict_box.setCurrentIndex(view.verdict_box.findData("benign"))
    assert view.model.rowCount() > 0
    assert all("app" in r.file_name and r.verdict == "benign" for r in view.model.results)


# -- task 2: reopening a row -----------------------------------------------


def test_reopening_a_row_yields_the_identical_stored_result(view, populated):
    """The chunk's criterion: "reopened results match the original exactly"."""
    opened: list = []
    view.result_opened.connect(opened.append)

    _select(view, 0)
    view._open_selected()

    assert len(opened) == 1
    newest = max(populated, key=lambda r: r.scanned_at)
    assert opened[0] == newest


def test_reopening_carries_the_explanation_and_all_23_features(view):
    opened: list = []
    view.result_opened.connect(opened.append)
    row = next(i for i, r in enumerate(view.model.results) if r.verdict != "error")
    _select(view, row)
    view._open_selected()

    assert len(opened[0].explanations) > 0
    assert len(opened[0].features) == len(FEATURE_NAMES)


def test_double_clicking_a_row_reopens_it(view):
    opened: list = []
    view.result_opened.connect(opened.append)
    view._on_row_activated(view.model.index(2, 0))
    assert len(opened) == 1


def test_opening_with_nothing_selected_does_nothing(empty_view):
    opened: list = []
    empty_view.result_opened.connect(opened.append)
    empty_view._open_selected()
    assert opened == []


def test_reopening_does_not_rescan_the_file(view, monkeypatch):
    """ "Without re-scanning" is satisfied by construction -- the stored result is
    complete -- but a future refactor could break it, so the extractor is booby
    trapped."""
    import voxa.core.features as features

    def explode(*_args, **_kwargs):
        raise AssertionError("reopening a stored scan must not touch the file")

    monkeypatch.setattr(features, "extract_features", explode)
    _select(view, 0)
    view._open_selected()


# -- task 6: statistics ----------------------------------------------------


def test_statistics_report_scans_detections_and_failures(view):
    text = view.stats_label.text()
    assert "20 shown of 20 scan(s)" in text
    assert "4 detection(s)" in text
    assert "failed" in text


def test_statistics_label_the_average_as_excluding_failures(view):
    assert "scored files only" in view.stats_label.text()


def test_statistics_count_the_whole_history_not_the_filtered_page(view):
    """ "Scans run" is a property of the history, not of the current filter, so
    narrowing the table must not make the total shrink."""
    view.verdict_box.setCurrentIndex(view.verdict_box.findData("ransomware"))
    text = view.stats_label.text()
    assert "4 shown of 20 scan(s)" in text


def test_statistics_on_an_empty_history_omit_the_average(empty_view):
    text = empty_view.stats_label.text()
    assert "0 shown of 0 scan(s)" in text
    assert "average confidence" not in text


# -- task 5: delete and bulk clear -----------------------------------------


def _answer(monkeypatch, button) -> list[QMessageBox]:
    """Intercepts the confirmation dialog, recording the box so a test can
    inspect what the user was actually asked."""
    boxes: list[QMessageBox] = []

    def fake_exec(self):
        boxes.append(self)
        return button

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    return boxes


def test_deleting_a_row_asks_first_and_removes_it_on_yes(view, monkeypatch, db):
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    _select(view, 0)
    doomed = view.selected_result

    view._delete_selected()

    assert boxes, "deletion must be confirmed"
    assert view.model.rowCount() == 19
    with open_repository(db) as repository:
        assert repository.count() == 19
        assert repository.search_by_hash(doomed.sha256) == []


def test_declining_the_confirmation_keeps_the_row(view, monkeypatch, db):
    _answer(monkeypatch, QMessageBox.StandardButton.No)
    _select(view, 0)
    view._delete_selected()

    assert view.model.rowCount() == 20
    with open_repository(db) as repository:
        assert repository.count() == 20


def test_the_confirmation_defaults_to_no(view, monkeypatch):
    """These are irreversible; a reflexive Enter should not destroy history."""
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.No)
    _select(view, 0)
    view._delete_selected()
    # `defaultButton()` returns the QPushButton; `standardButton()` maps it back
    # to the enum.
    box = boxes[0]
    assert box.standardButton(box.defaultButton()) == QMessageBox.StandardButton.No


def test_the_confirmation_names_what_will_be_deleted(view, monkeypatch):
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.No)
    _select(view, 0)
    expected = view.selected_result.file_name
    view._delete_selected()
    assert expected in boxes[0].informativeText()
    assert "cannot be undone" in boxes[0].informativeText()


def test_clearing_all_history_asks_first_and_empties_it(view, monkeypatch, db):
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    view._clear_all()

    assert boxes and "20" in boxes[0].informativeText()
    assert view.model.rowCount() == 0
    with open_repository(db) as repository:
        assert repository.count() == 0


def test_declining_the_bulk_clear_keeps_everything(view, monkeypatch, db):
    _answer(monkeypatch, QMessageBox.StandardButton.No)
    view._clear_all()
    assert view.model.rowCount() == 20
    with open_repository(db) as repository:
        assert repository.count() == 20


def test_clearing_an_empty_history_does_not_even_ask(empty_view, monkeypatch):
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    empty_view._clear_all()
    assert boxes == []


def test_deleting_with_nothing_selected_does_nothing(empty_view, monkeypatch):
    boxes = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    empty_view._delete_selected()
    assert boxes == []


# -- task 4: export from the view ------------------------------------------


def test_exporting_json_writes_a_reparseable_file(view, monkeypatch, tmp_path):
    import json

    from voxa.core.models.scan_result import ScanResult

    target = tmp_path / "exported.json"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), ""))
    )
    _select(view, 0)
    expected = view.selected_result

    view._export_json()

    assert target.exists()
    assert ScanResult.model_validate(json.loads(target.read_text(encoding="utf-8"))) == expected


def test_exporting_pdf_writes_a_valid_single_page_report(view, monkeypatch, tmp_path):
    pypdf = pytest.importorskip("pypdf")

    target = tmp_path / "exported.pdf"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), ""))
    )
    row = next(i for i, r in enumerate(view.model.results) if r.verdict == "ransomware")
    _select(view, row)
    expected = view.selected_result

    view._export_pdf()

    assert target.read_bytes().startswith(b"%PDF-")
    text = " ".join(pypdf.PdfReader(target).pages[0].extract_text().split())
    assert expected.file_name in text
    assert "RANSOMWARE" in text


def test_the_suggested_export_name_is_based_on_the_scanned_file(view, monkeypatch, tmp_path):
    captured: list[str] = []

    def fake_save(parent, caption, default, filter_):
        captured.append(default)
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_save))
    row = next(i for i, r in enumerate(view.model.results) if r.file_name == "locker5.exe")
    _select(view, row)
    view._export_pdf()

    assert captured == ["locker5_voxa.pdf"]


def test_cancelling_the_export_dialog_writes_nothing(view, monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    _select(view, 0)
    view._export_json()
    assert list(tmp_path.glob("*.json")) == []


def test_an_unwritable_export_target_warns_instead_of_crashing(view, monkeypatch, tmp_path):
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(tmp_path / "out.json"), "")),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda parent, title, text, *a, **k: warnings.append(text)),
    )

    def explode(_result, _path):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("voxa.ui.gui.history_view.write_json", explode)
    _select(view, 0)
    view._export_json()

    assert warnings and "Access is denied" in warnings[0]


def test_exporting_with_nothing_selected_does_nothing(empty_view, monkeypatch):
    called: list[int] = []
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: called.append(1) or ("", ""))
    )
    empty_view._export_json()
    assert called == []


# -- action buttons --------------------------------------------------------


def test_row_actions_are_disabled_until_something_is_selected(view):
    for button in (
        view.open_button,
        view.export_json_button,
        view.export_pdf_button,
        view.delete_button,
    ):
        assert not button.isEnabled()

    _select(view, 0)
    for button in (
        view.open_button,
        view.export_json_button,
        view.export_pdf_button,
        view.delete_button,
    ):
        assert button.isEnabled()


def test_clear_all_is_disabled_on_an_empty_history(empty_view, view):
    assert not empty_view.clear_button.isEnabled()
    assert view.clear_button.isEnabled()


# -- integration with the window ------------------------------------------


def test_the_window_has_a_history_tab(qtbot, db, populated):
    window = MainWindow(db_path=db, service_factory=FakeScanService)
    qtbot.addWidget(window)
    window.show()
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["Scan", "History"]
    assert window.history_view.model.rowCount() == 20


def test_opening_from_history_shows_it_in_the_scan_view_and_switches_tab(qtbot, db, populated):
    window = MainWindow(db_path=db, service_factory=FakeScanService)
    qtbot.addWidget(window)
    window.show()
    window.tabs.setCurrentWidget(window.history_view)

    window.history_view.table.selectRow(0)
    expected = window.history_view.selected_result
    window.history_view._open_selected()

    assert window.scan_view.result == expected
    assert window.tabs.currentWidget() is window.scan_view
    assert "Reopened" in window.status.currentMessage()


def test_a_new_scan_refreshes_the_history_tab(qtbot, db, tmp_path):
    """A history tab still showing the previous query would be stale the moment
    the user switched to it."""
    window = MainWindow(db_path=db, service_factory=FakeScanService)
    qtbot.addWidget(window)
    window.show()
    assert window.history_view.model.rowCount() == 0

    sample = tmp_path / "fresh.exe"
    sample.write_bytes(b"MZ")
    window.scan_view.select_file(sample)
    with qtbot.waitSignal(window.scan_view._controller.finished, timeout=10_000):
        window.scan_view.start_scan()

    assert window.history_view.model.rowCount() == 1
    assert window.history_view.model.results[0].file_name == "fresh.exe"
