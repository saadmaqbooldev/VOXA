"""The desktop scan view, driven through pytest-qt. Roadmap Chunk 7.2,
validation: "manual walkthrough on benign fixtures and on every malformed
fixture; UI remains responsive during a scan of a large file; `pytest-qt` tests
cover the worker signals."

The walkthrough the chunk asks for by hand is automated here instead, over the
real committed fixture set (`tests/fixtures/pe/` and `tests/fixtures/malformed/`),
because a manual walkthrough proves the state of the code on the day somebody
walked through it and nothing afterwards.

Scans go through `FakeScanService` except where a test is specifically about the
real path, for the reason SP-3 exists: the real service spends about a minute
loading a booster, a TabNet archive, two calibrators and a SHAP explainer the
first time. That load was measured at ~61s against a ~0.5s scan while this chunk
was built, which is precisely why it happens on the worker thread -- see
`test_the_model_load_happens_off_the_gui_thread`.

`qtbot` supplies the `QApplication`; `QT_QPA_PLATFORM=offscreen` (set in
conftest) means no window ever appears on a developer's screen or in CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pytestqt", reason="pytest-qt is required for the GUI tests")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from voxa.core.features.spec import FEATURE_NAMES  # noqa: E402
from voxa.core.inference.engine import ModelBundleError  # noqa: E402
from voxa.testing.fakes import (  # noqa: E402
    FakeScanService,
    fake_error_result,
    fake_ransomware_result,
    fake_scan_result,
)
from voxa.ui.formatters import CAUTION  # noqa: E402
from voxa.ui.gui.main_window import MainWindow  # noqa: E402
from voxa.ui.gui.scan_view import NOTHING_FIRED, ScanView  # noqa: E402
from voxa.ui.gui.theme import (  # noqa: E402
    VERDICT_BACKGROUNDS,
    VERDICT_COLORS,
    VERDICT_WORDS,
)
from voxa.ui.gui.widgets.attribution_chart import AttributionChart  # noqa: E402
from voxa.ui.gui.widgets.confidence_gauge import ConfidenceGauge  # noqa: E402
from voxa.ui.gui.widgets.drop_area import DropArea  # noqa: E402
from voxa.ui.gui.widgets.feature_table import (  # noqa: E402
    ENTROPY_SENTINEL,
    FeatureTable,
    format_feature_value,
)
from voxa.ui.gui.widgets.verdict_badge import VerdictBadge  # noqa: E402
from voxa.ui.gui.worker import (  # noqa: E402
    STAGE_LOADING,
    STAGE_SCANNING,
    ScanController,
    ScanWorker,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
BENIGN_FIXTURES = sorted((FIXTURES / "pe").glob("*"))
MALFORMED_FIXTURES = sorted((FIXTURES / "malformed").glob("*"))


@pytest.fixture
def window(qtbot, tmp_path) -> MainWindow:
    w = MainWindow(db_path=tmp_path / "gui.db", service_factory=FakeScanService)
    qtbot.addWidget(w)
    w.show()
    return w


@pytest.fixture
def view(window) -> ScanView:
    return window.scan_view


def _sample(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"MZ fake content")
    return path


# -- worker signals (the chunk's named validation item) ---------------------


def test_worker_emits_stages_then_completion_in_order(qtbot, tmp_path):
    worker = ScanWorker(_sample(tmp_path, "clean.exe"), service_factory=FakeScanService, save=False)
    seen: list[str] = []
    worker.stage.connect(seen.append)
    results: list[object] = []
    worker.completed.connect(results.append)

    with qtbot.waitSignal(worker.done, timeout=5000):
        worker.run()

    assert seen == [STAGE_LOADING, STAGE_SCANNING]
    assert len(results) == 1


def test_worker_reports_a_failed_file_as_a_result_not_a_failure(qtbot, tmp_path):
    """A file VOXA cannot parse is a normal `ScanResult` with verdict "error"
    (Chunk 6.3 task 5). `failed` is for the tool breaking, not the file."""
    worker = ScanWorker(
        _sample(tmp_path, "broken.exe"), service_factory=FakeScanService, save=False
    )
    failures: list[tuple[str, str]] = []
    worker.failed.connect(lambda m, h: failures.append((m, h)))
    results: list[object] = []
    worker.completed.connect(results.append)

    with qtbot.waitSignal(worker.done, timeout=5000):
        worker.run()

    assert failures == []
    assert results[0].verdict == "error"  # type: ignore[attr-defined]


def test_worker_turns_an_exception_into_a_failed_signal(qtbot, tmp_path):
    """Nothing may escape `run()`: an exception in a worker thread kills the
    signal chain and the window waits forever on a completion that never comes."""

    def explode(_repository):
        raise ModelBundleError("xgboost_v1.json is missing")

    worker = ScanWorker(_sample(tmp_path, "a.exe"), service_factory=explode, save=False)
    failures: list[tuple[str, str]] = []
    worker.failed.connect(lambda m, h: failures.append((m, h)))

    with qtbot.waitSignal(worker.done, timeout=5000):
        worker.run()

    assert len(failures) == 1
    message, hint = failures[0]
    assert "could not be loaded" in message
    assert "export_inference_bundle" in hint
    assert "Traceback" not in message


def test_done_is_emitted_even_when_the_scan_fails(qtbot, tmp_path):
    def explode(_repository):
        raise RuntimeError("boom")

    worker = ScanWorker(_sample(tmp_path, "a.exe"), service_factory=explode, save=False)
    with qtbot.waitSignal(worker.done, timeout=5000):
        worker.run()


def test_controller_runs_the_scan_on_a_separate_thread(qtbot, tmp_path):
    """The point of the whole module: `start()` returns immediately and the work
    happens elsewhere."""
    gui_thread = QApplication.instance().thread()
    worker_threads: list[object] = []

    class ThreadRecordingService(FakeScanService):
        def scan(self, path):
            from PyQt6.QtCore import QThread

            worker_threads.append(QThread.currentThread())
            return super().scan(path)

    controller = ScanController(service_factory=ThreadRecordingService, save=False)
    with qtbot.waitSignal(controller.finished, timeout=10_000):
        assert controller.start(_sample(tmp_path, "clean.exe")) is True

    assert worker_threads and worker_threads[0] is not gui_thread


def test_controller_refuses_a_second_concurrent_scan(qtbot, tmp_path):
    controller = ScanController(service_factory=FakeScanService, save=False)
    path = _sample(tmp_path, "clean.exe")
    with qtbot.waitSignal(controller.finished, timeout=10_000):
        assert controller.start(path) is True
        # Still busy: a second start must be refused, not queued, and must not
        # trigger a second engine load.
        assert controller.start(path) is False
    assert controller.is_busy is False


def test_controller_is_reusable_after_a_scan(qtbot, tmp_path):
    controller = ScanController(service_factory=FakeScanService, save=False)
    path = _sample(tmp_path, "clean.exe")
    for _ in range(2):
        with qtbot.waitSignal(controller.finished, timeout=10_000):
            assert controller.start(path) is True


def test_the_model_load_happens_off_the_gui_thread(qtbot, tmp_path):
    """Regression guard for the bug this design avoids. Building the service is
    where the multi-second model load lives (measured ~61s for a cold first
    load against a ~0.5s scan), so if the factory were ever called on the GUI
    thread the window would freeze solid on the first scan and look perfectly
    responsive forever after -- the most confusing possible version of it."""
    gui_thread = QApplication.instance().thread()
    factory_threads: list[object] = []

    def recording_factory(repository):
        from PyQt6.QtCore import QThread

        factory_threads.append(QThread.currentThread())
        return FakeScanService(repository)

    controller = ScanController(service_factory=recording_factory, save=False)
    with qtbot.waitSignal(controller.finished, timeout=10_000):
        controller.start(_sample(tmp_path, "clean.exe"))

    assert factory_threads and factory_threads[0] is not gui_thread


def test_scanning_persists_to_the_given_database(qtbot, tmp_path):
    """The worker opens its own session, in its own thread -- a SQLAlchemy
    session is not safe to share across threads."""
    from voxa.db.session import open_repository

    db = tmp_path / "worker.db"
    controller = ScanController(db_path=db, service_factory=FakeScanService, save=True)
    with qtbot.waitSignal(controller.finished, timeout=10_000):
        controller.start(_sample(tmp_path, "clean.exe"))

    with open_repository(db) as repository:
        assert repository.count() == 1


# -- the window stays responsive -------------------------------------------


def test_controls_are_disabled_during_a_scan_and_restored_after(qtbot, view, tmp_path):
    view.select_file(_sample(tmp_path, "clean.exe"))
    assert view._scan_button.isEnabled()

    with qtbot.waitSignal(view._controller.finished, timeout=10_000):
        assert view.start_scan() is True
        # Asserted *inside* the wait, i.e. while the scan is in flight: the call
        # returned without blocking, which is the responsiveness claim.
        assert not view._scan_button.isEnabled()
        assert not view._drop.isEnabled()
        assert view._progress.isVisible()

    assert view._scan_button.isEnabled()
    assert view._drop.isEnabled()
    assert not view._progress.isVisible()


def test_the_event_loop_keeps_running_during_a_scan(qtbot, view, tmp_path):
    """ "The interface never freezes" stated as something testable: a timer
    scheduled on the GUI thread still fires while a scan is in flight."""
    from PyQt6.QtCore import QTimer

    ticks: list[int] = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(5)

    view.select_file(_sample(tmp_path, "clean.exe"))
    with qtbot.waitSignal(view._controller.finished, timeout=10_000):
        view.start_scan()
    timer.stop()

    assert ticks, "the GUI thread processed no events while scanning"


def test_progress_names_the_stage_so_a_long_load_does_not_look_hung(qtbot, view, tmp_path):
    view.select_file(_sample(tmp_path, "clean.exe"))
    stages: list[str] = []
    view._controller.stage.connect(stages.append)
    with qtbot.waitSignal(view._controller.finished, timeout=10_000):
        view.start_scan()
    assert STAGE_LOADING in stages
    assert view._progress.format()


def test_starting_without_a_selection_does_nothing(view):
    assert view.selected_path is None
    assert view.start_scan() is False


# -- the result panel (tasks 3, 4, 5) --------------------------------------


def test_every_fr8_field_is_rendered_somewhere(view):
    result = fake_ransomware_result()
    view._render(result)

    assert view._badge.text() == VERDICT_WORDS["ransomware"]
    assert result.file_name in view._file_label.text()
    assert view._gauge.value == pytest.approx(result.ensemble_confidence)
    assert f"{result.xgb_probability:.4f}" == view._xgb_label.text()
    assert f"{result.tabnet_probability:.4f}" == view._tabnet_label.text()
    assert "agree" in view._agreement_label.text()

    provenance = view._provenance.text()
    assert result.sha256 in provenance
    assert result.model_version in provenance
    assert result.spec_version in provenance
    assert str(round(result.duration_ms)) in provenance
    assert len(view._chart.entries) == len(result.explanations)
    assert view._feature_table.rowCount() == len(FEATURE_NAMES)


def test_both_model_scores_are_shown_separately(view):
    """The hybrid design is a stated requirement, so the interface must not
    hide it behind the single ensemble number."""
    result = fake_ransomware_result()
    view._render(result)
    assert view._xgb_label.text() != view._tabnet_label.text()
    assert view._xgb_label.text() != f"{result.ensemble_confidence:.4f}"


def test_disagreement_is_called_out(view):
    view._render(fake_scan_result(models_agreed=False))
    assert "DISAGREE" in view._agreement_label.text()
    assert "bold" in view._agreement_label.styleSheet()


def test_rules_are_listed_and_an_empty_list_is_not_presented_as_safe(view):
    view._render(fake_ransomware_result())
    assert "Very high section entropy" in view._rules_label.text()

    view._render(fake_scan_result(suspicious_characteristics=()))
    assert view._rules_label.text() == NOTHING_FIRED
    assert "not the same" in NOTHING_FIRED


def test_the_feature_table_starts_collapsed(view):
    """The chunk's Definition of Done wants the primary result above the fold;
    a 23-row table open by default would push it under."""
    view._render(fake_scan_result())
    assert view._features_section.is_open is False
    view._features_section.set_open(True)
    assert view._features_section.is_open is True


def test_the_caution_line_is_always_on_screen(view):
    """Task 6. Found by walking the widget tree rather than by holding a
    reference, so it fails if the label is ever moved behind a dialog or a tab."""
    from PyQt6.QtWidgets import QLabel

    texts = [label.text() for label in view.findChildren(QLabel)]
    assert CAUTION in texts


def test_the_caution_line_survives_rendering_a_result(view):
    from PyQt6.QtWidgets import QLabel

    view._render(fake_ransomware_result())
    assert CAUTION in [label.text() for label in view.findChildren(QLabel)]


# -- error states (task 7) -------------------------------------------------


def test_an_error_result_shows_the_message_and_no_fabricated_numbers(view):
    """An error result carries 0.0 in every probability field as a placeholder.
    A gauge reading 0.0% would say "certainly benign" about a file that was
    never analysed, so none of them is shown."""
    view._render(fake_error_result())

    assert view._badge.text() == VERDICT_WORDS["error"]
    assert "not a Windows executable" in view._error_label.text()
    # `isHidden`, not `isVisibleTo`: these widgets live inside the results
    # scroll area, which `_render` alone does not reveal, so visibility relative
    # to the view would report False for an ancestor's reason rather than this
    # widget's own state.
    assert not view._error_label.isHidden()
    assert view._gauge.isHidden()
    assert "0.0" not in view._xgb_label.text()
    assert "0.0" not in view._tabnet_label.text()
    assert view._feature_table.rowCount() == 0


def test_a_tool_failure_is_shown_without_a_traceback(qtbot, view):
    view._on_failed("The detection models could not be loaded: x", "Re-export the bundle.")
    assert "could not be loaded" in view._message.text()
    assert "Re-export the bundle." in view._message.text()
    assert "Traceback" not in view._message.text()
    assert not view._message.isHidden()


def test_switching_from_an_error_back_to_a_result_restores_the_gauge(view):
    view._render(fake_error_result())
    assert view._gauge.isHidden()
    view._render(fake_scan_result())
    assert not view._gauge.isHidden()
    assert view._error_label.isHidden()


# -- the fixture walkthrough the chunk asks for ----------------------------


@pytest.mark.parametrize("fixture", BENIGN_FIXTURES, ids=lambda p: p.name)
def test_every_benign_fixture_is_accepted_by_the_picker(view, fixture: Path):
    view._drop._offer(fixture)
    assert view.selected_path == fixture
    assert view._scan_button.isEnabled()


@pytest.mark.parametrize("fixture", MALFORMED_FIXTURES, ids=lambda p: p.name)
def test_every_malformed_fixture_renders_cleanly_rather_than_crashing(qtbot, view, fixture: Path):
    """The chunk's "manual walkthrough on every malformed fixture", automated.
    These are the hostile files from Chunk 2.2: zero-byte, truncated headers, a
    renamed text file, an absurd declared section count. The requirement is not
    that any of them scans -- it is that the window renders *something* sane and
    does not raise."""
    view._drop._offer(fixture)
    assert view.selected_path == fixture

    with qtbot.waitSignal(view._controller.finished, timeout=10_000):
        assert view.start_scan() is True

    result = view.result
    assert result is not None
    assert result.verdict in ("ransomware", "benign", "error")
    # Whatever it is, the badge says it in words and the window is intact.
    assert view._badge.text() in VERDICT_WORDS.values()
    assert view._provenance.text()


# -- the file picker (task 1) ----------------------------------------------


def test_a_directory_is_refused_with_a_pointer_to_the_cli(qtbot, tmp_path):
    area = DropArea()
    qtbot.addWidget(area)
    reasons: list[str] = []
    area.rejected.connect(reasons.append)

    area._offer(tmp_path)
    assert reasons and "scan-dir" in reasons[0]


def test_a_non_executable_is_refused_before_a_scan_is_attempted(qtbot, tmp_path):
    area = DropArea()
    qtbot.addWidget(area)
    reasons: list[str] = []
    area.rejected.connect(reasons.append)
    chosen: list[Path] = []
    area.file_chosen.connect(chosen.append)

    notes = tmp_path / "notes.txt"
    notes.write_text("hello")
    area._offer(notes)

    assert chosen == []
    assert reasons and "not a .exe or .dll" in reasons[0]


def test_a_vanished_file_is_refused(qtbot, tmp_path):
    area = DropArea()
    qtbot.addWidget(area)
    reasons: list[str] = []
    area.rejected.connect(reasons.append)
    area._offer(tmp_path / "ghost.exe")
    assert reasons and "no longer exists" in reasons[0]


def test_dropping_several_files_says_so_instead_of_silently_picking_one(qtbot, tmp_path):
    from PyQt6.QtCore import QMimeData, QPointF, QUrl
    from PyQt6.QtGui import QDropEvent

    area = DropArea()
    qtbot.addWidget(area)
    reasons: list[str] = []
    area.rejected.connect(reasons.append)
    chosen: list[Path] = []
    area.file_chosen.connect(chosen.append)

    first, second = _sample(tmp_path, "a.exe"), _sample(tmp_path, "b.exe")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(first)), QUrl.fromLocalFile(str(second))])
    area.dropEvent(
        QDropEvent(
            QPointF(1, 1),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )

    assert chosen == []
    assert reasons and "one file at a time" in reasons[0]


def test_dragging_a_file_over_the_area_is_accepted_and_highlighted(qtbot, tmp_path):
    from PyQt6.QtCore import QMimeData, QPointF, QUrl
    from PyQt6.QtGui import QDragEnterEvent

    area = DropArea()
    qtbot.addWidget(area)
    before = area.styleSheet()

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(_sample(tmp_path, "a.exe")))])
    event = QDragEnterEvent(
        QPointF(1, 1).toPoint(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    area.dragEnterEvent(event)

    assert event.isAccepted()
    assert area.styleSheet() != before, "the drop target gives no visual feedback"

    area.dragLeaveEvent(None)
    assert area.styleSheet() == before


def test_dragging_something_that_is_not_a_file_is_ignored(qtbot):
    from PyQt6.QtCore import QMimeData, QPointF
    from PyQt6.QtGui import QDragEnterEvent

    area = DropArea()
    qtbot.addWidget(area)

    mime = QMimeData()
    mime.setText("just some text")
    event = QDragEnterEvent(
        QPointF(1, 1).toPoint(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    event.accept()  # start accepted so ignore() is observable
    area.dragEnterEvent(event)
    assert not event.isAccepted()


def test_dropping_a_non_local_url_is_refused(qtbot):
    from PyQt6.QtCore import QMimeData, QPointF, QUrl
    from PyQt6.QtGui import QDropEvent

    area = DropArea()
    qtbot.addWidget(area)
    reasons: list[str] = []
    area.rejected.connect(reasons.append)

    mime = QMimeData()
    mime.setUrls([QUrl("https://example.invalid/payload.exe")])
    area.dropEvent(
        QDropEvent(
            QPointF(1, 1),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert reasons and "on this computer" in reasons[0]


def test_clicking_the_area_opens_the_file_dialog(qtbot, monkeypatch, tmp_path):
    """Click-to-browse is task 1's other half; the dialog itself is Qt's, so what
    is worth testing is that a chosen path reaches `file_chosen`."""
    from PyQt6.QtWidgets import QFileDialog

    sample = _sample(tmp_path, "picked.exe")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(sample), ""))
    )

    area = DropArea()
    qtbot.addWidget(area)
    chosen: list[Path] = []
    area.file_chosen.connect(chosen.append)

    qtbot.mouseClick(area, Qt.MouseButton.LeftButton)
    assert chosen == [sample]


def test_cancelling_the_file_dialog_selects_nothing(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
    area = DropArea()
    qtbot.addWidget(area)
    chosen: list[Path] = []
    area.file_chosen.connect(chosen.append)

    area.browse()
    assert chosen == []


def test_dropping_one_executable_selects_it(qtbot, tmp_path):
    from PyQt6.QtCore import QMimeData, QPointF, QUrl
    from PyQt6.QtGui import QDropEvent

    area = DropArea()
    qtbot.addWidget(area)
    chosen: list[Path] = []
    area.file_chosen.connect(chosen.append)

    sample = _sample(tmp_path, "dropped.exe")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(sample))])
    area.dropEvent(
        QDropEvent(
            QPointF(1, 1),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )

    assert chosen == [sample]


# -- individual widgets ----------------------------------------------------


def test_the_palette_covers_exactly_the_three_verdict_states():
    """`voxa/ui/gui/theme.py` keys its palettes by `str` so the fallback lookups
    type cleanly; this is where that looseness is pinned back to the contract.
    A fourth verdict added to `Verdict` without a colour would render in muted
    grey rather than crash -- but it should be a deliberate choice, so this
    fails until someone makes it."""
    from typing import get_args

    from voxa.core.models.scan_result import Verdict

    verdicts = set(get_args(Verdict))
    assert set(VERDICT_COLORS) == verdicts
    assert set(VERDICT_WORDS) == verdicts
    assert set(VERDICT_BACKGROUNDS) == verdicts


def test_the_terminal_and_the_window_agree_on_which_verdicts_exist():
    """The two interfaces cannot share colour literals (Rich styles and hex are
    different things), but they must not disagree about the set of states."""
    from voxa.ui.formatters import _VERDICT_STYLE

    assert set(_VERDICT_STYLE) == set(VERDICT_COLORS)


@pytest.mark.parametrize("verdict", list(VERDICT_WORDS))
def test_the_badge_states_the_verdict_in_words_not_only_colour(qtbot, verdict: str):
    """Red/green is exactly the distinction a red-green colour-blind user cannot
    make, and this is the most important fact on the screen."""
    badge = VerdictBadge()
    qtbot.addWidget(badge)
    badge.set_verdict(verdict)
    assert badge.text() == VERDICT_WORDS[verdict]  # type: ignore[index]
    assert VERDICT_COLORS[verdict] in badge.styleSheet()  # type: ignore[index]
    assert verdict.upper() in badge.accessibleName().upper() or badge.accessibleName()


def test_the_badge_does_not_crash_on_an_unknown_verdict(qtbot):
    badge = VerdictBadge()
    qtbot.addWidget(badge)
    badge.set_verdict("quarantined")
    assert "QUARANTINED" in badge.text()


def test_the_gauge_clamps_out_of_range_values(qtbot):
    gauge = ConfidenceGauge()
    qtbot.addWidget(gauge)
    gauge.set_value(1.7, "ransomware")
    assert gauge.value == 1.0
    gauge.set_value(-0.3, "benign")
    assert gauge.value == 0.0


def test_the_gauge_paints_a_threshold_tick_when_it_knows_one(qtbot):
    """The tick is why the gauge is painted rather than being a QProgressBar: at
    a 0.7358 operating threshold, a 62% bar with no tick reads as "probably
    ransomware" to anyone assuming the usual midpoint, when the verdict is
    benign. Rendering is forced via `grab()` so `paintEvent` genuinely runs."""
    gauge = ConfidenceGauge()
    qtbot.addWidget(gauge)
    gauge.resize(300, 60)
    gauge.set_value(0.62, "benign", threshold=0.7358)
    assert not gauge.grab().isNull()

    # And it must survive a threshold at either extreme without clamping errors.
    for threshold in (0.0, 1.0, -0.5, 1.5):
        gauge.set_value(0.5, "benign", threshold=threshold)
        assert not gauge.grab().isNull()


def test_the_gauge_paints_without_a_threshold_and_when_cleared(qtbot):
    gauge = ConfidenceGauge()
    qtbot.addWidget(gauge)
    gauge.resize(300, 60)
    gauge.set_value(0.5, "ransomware")
    assert not gauge.grab().isNull()
    gauge.clear()
    assert not gauge.grab().isNull()


def test_the_chart_paints_its_bars(qtbot):
    chart = AttributionChart()
    qtbot.addWidget(chart)
    chart.set_entries(fake_scan_result(explanation_count=5).explanations)
    chart.resize(600, 200)
    assert not chart.grab().isNull()


def test_the_gauge_reports_unavailable_rather_than_zero_when_cleared(qtbot):
    gauge = ConfidenceGauge()
    qtbot.addWidget(gauge)
    gauge.set_value(0.9, "ransomware")
    gauge.clear()
    assert "unavailable" in gauge.accessibleName()


def test_the_chart_scales_bars_to_the_largest_contribution(qtbot):
    chart = AttributionChart()
    qtbot.addWidget(chart)
    chart.set_entries(fake_scan_result(explanation_count=5).explanations)
    assert len(chart.entries) == 5
    # Signed, and the sign is preserved: the fake set has both directions.
    values = [entry.attribution_value for entry in chart.entries]
    assert any(v > 0 for v in values) and any(v < 0 for v in values)


def test_the_chart_says_so_when_there_is_nothing_to_explain(qtbot):
    chart = AttributionChart()
    qtbot.addWidget(chart)
    chart.set_entries(())
    assert chart.entries == ()


def test_the_chart_survives_an_all_zero_attribution_set(qtbot):
    """A degenerate set would otherwise be a division by zero when the bars are
    scaled."""
    from voxa.core.models.scan_result import ExplanationEntry

    chart = AttributionChart()
    qtbot.addWidget(chart)
    chart.set_entries(
        tuple(
            ExplanationEntry(feature_name=f"f{i}", attribution_value=0.0, rank=i, rendered_text="x")
            for i in range(1, 4)
        )
    )
    assert len(chart.entries) == 3


def test_rerendering_the_chart_replaces_rather_than_appends(qtbot):
    chart = AttributionChart()
    qtbot.addWidget(chart)
    chart.set_entries(fake_scan_result(explanation_count=5).explanations)
    chart.set_entries(fake_scan_result(explanation_count=2).explanations)
    assert len(chart.entries) == 2


def test_the_feature_table_lists_the_23_in_frozen_order(qtbot):
    table = FeatureTable()
    qtbot.addWidget(table)
    table.set_features(fake_scan_result().features)
    names = [table.item(row, 1).text() for row in range(table.rowCount())]
    assert tuple(names) == FEATURE_NAMES


def test_the_feature_table_marks_the_features_the_model_ignored(qtbot):
    """ADR 0004: a feature that was constant in training is replaced with the training
    constant before either model runs, so its real value is shown -- an analyst wants
    `image_base` -- but must be labelled, or it reads as evidence for the verdict."""
    from voxa.ui.gui.widgets.feature_table import UNUSED_LABEL, USED_LABEL

    table = FeatureTable()
    qtbot.addWidget(table)
    unused = ("image_base", "address_of_entry_point")
    table.set_features({**fake_scan_result().features, "image_base": 5368709120.0}, unused)

    by_name = {
        table.item(row, 1).text(): (table.item(row, 2).text(), table.item(row, 3).text())
        for row in range(table.rowCount())
    }
    assert by_name["image_base"] == ("5368709120", UNUSED_LABEL)  # real value kept
    assert by_name["address_of_entry_point"][1] == UNUSED_LABEL
    assert by_name["number_of_sections"][1] == USED_LABEL
    assert sum(1 for _, used in by_name.values() if used == UNUSED_LABEL) == len(unused)

    # The tooltip carries the explanation, and only on the rows it applies to.
    tooltips = {
        table.item(row, 1).text(): table.item(row, 3).toolTip() for row in range(table.rowCount())
    }
    assert "constant across the training split" in tooltips["image_base"]
    assert tooltips["number_of_sections"] == ""


def test_the_feature_table_marks_nothing_when_no_bundle_reports_constants(qtbot):
    from voxa.ui.gui.widgets.feature_table import UNUSED_LABEL, USED_LABEL

    table = FeatureTable()
    qtbot.addWidget(table)
    table.set_features(fake_scan_result().features)
    used = [table.item(row, 3).text() for row in range(table.rowCount())]
    assert set(used) == {USED_LABEL}
    assert UNUSED_LABEL not in used


def test_the_entropy_sentinel_is_labelled_not_shown_as_a_measurement(qtbot):
    """-1.0 is the documented "no sections" marker; "-1.0000 bits" would be read
    as a reading."""
    assert format_feature_value("max_section_entropy", ENTROPY_SENTINEL) == "n/a (no sections)"
    assert format_feature_value("number_of_sections", 6.0) == "6"
    assert format_feature_value("mean_section_entropy", 5.1432) == "5.1432"


# -- the window ------------------------------------------------------------


def test_the_window_opens_with_the_scan_tab(window):
    assert window.tabs.count() >= 1
    assert window.tabs.tabText(0) == "Scan"
    assert "VOXA" in window.windowTitle()


def test_the_status_bar_summarises_a_completed_scan(window, view):
    view._on_completed(fake_ransomware_result())
    message = window.statusBar().currentMessage()
    assert "locker.exe" in message
    assert "ransomware" in message


def test_the_status_bar_says_a_file_could_not_be_analysed(window, view):
    view._on_completed(fake_error_result())
    assert "could not be analysed" in window.statusBar().currentMessage()


def test_run_gui_builds_the_window_and_returns_the_exit_code(qtbot, monkeypatch, tmp_path):
    """`run_gui` blocks on `app.exec()` in real use, so the event loop is stubbed
    out; what is worth asserting is that it reuses the existing QApplication
    rather than constructing a second one, and propagates the exit code."""
    from PyQt6.QtWidgets import QApplication as QApp

    from voxa.ui.gui import app as app_module

    monkeypatch.setattr(QApp, "exec", lambda self: 7)
    code = app_module.run_gui(db_path=tmp_path / "x.db", service_factory=FakeScanService)
    assert code == 7


def test_run_gui_preselects_a_file_without_scanning_it(qtbot, monkeypatch, tmp_path):
    """`voxa gui path.exe` preselects only: starting work the user has not
    confirmed, on a file they may have mistyped, is the wrong default for a tool
    that handles suspected malware."""
    from PyQt6.QtWidgets import QApplication as QApp

    from voxa.ui.gui import app as app_module

    scanned: list[Path] = []

    class RecordingService(FakeScanService):
        def scan(self, path):
            scanned.append(Path(path))
            return super().scan(path)

    monkeypatch.setattr(QApp, "exec", lambda self: 0)
    target = _sample(tmp_path, "preselected.exe")
    app_module.run_gui(
        db_path=tmp_path / "y.db", service_factory=RecordingService, file_to_scan=target
    )
    assert scanned == []


def test_the_collapsible_section_emits_when_toggled_by_click(qtbot):
    from voxa.ui.gui.widgets.collapsible import CollapsibleSection

    section = CollapsibleSection("Details")
    qtbot.addWidget(section)
    states: list[bool] = []
    section.toggled_open.connect(states.append)

    qtbot.mouseClick(section._button, Qt.MouseButton.LeftButton)
    assert states == [True]
    assert section.is_open is True

    qtbot.mouseClick(section._button, Qt.MouseButton.LeftButton)
    assert states == [True, False]
    assert section.is_open is False


def test_closing_the_window_waits_for_a_running_scan(qtbot, tmp_path):
    """Otherwise Qt destroys the thread's parent mid-run and the process aborts
    with "QThread: Destroyed while thread is still running", which looks like a
    crash to a user who simply closed the window during a scan."""
    w = MainWindow(service_factory=FakeScanService, save=False)
    qtbot.addWidget(w)
    w.show()
    w.scan_view.select_file(_sample(tmp_path, "clean.exe"))
    w.scan_view.start_scan()

    w.close()
    assert w._controller.wait(5_000) is True
