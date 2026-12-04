"""The scan screen. Roadmap Chunk 7.2, all seven tasks.

Layout order is driven by the chunk's Definition of Done -- "all FR-8 fields
visible without scrolling past the fold for the primary result" -- so the
verdict, the calibrated confidence, both model scores, provenance and the
explanation are stacked above the two collapsible sections, and the 23-feature
table (task 5) starts closed.

This widget owns no scanning logic: it hands a path to a `ScanController`
(`voxa/ui/gui/worker.py`) and renders whatever comes back on a signal. It never
blocks, never calls `scan()` directly, and never constructs a `ScanService` --
which is what keeps task 2's "the interface never freezes" true by construction
rather than by care.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from voxa.core.inference.engine import unused_feature_names
from voxa.core.models.scan_result import ScanResult
from voxa.ui.formatters import CAUTION, format_size
from voxa.ui.gui.theme import BORDER, GAP, PAD, SURFACE, TEXT_MUTED, verdict_color
from voxa.ui.gui.widgets.attribution_chart import AttributionChart
from voxa.ui.gui.widgets.collapsible import CollapsibleSection
from voxa.ui.gui.widgets.confidence_gauge import ConfidenceGauge
from voxa.ui.gui.widgets.drop_area import DropArea
from voxa.ui.gui.widgets.feature_table import FeatureTable
from voxa.ui.gui.widgets.verdict_badge import VerdictBadge
from voxa.ui.gui.worker import ScanController

NOTHING_FIRED = "None of the heuristics fired — which is not the same as “safe”."


class ScanView(QWidget):
    """Emits `scan_completed` so a host window (and, in Chunk 7.3, the history
    view) can react without this widget knowing they exist."""

    scan_completed = pyqtSignal(object)  # ScanResult

    def __init__(self, controller: ScanController, parent=None):
        super().__init__(parent)
        self._controller = controller
        self._selected: Path | None = None
        self._result: ScanResult | None = None

        self._build()
        self._connect()
        self._show_idle()

    # -- construction ------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, PAD, PAD, PAD)
        outer.setSpacing(GAP)

        # Task 1: file picker with drag-and-drop, and a scan button.
        self._drop = DropArea()
        outer.addWidget(self._drop)

        controls = QHBoxLayout()
        self._selected_label = QLabel("No file selected.")
        self._selected_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self._selected_label.setWordWrap(True)
        controls.addWidget(self._selected_label, 1)

        self._browse_button = QPushButton("Choose file…")
        self._scan_button = QPushButton("Scan")
        self._scan_button.setDefault(True)
        self._scan_button.setEnabled(False)
        controls.addWidget(self._browse_button)
        controls.addWidget(self._scan_button)
        outer.addLayout(controls)

        # Task 2: progress, so a multi-second first scan does not look hung.
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # indeterminate: stages are not fractions
        self._progress.setTextVisible(True)
        self._progress.hide()
        outer.addWidget(self._progress)

        self._message = QLabel()
        self._message.setWordWrap(True)
        self._message.hide()
        outer.addWidget(self._message)

        # The result panel scrolls as a whole; the fold requirement is about
        # what is above it at the default window size, not about forbidding
        # scrolling entirely.
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._results = self._build_results_panel()
        self._scroll.setWidget(self._results)
        self._scroll.hide()
        outer.addWidget(self._scroll, 1)

        # Task 6: the caution line, always visible, never behind a dialog the
        # user can dismiss and forget.
        caution = QLabel(CAUTION)
        caution.setWordWrap(True)
        caution.setStyleSheet(
            f"color: {TEXT_MUTED}; border-top: 1px solid {BORDER}; padding-top: 6px;"
        )
        outer.addWidget(caution)

    def _build_results_panel(self) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet(f"background-color: {SURFACE};")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP)

        # Task 3: prominent verdict badge, then the calibrated confidence gauge.
        self._badge = VerdictBadge()
        layout.addWidget(self._badge)

        self._file_label = QLabel()
        self._file_label.setWordWrap(True)
        font = self._file_label.font()
        font.setBold(True)
        self._file_label.setFont(font)
        layout.addWidget(self._file_label)

        self._gauge = ConfidenceGauge()
        layout.addWidget(self._gauge)

        # Task 3: both model scores shown separately, so the hybrid design is
        # visible instead of hidden behind one blended number.
        scores = QFormLayout()
        scores.setHorizontalSpacing(18)
        self._xgb_label = QLabel("—")
        self._tabnet_label = QLabel("—")
        self._agreement_label = QLabel("—")
        scores.addRow("XGBoost", self._xgb_label)
        scores.addRow("TabNet", self._tabnet_label)
        scores.addRow("Agreement", self._agreement_label)
        layout.addLayout(scores)

        self._error_label = QLabel()
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        layout.addWidget(self._error_label)

        # Task 4: the explanation chart.
        self._explanation_heading = QLabel("Why this verdict")
        heading_font = self._explanation_heading.font()
        heading_font.setBold(True)
        self._explanation_heading.setFont(heading_font)
        layout.addWidget(self._explanation_heading)

        self._chart = AttributionChart()
        layout.addWidget(self._chart)

        # Task 5: rules and the 23-feature table, collapsible.
        self._rules_section = CollapsibleSection("Suspicious characteristics")
        self._rules_label = QLabel()
        self._rules_label.setWordWrap(True)
        self._rules_label.setTextFormat(Qt.TextFormat.PlainText)
        self._rules_section.add_widget(self._rules_label)
        layout.addWidget(self._rules_section)

        self._features_section = CollapsibleSection("All 23 extracted features")
        self._feature_table = FeatureTable()
        self._features_section.add_widget(self._feature_table)
        layout.addWidget(self._features_section)

        self._provenance = QLabel()
        self._provenance.setStyleSheet(f"color: {TEXT_MUTED};")
        self._provenance.setWordWrap(True)
        layout.addWidget(self._provenance)

        layout.addStretch(1)
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        return panel

    def _connect(self) -> None:
        self._drop.file_chosen.connect(self.select_file)
        self._drop.rejected.connect(self._show_rejection)
        self._browse_button.clicked.connect(self._drop.browse)
        self._scan_button.clicked.connect(self.start_scan)

        self._controller.stage.connect(self._on_stage)
        self._controller.completed.connect(self._on_completed)
        self._controller.failed.connect(self._on_failed)
        self._controller.finished.connect(self._on_finished)

    # -- state -------------------------------------------------------------

    @property
    def selected_path(self) -> Path | None:
        return self._selected

    @property
    def result(self) -> ScanResult | None:
        return self._result

    def show_result(self, result: ScanResult) -> None:
        """Display an already-known result without scanning anything. This is how
        Chunk 7.3's history view reopens a stored scan (its task 2): the stored
        `ScanResult` is complete, so reopening is pure rendering -- there is no
        path here that could re-read the file even by accident."""
        self._result = result
        self._message.hide()
        self._render(result)
        self._scroll.show()

    def browse(self) -> None:
        """Public so the window's File > Open action does not have to reach into
        the drop area."""
        self._drop.browse()

    def select_file(self, path: Path) -> None:
        self._selected = Path(path)
        self._selected_label.setText(str(self._selected))
        self._scan_button.setEnabled(True)
        self._message.hide()

    def start_scan(self) -> bool:
        if self._selected is None or self._controller.is_busy:
            return False
        self._set_busy(True)
        self._message.hide()
        self._scroll.hide()
        return self._controller.start(self._selected)

    def _set_busy(self, busy: bool) -> None:
        self._progress.setVisible(busy)
        self._scan_button.setEnabled(not busy and self._selected is not None)
        self._browse_button.setEnabled(not busy)
        self._drop.setEnabled(not busy)

    def _show_idle(self) -> None:
        self._progress.hide()
        self._scroll.hide()

    # -- controller signals ------------------------------------------------

    def _on_stage(self, stage: str) -> None:
        self._progress.setFormat(f"{stage}…")

    def _on_completed(self, result: ScanResult) -> None:
        self._result = result
        self._render(result)
        self._scroll.show()
        self.scan_completed.emit(result)

    def _on_failed(self, message: str, hint: str) -> None:
        """A failure of the *tool* (a missing bundle, an unreadable database),
        as distinct from a failure of the *file* -- which arrives as a normal
        result with verdict "error" and is rendered as one (task 7)."""
        self._show_message(message if not hint else f"{message}\n\n{hint}", is_error=True)

    def _on_finished(self) -> None:
        self._set_busy(False)

    def _show_rejection(self, reason: str) -> None:
        self._show_message(reason, is_error=False)

    def _show_message(self, text: str, is_error: bool) -> None:
        colour = verdict_color("ransomware") if is_error else TEXT_MUTED
        self._message.setStyleSheet(f"color: {colour};")
        self._message.setText(text)
        self._message.show()

    # -- rendering ---------------------------------------------------------

    def _render(self, result: ScanResult) -> None:
        self._badge.set_verdict(result.verdict)
        self._file_label.setText(f"{result.file_name}  —  {format_size(result.file_size)}")

        if result.verdict == "error":
            self._render_error(result)
        else:
            self._render_scored(result)

        self._rules_label.setText(
            "\n".join(f"•  {item}" for item in result.suspicious_characteristics) or NOTHING_FIRED
        )
        self._chart.set_entries(result.explanations)
        self._feature_table.set_features(result.features, unused_feature_names())
        self._features_section.setVisible(bool(result.features))

        self._provenance.setText(
            f"SHA-256 {result.sha256 or 'unavailable'}\n"
            f"Scanned {result.scanned_at.isoformat(sep=' ', timespec='seconds')}  ·  "
            f"{result.duration_ms:.0f} ms  ·  "
            f"models {result.model_version}  ·  feature spec {result.spec_version}"
        )

    def _render_scored(self, result: ScanResult) -> None:
        self._error_label.hide()
        self._explanation_heading.show()
        self._gauge.show()
        self._gauge.set_value(
            result.ensemble_confidence,
            result.verdict,
            threshold=self._threshold(),
        )
        self._xgb_label.setText(f"{result.xgb_probability:.4f}")
        self._tabnet_label.setText(f"{result.tabnet_probability:.4f}")
        if result.models_agreed:
            self._agreement_label.setText("the two models agree")
            self._agreement_label.setStyleSheet("")
        else:
            # Worth surfacing rather than smoothing over: a disagreement is a
            # reason for an analyst to look closer.
            self._agreement_label.setText("the two models DISAGREE")
            self._agreement_label.setStyleSheet(
                f"color: {verdict_color('error')}; font-weight: bold;"
            )

    def _render_error(self, result: ScanResult) -> None:
        """Task 7: the Chunk 2.2 error states, in the words
        `voxa/core/exceptions.py` already chose for a user to read. Every
        probability on an error result is a placeholder, so none of them is
        shown -- a gauge reading 0.0% would say "certainly benign" about a file
        that was never analysed."""
        self._gauge.clear()
        self._gauge.hide()
        self._xgb_label.setText("—")
        self._tabnet_label.setText("—")
        self._agreement_label.setText("—")
        self._agreement_label.setStyleSheet("")
        self._error_label.setText(result.error_message or "This file could not be analyzed.")
        self._error_label.setStyleSheet(f"color: {verdict_color('error')};")
        self._error_label.show()
        self._explanation_heading.hide()

    def _threshold(self) -> float | None:
        """A `ScanResult` does not carry the operating threshold -- it lives on
        the bundle -- so the gauge's tick is drawn only when an engine is
        already loaded and can be asked. `current_engine()` never builds one,
        so rendering a result can't trigger a multi-second model load on the GUI
        thread. Unknown means no tick, never a guessed one."""
        try:
            from voxa.core.inference.engine import current_engine

            engine = current_engine()
            return None if engine is None else engine.bundle.ensemble.threshold
        except Exception:  # noqa: BLE001 - a missing tick must never break rendering
            return None


__all__ = ["NOTHING_FIRED", "ScanView"]
