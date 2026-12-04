"""Exporting one scan as JSON or a one-page PDF. Roadmap Chunk 7.3 task 4.

**ReportLab, not WeasyPrint** (the chunk offers either). WeasyPrint renders HTML
through GTK/Pango/cairo, which on the Windows deployment target means shipping
three native libraries inside the PyInstaller build -- the exact late-stage
packaging risk the roadmap flags for Phase 9. ReportLab is a pure-Python wheel
that draws to a canvas. The consequence worth stating: there is no
`voxa/ui/templates/report.html`, because the HTML-template route is the one that
was not taken, and committing an unused template would be dead weight that looks
like a missing feature.

No Qt here. The GUI's export button and the CLI's `voxa export --format pdf`
call the same two functions, so a report cannot differ depending on which
interface produced it -- and the PDF is testable without a display.

The report carries every field task 4 lists: file info, verdict, confidence,
both model scores, the explanation chart and the timestamp. It also carries the
caution line and the model/spec versions, because a PDF is the artifact most
likely to be forwarded to somebody who never saw the tool.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdf_canvas

from voxa.core.models.scan_result import ScanResult
from voxa.ui.formatters import CAUTION, format_size

# Same semantic palette the GUI uses. Duplicated as ReportLab colours rather
# than imported from voxa/ui/gui/theme.py, because this module must not import
# anything Qt-adjacent -- it has to work headless, and the CLI uses it.
_VERDICT_COLORS = {
    "ransomware": "#b3261e",
    "benign": "#1b6b3a",
    "error": "#8a5a00",
}
_VERDICT_WORDS = {
    "ransomware": "RANSOMWARE",
    "benign": "BENIGN",
    "error": "COULD NOT SCAN",
}
_MUTED = "#5f6368"
_BORDER = "#dadce0"

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 18 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

# The chart's bars diverge from a centre line, as in the GUI: SHAP values are
# signed and the direction is half the information.
CHART_WIDTH = 52 * mm
BAR_HEIGHT = 3.4 * mm
ROW_HEIGHT = 7.5 * mm


def build_json(result: ScanResult) -> str:
    """The same document `voxa export --format json` and `--json` emit, so a
    file exported from the GUI re-parses into an equal `ScanResult`."""
    return json.dumps(result.model_dump(mode="json"), indent=2) + "\n"


def write_json(result: ScanResult, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_json(result), encoding="utf-8")
    return path


def _wrap(text: str, width_chars: int) -> list[str]:
    """Crude greedy wrap. ReportLab's Platypus would do this properly, but the
    whole report is a fixed one-page layout drawn at known coordinates, and
    mixing a flowable framework into that buys nothing."""
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= width_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


class _Cursor:
    """Tracks the y position so each section does not have to know where the
    previous one ended."""

    def __init__(self, y: float):
        self.y = y

    def down(self, amount: float) -> float:
        self.y -= amount
        return self.y


def write_pdf(result: ScanResult, path: Path) -> Path:
    """One page, always. A scan with five explanations and 23 features does not
    fit at full size, so the feature table is deliberately *not* in the PDF --
    the JSON export is the complete record, and this is the shareable summary
    task 4 describes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = pdf_canvas.Canvas(str(path), pagesize=A4)
    pdf.setTitle(f"VOXA scan report - {result.file_name}")
    pdf.setAuthor("VOXA")
    pdf.setSubject("Pre-execution ransomware triage report")

    cursor = _Cursor(PAGE_HEIGHT - MARGIN)
    _draw_header(pdf, cursor, result)
    _draw_verdict(pdf, cursor, result)
    _draw_file_info(pdf, cursor, result)
    _draw_model_scores(pdf, cursor, result)
    if result.verdict == "error":
        _draw_error(pdf, cursor, result)
    else:
        _draw_chart(pdf, cursor, result)
    _draw_rules(pdf, cursor, result)
    _draw_footer(pdf, result)

    pdf.showPage()
    pdf.save()
    return path


def _draw_header(pdf, cursor: _Cursor, result: ScanResult) -> None:
    pdf.setFont("Helvetica-Bold", 16)
    pdf.setFillColor(HexColor("#202124"))
    pdf.drawString(MARGIN, cursor.y, "VOXA scan report")

    pdf.setFont("Helvetica", 9)
    pdf.setFillColor(HexColor(_MUTED))
    pdf.drawRightString(
        PAGE_WIDTH - MARGIN,
        cursor.y + 1,
        result.scanned_at.isoformat(sep=" ", timespec="seconds"),
    )
    cursor.down(6 * mm)
    pdf.setStrokeColor(HexColor(_BORDER))
    pdf.line(MARGIN, cursor.y, PAGE_WIDTH - MARGIN, cursor.y)
    cursor.down(9 * mm)


def _draw_verdict(pdf, cursor: _Cursor, result: ScanResult) -> None:
    colour = HexColor(_VERDICT_COLORS.get(result.verdict, _MUTED))
    word = _VERDICT_WORDS.get(result.verdict, result.verdict.upper())

    box_height = 13 * mm
    pdf.setFillColor(colour)
    pdf.rect(MARGIN, cursor.y - box_height, CONTENT_WIDTH, box_height, stroke=0, fill=1)
    pdf.setFillColor(HexColor("#ffffff"))
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(MARGIN + 4 * mm, cursor.y - box_height + 4.3 * mm, word)

    if result.verdict != "error":
        pdf.setFont("Helvetica", 11)
        pdf.drawRightString(
            PAGE_WIDTH - MARGIN - 4 * mm,
            cursor.y - box_height + 4.3 * mm,
            f"{result.ensemble_confidence:.1%} calibrated confidence",
        )
    cursor.down(box_height + 8 * mm)


def _draw_file_info(pdf, cursor: _Cursor, result: ScanResult) -> None:
    rows = [
        ("File", result.file_name),
        ("Path", result.file_path),
        ("Size", format_size(result.file_size)),
        ("SHA-256", result.sha256 or "unavailable"),
    ]
    _draw_label_rows(pdf, cursor, rows)
    cursor.down(4 * mm)


def _draw_model_scores(pdf, cursor: _Cursor, result: ScanResult) -> None:
    """Both scores separately, as everywhere else: the hybrid design is a stated
    requirement and a forwarded PDF should still show it."""
    if result.verdict == "error":
        return
    rows = [
        ("XGBoost", f"{result.xgb_probability:.4f}"),
        ("TabNet", f"{result.tabnet_probability:.4f}"),
        ("Ensemble", f"{result.ensemble_confidence:.4f} (calibrated)"),
        (
            "Agreement",
            "the two models agree" if result.models_agreed else "the two models DISAGREE",
        ),
    ]
    _draw_label_rows(pdf, cursor, rows)
    cursor.down(4 * mm)


def _draw_label_rows(pdf, cursor: _Cursor, rows: list[tuple[str, str]]) -> None:
    for label, value in rows:
        pdf.setFont("Helvetica", 9)
        pdf.setFillColor(HexColor(_MUTED))
        pdf.drawString(MARGIN, cursor.y, label)
        pdf.setFillColor(HexColor("#202124"))
        # Truncated rather than wrapped: a long Windows path would otherwise
        # reflow the fixed one-page layout.
        text = value if len(value) <= 78 else value[:75] + "..."
        pdf.drawString(MARGIN + 28 * mm, cursor.y, text)
        cursor.down(5.2 * mm)


def _draw_error(pdf, cursor: _Cursor, result: ScanResult) -> None:
    pdf.setFont("Helvetica-Bold", 10)
    pdf.setFillColor(HexColor("#202124"))
    pdf.drawString(MARGIN, cursor.y, "Why there is no result")
    cursor.down(5.5 * mm)

    pdf.setFont("Helvetica", 9.5)
    pdf.setFillColor(HexColor(_VERDICT_COLORS["error"]))
    for line in _wrap(result.error_message or "This file could not be analyzed.", 95):
        pdf.drawString(MARGIN, cursor.y, line)
        cursor.down(4.6 * mm)

    pdf.setFillColor(HexColor(_MUTED))
    pdf.setFont("Helvetica-Oblique", 8.5)
    for line in _wrap(
        "No features were extracted and no model was run, so this report carries no "
        "probabilities. The zeros stored against a failed scan are placeholders.",
        105,
    ):
        pdf.drawString(MARGIN, cursor.y, line)
        cursor.down(4.2 * mm)
    cursor.down(3 * mm)


def _draw_chart(pdf, cursor: _Cursor, result: ScanResult) -> None:
    """Task 4's explanation chart, the same diverging design as the GUI: a bar to
    the right pushed the model toward ransomware, a bar to the left toward
    benign, all sharing one scale set by the largest absolute contribution."""
    pdf.setFont("Helvetica-Bold", 10)
    pdf.setFillColor(HexColor("#202124"))
    pdf.drawString(MARGIN, cursor.y, "Why this verdict")
    cursor.down(6 * mm)

    if not result.explanations:
        pdf.setFont("Helvetica-Oblique", 9)
        pdf.setFillColor(HexColor(_MUTED))
        pdf.drawString(MARGIN, cursor.y, "No explanation was recorded for this scan.")
        cursor.down(6 * mm)
        return

    scale = max(abs(e.attribution_value) for e in result.explanations) or 1.0
    chart_left = MARGIN + 42 * mm
    centre = chart_left + CHART_WIDTH / 2
    text_left = chart_left + CHART_WIDTH + 4 * mm
    text_chars = 46

    for entry in result.explanations:
        rows = _wrap(entry.rendered_text, text_chars)
        row_height = max(ROW_HEIGHT, len(rows) * 3.9 * mm + 1.5 * mm)
        baseline = cursor.y

        pdf.setFont("Helvetica", 8)
        pdf.setFillColor(HexColor("#202124"))
        pdf.drawRightString(chart_left - 2 * mm, baseline, f"{entry.rank}. {entry.feature_name}")

        length = (CHART_WIDTH / 2) * (abs(entry.attribution_value) / scale)
        bar_y = baseline - 0.8 * mm
        if entry.attribution_value >= 0:
            pdf.setFillColor(HexColor(_VERDICT_COLORS["ransomware"]))
            pdf.rect(centre, bar_y, max(length, 0.4), BAR_HEIGHT, stroke=0, fill=1)
        else:
            pdf.setFillColor(HexColor(_VERDICT_COLORS["benign"]))
            pdf.rect(
                centre - max(length, 0.4), bar_y, max(length, 0.4), BAR_HEIGHT, stroke=0, fill=1
            )

        pdf.setStrokeColor(HexColor(_BORDER))
        pdf.line(centre, bar_y - 1 * mm, centre, bar_y + BAR_HEIGHT + 1 * mm)

        pdf.setFont("Helvetica", 7.5)
        pdf.setFillColor(HexColor(_MUTED))
        line_y = baseline
        for line in rows:
            pdf.drawString(text_left, line_y, line)
            line_y -= 3.9 * mm

        cursor.down(row_height)

    pdf.setFont("Helvetica-Oblique", 7.5)
    pdf.setFillColor(HexColor(_MUTED))
    pdf.drawString(
        MARGIN,
        cursor.y,
        "Bars right of centre pushed the score toward ransomware, left toward benign. "
        "Lengths compare within this report only.",
    )
    cursor.down(6 * mm)


def _draw_rules(pdf, cursor: _Cursor, result: ScanResult) -> None:
    pdf.setFont("Helvetica-Bold", 10)
    pdf.setFillColor(HexColor("#202124"))
    pdf.drawString(MARGIN, cursor.y, "Suspicious characteristics")
    cursor.down(5.5 * mm)

    pdf.setFont("Helvetica", 8)
    if not result.suspicious_characteristics:
        pdf.setFillColor(HexColor(_MUTED))
        pdf.drawString(
            MARGIN,
            cursor.y,
            "None of the heuristics fired — which is not the same as “safe”.",
        )
        cursor.down(5 * mm)
        return

    pdf.setFillColor(HexColor("#202124"))
    for finding in result.suspicious_characteristics:
        for index, line in enumerate(_wrap(finding, 108)):
            prefix = "•  " if index == 0 else "    "
            pdf.drawString(MARGIN, cursor.y, f"{prefix}{line}")
            cursor.down(4.2 * mm)
    cursor.down(1 * mm)


def _draw_footer(pdf, result: ScanResult) -> None:
    """Pinned to the bottom of the page rather than following the content, so the
    caution line cannot be pushed off by a verbose explanation."""
    y = MARGIN + 11 * mm
    pdf.setStrokeColor(HexColor(_BORDER))
    pdf.line(MARGIN, y + 7 * mm, PAGE_WIDTH - MARGIN, y + 7 * mm)

    pdf.setFont("Helvetica-Oblique", 7.5)
    pdf.setFillColor(HexColor(_MUTED))
    for line in _wrap(CAUTION, 120):
        pdf.drawString(MARGIN, y, line)
        y -= 3.6 * mm

    pdf.setFont("Helvetica", 7)
    pdf.drawString(
        MARGIN,
        y - 1 * mm,
        f"models {result.model_version}  ·  feature spec {result.spec_version}  ·  "
        f"scan took {result.duration_ms:.0f} ms",
    )


__all__ = ["build_json", "write_json", "write_pdf"]
