"""The JSON and PDF exports. Roadmap Chunk 7.3 task 4.

The chunk's validation criterion is that the "generated PDF opens and contains
every required field". That is asserted by reading the PDF back with `pypdf` and
looking for the fields, not by checking the file is non-empty: ReportLab
compresses its content streams, so a byte-level search would silently pass on a
document that says nothing of the sort.

These are unit tests because `voxa/services/report_service.py` imports nothing
from Qt -- it has to work headless, since the CLI's `voxa export` uses the same
two functions as the GUI's export buttons.
"""

from __future__ import annotations

import json

import pytest

from voxa.core.models.scan_result import ScanResult
from voxa.services.report_service import build_json, write_json, write_pdf
from voxa.testing.fakes import (
    fake_error_result,
    fake_ransomware_result,
    fake_scan_result,
)
from voxa.ui.formatters import CAUTION

pypdf = pytest.importorskip("pypdf", reason="pypdf reads the generated PDF back")


def _text(path) -> str:
    reader = pypdf.PdfReader(path)
    assert len(reader.pages) == 1, "the report is specified as one page"
    # Newlines land wherever the fixed layout put them, so assertions collapse
    # whitespace rather than guessing at line breaks.
    return " ".join(reader.pages[0].extract_text().split())


# -- JSON ------------------------------------------------------------------


def test_json_export_reparses_into_an_equal_result():
    original = fake_ransomware_result()
    assert ScanResult.model_validate(json.loads(build_json(original))) == original


def test_json_export_matches_what_the_cli_emits():
    """The GUI's export button and `voxa export --format json` must produce the
    same document, or a file's provenance depends on which button made it."""
    from voxa.ui.formatters import result_json

    result = fake_scan_result()
    assert json.loads(build_json(result)) == result_json(result)


def test_write_json_creates_missing_parent_directories(tmp_path):
    target = tmp_path / "nested" / "dir" / "scan.json"
    written = write_json(fake_scan_result(), target)
    assert written.exists()
    assert ScanResult.model_validate(json.loads(written.read_text(encoding="utf-8")))


# -- PDF: structure --------------------------------------------------------


def test_pdf_is_a_valid_single_page_document(tmp_path):
    path = write_pdf(fake_ransomware_result(), tmp_path / "r.pdf")
    assert path.read_bytes().startswith(b"%PDF-")
    assert len(pypdf.PdfReader(path).pages) == 1


def test_write_pdf_creates_missing_parent_directories(tmp_path):
    path = write_pdf(fake_scan_result(), tmp_path / "deep" / "er" / "r.pdf")
    assert path.exists()


def test_pdf_carries_a_useful_document_title(tmp_path):
    """A forwarded PDF shows its title in a reader's tab and window chrome."""
    path = write_pdf(fake_ransomware_result(), tmp_path / "r.pdf")
    metadata = pypdf.PdfReader(path).metadata
    assert metadata is not None
    assert "locker.exe" in str(metadata.title)


# -- PDF: every required field (the chunk's criterion) ---------------------


def test_pdf_contains_every_field_task_4_lists(tmp_path):
    """Task 4: "file info, verdict, confidence, model scores, explanation chart
    and timestamp"."""
    result = fake_ransomware_result()
    text = _text(write_pdf(result, tmp_path / "r.pdf"))

    # File info.
    assert result.file_name in text
    assert result.sha256 in text
    assert "100.0 KB" in text
    # Verdict and confidence.
    assert "RANSOMWARE" in text
    assert f"{result.ensemble_confidence:.1%}" in text
    # Both model scores, separately.
    assert f"{result.xgb_probability:.4f}" in text
    assert f"{result.tabnet_probability:.4f}" in text
    # The explanation chart's rows.
    assert "Why this verdict" in text
    for entry in result.explanations:
        assert entry.feature_name in text
    # Timestamp.
    assert result.scanned_at.isoformat(sep=" ", timespec="seconds") in text


def test_pdf_states_the_provenance_a_forwarded_report_needs(tmp_path):
    result = fake_ransomware_result()
    text = _text(write_pdf(result, tmp_path / "r.pdf"))
    assert result.model_version in text
    assert result.spec_version in text


def test_pdf_carries_the_research_tool_caution(tmp_path):
    """The PDF is the artifact most likely to reach somebody who never saw the
    tool, so the caution matters more here than anywhere."""
    text = _text(write_pdf(fake_scan_result(), tmp_path / "r.pdf"))
    assert " ".join(CAUTION.split()) in text


def test_pdf_lists_the_suspicious_characteristics(tmp_path):
    text = _text(write_pdf(fake_ransomware_result(), tmp_path / "r.pdf"))
    assert "Very high section entropy" in text
    assert "Unusually small import table" in text


def test_pdf_does_not_present_an_empty_rule_list_as_safe(tmp_path):
    text = _text(write_pdf(fake_scan_result(suspicious_characteristics=()), tmp_path / "r.pdf"))
    assert "None of the heuristics fired" in text
    assert "not the same as" in text


def test_pdf_explains_the_chart_direction(tmp_path):
    """A signed diverging bar chart is meaningless to a reader who does not know
    which side is which."""
    text = _text(write_pdf(fake_ransomware_result(), tmp_path / "r.pdf"))
    assert "toward ransomware" in text
    assert "toward benign" in text


def test_pdf_disagreement_is_stated(tmp_path):
    text = _text(write_pdf(fake_scan_result(models_agreed=False), tmp_path / "r.pdf"))
    assert "DISAGREE" in text


# -- PDF: the error result -------------------------------------------------


def test_error_report_shows_the_reason_and_no_probabilities(tmp_path):
    """An error result's zeros are placeholders. A PDF printing "0.0000" beside
    XGBoost would be read as a measurement by whoever receives it."""
    text = _text(write_pdf(fake_error_result(), tmp_path / "e.pdf"))

    assert "COULD NOT SCAN" in text
    assert "not a Windows executable" in text
    assert "placeholders" in text
    assert "0.0000" not in text
    assert "XGBoost" not in text
    assert "calibrated confidence" not in text


def test_error_report_is_still_one_page_with_the_caution(tmp_path):
    path = write_pdf(fake_error_result(), tmp_path / "e.pdf")
    assert len(pypdf.PdfReader(path).pages) == 1
    assert " ".join(CAUTION.split()) in _text(path)


# -- PDF: edge cases that would otherwise break the fixed layout -----------


def test_a_result_with_no_explanations_says_so(tmp_path):
    text = _text(write_pdf(fake_scan_result(explanation_count=0), tmp_path / "r.pdf"))
    assert "No explanation was recorded" in text


def test_an_all_zero_attribution_set_does_not_divide_by_zero(tmp_path):
    from voxa.core.models.scan_result import ExplanationEntry

    flat = tuple(
        ExplanationEntry(feature_name=f"f{i}", attribution_value=0.0, rank=i, rendered_text="flat")
        for i in range(1, 4)
    )
    path = write_pdf(fake_scan_result(explanations=flat), tmp_path / "r.pdf")
    assert len(pypdf.PdfReader(path).pages) == 1


def test_a_very_long_path_is_truncated_rather_than_reflowing_the_page(tmp_path):
    long_path = "C:\\" + "\\".join(f"directory_number_{i}" for i in range(40)) + "\\sample.exe"
    path = write_pdf(fake_scan_result(file_path=long_path), tmp_path / "r.pdf")
    assert len(pypdf.PdfReader(path).pages) == 1, "a long path pushed the report onto a second page"
    assert "..." in _text(path)


def test_five_explanations_with_long_sentences_still_fit_one_page(tmp_path):
    from voxa.core.models.scan_result import ExplanationEntry

    wordy = tuple(
        ExplanationEntry(
            feature_name=f"feature_number_{i}",
            attribution_value=1.0 / i,
            rank=i,
            rendered_text=(
                "This is a deliberately long plain-English explanation sentence of the "
                "sort the template can produce when it includes a population median and "
                "a qualitative remark about what the value means."
            ),
        )
        for i in range(1, 6)
    )
    path = write_pdf(fake_ransomware_result(explanations=wordy), tmp_path / "r.pdf")
    assert len(pypdf.PdfReader(path).pages) == 1


def test_a_missing_hash_renders_as_unavailable(tmp_path):
    text = _text(write_pdf(fake_error_result(sha256=""), tmp_path / "e.pdf"))
    assert "unavailable" in text
