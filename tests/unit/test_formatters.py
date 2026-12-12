"""Rendering and exit-code policy. Roadmap Chunk 7.1 tasks 2, 3 and 4.

These are unit tests because `voxa/ui/formatters.py` is pure: every function
either returns a value or writes to a `Console` it was handed, so the whole
module is testable without a process, a database or a model. The exit-code
policy in particular is worth pinning here rather than only through the CLI --
"a detection outranks a failure" is a decision, and a decision that only exists
inside a command body is one nobody can find later.
"""

from __future__ import annotations

import io
import json

import pytest
from rich.console import Console

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.scan_result import ScanResult
from voxa.testing.fakes import (
    fake_error_result,
    fake_ransomware_result,
    fake_scan_result,
)
from voxa.ui.formatters import (
    CAUTION,
    EXIT_BENIGN,
    EXIT_ERROR,
    EXIT_RANSOMWARE,
    exit_code_for,
    exit_code_for_batch,
    format_probability,
    format_size,
    render_history,
    render_result,
    render_summary,
    result_json,
    verdict_text,
)


def _render(fn, *args, width: int = 200, **kwargs) -> str:
    """A wide console so assertions are about content, not where Rich chose to
    wrap. `no_color` keeps ANSI escapes out of the asserted strings."""
    buffer = io.StringIO()
    console = Console(
        file=buffer, width=width, no_color=True, highlight=False, legacy_windows=False
    )
    fn(*args, console, **kwargs)
    return buffer.getvalue()


# -- exit codes (task 4) ---------------------------------------------------


def test_exit_codes_are_the_documented_three():
    assert (EXIT_BENIGN, EXIT_RANSOMWARE, EXIT_ERROR) == (0, 1, 2)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (fake_scan_result(), EXIT_BENIGN),
        (fake_ransomware_result(), EXIT_RANSOMWARE),
        (fake_error_result(), EXIT_ERROR),
    ],
)
def test_exit_code_for_one_result(result: ScanResult, expected: int):
    assert exit_code_for(result) == expected


def test_batch_exit_code_lets_a_detection_outrank_a_failure():
    """The decision worth pinning: one unparseable file must not mask one
    flagged file, so ransomware wins over error."""
    mixed = [fake_scan_result(), fake_error_result(), fake_ransomware_result()]
    assert exit_code_for_batch(mixed) == EXIT_RANSOMWARE


def test_batch_exit_code_reports_a_failure_when_nothing_was_flagged():
    assert exit_code_for_batch([fake_scan_result(), fake_error_result()]) == EXIT_ERROR


def test_batch_exit_code_is_zero_when_everything_was_benign():
    assert exit_code_for_batch([fake_scan_result(), fake_scan_result()]) == EXIT_BENIGN


def test_empty_batch_is_not_an_error():
    """An empty directory is a legitimate outcome, reported in the summary
    line rather than as a failure exit."""
    assert exit_code_for_batch([]) == EXIT_BENIGN


# -- scalars ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [(512, "512 B"), (2048, "2.0 KB"), (5 * 1024 * 1024, "5.0 MB")],
)
def test_format_size(value: int, expected: str):
    assert format_size(value) == expected


def test_format_probability_keeps_four_decimals():
    assert format_probability(0.12345) == "0.1235"


def test_verdict_text_falls_back_instead_of_raising_on_an_unknown_verdict():
    """A renderer should not be the thing that crashes if the contract later
    gains a fourth state."""
    assert "FUTURE" in verdict_text("future").plain.upper()


def test_result_json_is_serialisable_and_reparses_as_an_equal_model():
    original = fake_ransomware_result()
    payload = result_json(original)
    assert ScanResult.model_validate(json.loads(json.dumps(payload))) == original


# -- single-result rendering (task 2) --------------------------------------


def test_benign_result_shows_verdict_confidence_and_both_model_scores():
    text = _render(render_result, fake_scan_result())
    assert "BENIGN" in text
    assert "14.8%" in text  # the calibrated ensemble confidence
    assert "XGBoost" in text and "0.1216" in text
    assert "TabNet" in text and "0.1904" in text


def test_both_model_scores_are_shown_separately_not_only_the_ensemble():
    """The hybrid design is a stated requirement; the interface has to make it
    visible rather than hiding it behind one blended number."""
    result = fake_scan_result()
    text = _render(render_result, result)
    assert format_probability(result.xgb_probability) in text
    assert format_probability(result.tabnet_probability) in text


def test_ransomware_result_renders_its_verdict_and_findings():
    text = _render(render_result, fake_ransomware_result())
    assert "RANSOMWARE" in text
    assert "Very high section entropy" in text


def test_explanations_are_rendered_in_rank_order_with_signed_values():
    text = _render(render_result, fake_scan_result(explanation_count=3))
    assert "Why:" in text
    assert "+0.8142" in text  # pushes toward ransomware
    assert "-0.6238" in text  # pushes toward benign
    assert text.index("max_section_entropy") < text.index("imported_function_count")


def test_disagreement_is_surfaced_not_hidden():
    text = _render(render_result, fake_scan_result(models_agreed=False))
    assert "DISAGREE" in text


def test_empty_rule_list_is_not_presented_as_safe():
    """`voxa/core/rules.py` is explicit that no rule firing is not the same as
    benign, and the renderer has to say so."""
    text = _render(render_result, fake_scan_result(suspicious_characteristics=()))
    assert "None of the heuristics fired" in text
    assert "not the same as 'safe'" in text


def test_caution_line_is_shown_by_default_and_suppressible():
    assert CAUTION.split(".")[0] in _render(render_result, fake_scan_result())
    assert CAUTION not in _render(render_result, fake_scan_result(), show_caution=False)


def test_error_result_prints_the_user_message_and_no_probabilities():
    """An error result's zeros are placeholders; printing them beside the word
    ERROR would read as a measurement."""
    text = _render(render_result, fake_error_result())
    assert "ERROR" in text
    assert "not a Windows executable" in text
    assert "Confidence" not in text
    assert "0.0000" not in text


def test_error_result_with_no_hash_does_not_render_an_empty_field():
    text = _render(render_result, fake_error_result(sha256=""))
    assert "SHA-256" not in text


def test_features_table_is_opt_in_and_lists_all_23_in_frozen_order():
    without = _render(render_result, fake_scan_result())
    assert "Extracted features" not in without

    with_features = _render(render_result, fake_scan_result(), show_features=True)
    assert "Extracted features" in with_features
    # Sliced from the table's own heading: feature names also appear in the
    # explanation rows above it, and indexing the whole string would find
    # those instead.
    table = with_features[with_features.index("Extracted features") :]
    positions = [table.index(name) for name in FEATURE_NAMES]
    assert positions == sorted(positions), "the 23 must render in frozen order"


# -- history and summary ---------------------------------------------------


def test_history_table_lists_each_scan_with_its_verdict():
    text = _render(render_history, [fake_scan_result(), fake_ransomware_result()])
    assert "sample.exe" in text and "BENIGN" in text
    assert "locker.exe" in text and "RANSOMWARE" in text


def test_history_shows_dashes_rather_than_zeros_for_a_failed_scan():
    text = _render(render_history, [fake_error_result()])
    assert "ERROR" in text
    assert "0.0000" not in text


def test_empty_history_says_so():
    assert "No scans in history" in _render(render_history, [])


def test_summary_counts_every_verdict_and_names_the_failures():
    results = [
        fake_scan_result(),
        fake_scan_result(),
        fake_ransomware_result(),
        fake_error_result(file_name="broken.exe"),
    ]
    text = _render(render_summary, results)
    assert "4 file(s) scanned" in text
    assert "1 flagged" in text
    assert "2 benign" in text
    assert "1 failed" in text
    assert "broken.exe" in text


def test_summary_omits_the_failure_list_when_nothing_failed():
    text = _render(render_summary, [fake_scan_result()])
    assert "Failed files" not in text
