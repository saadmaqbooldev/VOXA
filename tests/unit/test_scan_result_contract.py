"""The SP-3 freeze, enforced. Roadmap §Synchronisation points: "SP-3 ·
`ScanResult` contract -- before 7.1 starts -- every field the UI will render,
fixed, so UI and backend can diverge safely."

A comment saying "frozen" freezes nothing. These tests are the mechanism: the
field sets are pinned against literals in the module, the full shape is pinned
against a committed JSON Schema, and the rendering rules the UI depends on are
pinned against behaviour. Renaming a field, changing a type, or adding one
without updating the manifest and regenerating the schema fails here -- which
is the point, because the alternative is a GUI that breaks at runtime on a
field the backend quietly renamed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.prediction import StageTimings
from voxa.core.models.scan_result import (
    EXPLANATION_FIELDS,
    SCAN_RESULT_FIELDS,
    SCAN_RESULT_SCHEMA_VERSION,
    ExplanationEntry,
    ScanResult,
)
from voxa.testing.fakes import (
    fake_error_result,
    fake_features,
    fake_ransomware_result,
    fake_scan_result,
)

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docs" / "scan_result_schema.json"

REGENERATE = (
    "If the contract change is intended: update the manifest in "
    "voxa/core/models/scan_result.py, regenerate docs/scan_result_schema.json, "
    "and bump SCAN_RESULT_SCHEMA_VERSION."
)


# -- the field-set freeze --------------------------------------------------


def test_scan_result_fields_match_the_frozen_manifest():
    assert tuple(ScanResult.model_fields) == SCAN_RESULT_FIELDS, REGENERATE


def test_explanation_fields_match_the_frozen_manifest():
    assert tuple(ExplanationEntry.model_fields) == EXPLANATION_FIELDS, REGENERATE


def test_manifest_has_no_duplicates_and_is_non_empty():
    assert len(set(SCAN_RESULT_FIELDS)) == len(SCAN_RESULT_FIELDS)
    assert len(set(EXPLANATION_FIELDS)) == len(EXPLANATION_FIELDS)
    assert SCAN_RESULT_FIELDS and EXPLANATION_FIELDS


def test_every_fr8_field_the_ui_renders_is_present():
    """FR-8's enumerated fields, named explicitly rather than inferred from the
    manifest -- so dropping one is caught even if the manifest is updated to
    match."""
    required = {
        "file_name",
        "file_path",
        "sha256",
        "file_size",
        "scanned_at",
        "verdict",
        "ensemble_confidence",
        "xgb_probability",
        "tabnet_probability",
        "models_agreed",
        "model_version",
        "spec_version",
        "duration_ms",
        "features",
        "explanations",
    }
    assert required <= set(SCAN_RESULT_FIELDS)


# -- the full-shape freeze -------------------------------------------------


def test_committed_json_schema_still_matches_the_model():
    """Catches what a field-name manifest cannot: a changed type, a dropped
    `Literal` member, a changed default, or an altered nested model."""
    committed = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert ScanResult.model_json_schema() == committed, REGENERATE


def test_schema_version_is_declared():
    assert SCAN_RESULT_SCHEMA_VERSION.count(".") == 2


def test_verdict_literal_is_exactly_the_three_states():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert set(schema["properties"]["verdict"]["enum"]) == {"ransomware", "benign", "error"}


# -- the rendering rules the UI depends on ---------------------------------


def test_json_round_trip_is_lossless():
    """`--json` output (Chunk 7.1 task 2) is `model_dump(mode="json")`; it has
    to come back as an equal model or the machine-readable output is lying
    about something."""
    original = fake_ransomware_result()
    restored = ScanResult.model_validate(json.loads(original.model_dump_json()))
    assert restored == original


def test_features_must_be_the_frozen_23_in_order():
    scrambled = dict(reversed(list(fake_features().items())))
    with pytest.raises(ValidationError):
        fake_scan_result(features=scrambled)


def test_partial_feature_vector_is_rejected():
    partial = {name: 0.0 for name in FEATURE_NAMES[:-1]}
    with pytest.raises(ValidationError):
        fake_scan_result(features=partial)


def test_error_result_may_carry_no_features():
    """The one documented exception: extraction is what failed, so there is
    nothing to report."""
    result = fake_error_result()
    assert result.verdict == "error"
    assert result.features == {}
    assert result.explanations == ()
    assert result.error_message


def test_result_is_immutable_so_a_ui_cannot_edit_history():
    result = fake_scan_result()
    with pytest.raises(ValidationError):
        result.verdict = "ransomware"  # type: ignore[misc]


def test_explanations_are_ranked_from_one_without_gaps():
    ranks = [entry.rank for entry in fake_scan_result(explanation_count=5).explanations]
    assert ranks == [1, 2, 3, 4, 5]


def test_timings_total_is_the_sum_of_its_stages():
    timings = StageTimings(
        extraction_ms=1.0,
        preprocess_ms=2.0,
        xgboost_ms=4.0,
        tabnet_ms=8.0,
        ensemble_ms=16.0,
        explain_ms=32.0,
    )
    assert timings.total_ms == pytest.approx(63.0)


def test_omitted_optional_fields_default_rather_than_failing():
    """A UI built against the contract must be able to construct a minimal
    result; the optional tail is what makes the fake implementation SP-3 asks
    for possible."""
    minimal = ScanResult(
        file_name="a.exe",
        file_path="a.exe",
        sha256="0" * 64,
        file_size=1,
        scanned_at=fake_scan_result().scanned_at,
        verdict="benign",
        ensemble_confidence=0.0,
        xgb_probability=0.0,
        tabnet_probability=0.0,
        models_agreed=True,
        model_version="m",
        spec_version="1.0.0",
        duration_ms=0.0,
        features={},
    )
    assert minimal.explanations == ()
    assert minimal.suspicious_characteristics == ()
    assert minimal.error_message is None
    assert minimal.timings.total_ms == 0.0


# -- the fakes themselves --------------------------------------------------


def test_fakes_are_marked_as_fake_so_no_number_can_be_quoted_as_real():
    for result in (fake_scan_result(), fake_ransomware_result(), fake_error_result()):
        assert result.model_version == "fake"


def test_fake_features_rejects_a_name_that_is_not_a_voxa_feature():
    with pytest.raises(KeyError):
        fake_features(not_a_feature=1.0)
