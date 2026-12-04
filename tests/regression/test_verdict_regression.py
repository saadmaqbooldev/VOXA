"""The regression suite. Roadmap Chunk 8.2 task 3.

The roadmap calls this "the single most valuable test type for an ML-backed
tool", and the reason is that an ML pipeline has no compiler to tell you the
behaviour changed. Swap a model artifact, refit a preprocessor on a different
population, reorder the feature vector -- everything still imports, still runs,
and still returns plausible numbers. Phase 6 shipped a preprocessor fitted on
209 System32 files instead of the 7,000-row training population, and every
declared version string still matched. Only a recorded expectation catches that.

Two layers, because one is not enough:

- **Fixtures**: the committed PE files, end to end through `scan()`. Catches a
  broken extractor or validator.
- **Probes**: fixed synthetic 23-feature vectors straight through
  `InferenceEngine.predict`. Catches preprocessing, model, calibration and
  ensemble drift with far more resolution, because the committed fixtures are
  deliberately minimal and all land in the same narrow low-confidence region.

Verdicts are compared **exactly** -- a flipped verdict is never acceptable
drift. Probabilities are compared with a tolerance, since CPU reduction order
can differ by a last bit; `INFERENCE_THREADS = 1` keeps that tight.

Re-record with `python -m scripts.record_regression_baseline --force`, and
review the diff: it is a record of how the tool's behaviour changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.regression.probe_vectors import PROBE_NAMES, PROBE_VECTORS
from voxa.core.features.spec import FEATURE_SPEC_VERSION
from voxa.core.inference.engine import get_engine
from voxa.services.scan_service import ScanService

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = Path(__file__).parent / "expected_verdicts.json"

# Loose enough to absorb a differing floating-point reduction order, tight enough
# that a genuinely different model or preprocessor cannot slip through.
PROBABILITY_TOLERANCE = 1e-4

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def baseline() -> dict:
    if not BASELINE_PATH.exists():  # pragma: no cover - only before first record
        pytest.fail(
            "No regression baseline. Record one with "
            "`python -m scripts.record_regression_baseline`."
        )
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def service() -> ScanService:
    # No repository: the regression suite must not write to anybody's history.
    return ScanService(repository=None)


@pytest.fixture(scope="module")
def actual_fixture_results(baseline, service) -> dict:
    results = {}
    for entry in baseline["fixtures"]:
        path = REPO_ROOT / entry["fixture"]
        results[entry["fixture"]] = service.scan(path)
    return results


@pytest.fixture(scope="module")
def actual_probe_predictions() -> dict:
    engine = get_engine()
    return {name: engine.predict(values) for name, values in PROBE_VECTORS}


# -- the baseline file itself -----------------------------------------------


def test_baseline_covers_every_committed_fixture(baseline):
    """A fixture added without re-recording would otherwise be silently
    unprotected."""
    recorded = {entry["fixture"] for entry in baseline["fixtures"]}
    on_disk = {
        p.relative_to(REPO_ROOT).as_posix()
        for directory in ("tests/fixtures/pe", "tests/fixtures/malformed")
        for p in (REPO_ROOT / directory).glob("*")
        if p.is_file()
    }
    assert recorded == on_disk, (
        "fixtures and baseline are out of sync; re-record with "
        "`python -m scripts.record_regression_baseline --force`"
    )


def test_baseline_covers_every_probe(baseline):
    assert [p["probe"] for p in baseline["probes"]] == list(PROBE_NAMES)


def test_baseline_was_recorded_against_the_current_feature_spec(baseline):
    """The 23-feature contract is frozen (SP-1); a baseline recorded under a
    different spec is not comparable."""
    assert baseline["feature_spec_version"] == FEATURE_SPEC_VERSION


def test_baseline_matches_the_loaded_bundle(baseline):
    engine = get_engine()
    assert baseline["model_version"] == engine.model_version
    assert baseline["threshold"] == pytest.approx(engine.bundle.ensemble.threshold)


# -- layer 1: fixtures end to end ------------------------------------------


@pytest.mark.parametrize(
    "fixture", [e["fixture"] for e in json.loads(BASELINE_PATH.read_text())["fixtures"]]
)
def test_fixture_verdict_has_not_changed(baseline, actual_fixture_results, fixture: str):
    expected = next(e for e in baseline["fixtures"] if e["fixture"] == fixture)
    actual = actual_fixture_results[fixture]

    assert actual.verdict == expected["verdict"], (
        f"{fixture}: verdict changed from {expected['verdict']!r} to {actual.verdict!r}. "
        "A flipped verdict is a behaviour change, not drift."
    )
    assert actual.sha256 == expected["sha256"], f"{fixture}: the fixture file itself changed"


@pytest.mark.parametrize(
    "fixture", [e["fixture"] for e in json.loads(BASELINE_PATH.read_text())["fixtures"]]
)
def test_fixture_probabilities_have_not_drifted(baseline, actual_fixture_results, fixture: str):
    expected = next(e for e in baseline["fixtures"] if e["fixture"] == fixture)
    actual = actual_fixture_results[fixture]

    for field in ("ensemble_confidence", "xgb_probability", "tabnet_probability"):
        assert getattr(actual, field) == pytest.approx(
            expected[field], abs=PROBABILITY_TOLERANCE
        ), f"{fixture}: {field} drifted"


def test_fixture_error_messages_have_not_changed(baseline, actual_fixture_results):
    """These are user-facing strings; changing one is a UI change that should be
    deliberate."""
    for entry in baseline["fixtures"]:
        actual = actual_fixture_results[entry["fixture"]]
        assert actual.error_message == entry["error_message"], entry["fixture"]


def test_fixture_top_explanation_feature_has_not_changed(baseline, actual_fixture_results):
    """The explanation is what an analyst acts on, so a silent change in which
    feature leads is worth catching even when the verdict holds."""
    for entry in baseline["fixtures"]:
        actual = actual_fixture_results[entry["fixture"]]
        top = actual.explanations[0].feature_name if actual.explanations else None
        assert top == entry["top_feature"], entry["fixture"]


# -- layer 2: probe vectors through the engine -----------------------------


@pytest.mark.parametrize("probe", PROBE_NAMES)
def test_probe_verdict_has_not_changed(baseline, actual_probe_predictions, probe: str):
    expected = next(p for p in baseline["probes"] if p["probe"] == probe)
    actual = actual_probe_predictions[probe]
    assert actual.verdict == expected["verdict"], f"{probe}: verdict changed"


@pytest.mark.parametrize("probe", PROBE_NAMES)
def test_probe_probabilities_have_not_drifted(baseline, actual_probe_predictions, probe: str):
    """The high-resolution layer. A preprocessor refitted on a different
    population moves these even when every verdict holds, which is exactly the
    Phase 6 bug."""
    expected = next(p for p in baseline["probes"] if p["probe"] == probe)
    actual = actual_probe_predictions[probe]

    for field in (
        "ensemble_probability",
        "xgboost_raw",
        "tabnet_raw",
        "xgboost_calibrated",
        "tabnet_calibrated",
    ):
        assert getattr(actual, field) == pytest.approx(
            expected[field], abs=PROBABILITY_TOLERANCE
        ), f"{probe}: {field} drifted from {expected[field]} to {getattr(actual, field)}"


def test_probe_agreement_flags_have_not_changed(baseline, actual_probe_predictions):
    for entry in baseline["probes"]:
        actual = actual_probe_predictions[entry["probe"]]
        assert actual.models_agreed == entry["models_agreed"], entry["probe"]


def test_the_probe_set_still_spans_a_range_of_scores(actual_probe_predictions):
    """Guards the suite's own value: if every probe collapsed onto one score the
    layer would pass forever while detecting nothing. This is a property of the
    probes, deliberately asserted on XGBoost's raw output, which is the component
    that currently discriminates (see docs/limitations.md on TabNet saturation)."""
    raws = {round(p.xgboost_raw, 6) for p in actual_probe_predictions.values()}
    assert len(raws) >= 8, f"probes collapsed onto {len(raws)} distinct scores"


# -- the validation criterion: it catches a reverted artifact --------------


def test_the_suite_detects_a_swapped_model_artifact(monkeypatch, baseline):
    """The chunk's own validation criterion: "the regression suite catches a
    deliberately reverted model artifact". Rather than moving files on disk, the
    loaded booster is swapped for one that always predicts a constant, which is
    what a reverted or corrupted artifact looks like from here.
    """
    import dataclasses

    import numpy as np

    from voxa.core.inference.engine import InferenceEngine

    engine = get_engine()
    expected = next(p for p in baseline["probes"] if p["probe"] == "packed_stub_high_entropy")

    class ConstantBooster:
        def predict(self, _dmatrix):
            return np.asarray([0.5], dtype=np.float32)

    # `LoadedBundle` is a frozen dataclass, so the swap goes through `replace`
    # into a throwaway engine -- which also guarantees the real process-wide
    # singleton is left untouched for every other test.
    tampered_bundle = dataclasses.replace(engine.bundle, booster=ConstantBooster())
    tampered = InferenceEngine(tampered_bundle).predict(dict(PROBE_VECTORS[2][1]))

    assert tampered.xgboost_raw != pytest.approx(
        expected["xgboost_raw"], abs=PROBABILITY_TOLERANCE
    ), "a swapped artifact produced the recorded score, so the suite cannot detect one"
