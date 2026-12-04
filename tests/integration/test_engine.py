"""Integration tests for the inference engine and bundle registry. Roadmap
Chunk 6.2 validation: the golden-vector test passes in a fresh process, the
same input yields an identical verdict across ten runs, and loading is not
repeated between scans.

These require a real exported bundle in `models/` (built by
`python -m training.models.export_inference_bundle`), which is gitignored
along with every other model artifact -- so they skip rather than fail on a
fresh clone that has not run training yet. The registry's *rejection* paths
are tested against synthetic bundles in tmp_path and always run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pytest

from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.inference.engine import InferenceEngine, get_engine, reset_engine
from voxa.core.inference.registry import (
    MANIFEST_NAME,
    BundleManifest,
    ModelBundleError,
    ModelRegistry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "pe" / "minimal_exe.exe"

bundle_required = pytest.mark.skipif(
    not (MODELS_DIR / MANIFEST_NAME).exists(),
    reason="No exported bundle in models/; run training.models.export_inference_bundle.",
)


@pytest.fixture(autouse=True)
def _reset_singleton():
    reset_engine()
    yield
    reset_engine()


@pytest.fixture
def engine():
    return InferenceEngine(ModelRegistry(MODELS_DIR).load())


# --- Bundle validation: rejection paths (no real artifacts needed) ------------


def _write_manifest(models_dir: Path, **overrides) -> Path:
    manifest = {
        "bundle_version": "bundle_v1",
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "training_data_tag": "synthetic",
        "artifacts": {
            "preprocessor": "p.joblib",
            "xgboost": "x.json",
            "tabnet": "t.zip",
            "ensemble": "e.json",
            "calibrators": "c.joblib",
        },
        "preprocessor_fit_samples": 10,
        "created_at": "2026-10-02T00:00:00+00:00",
    }
    manifest.update(overrides)
    path = models_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_missing_manifest_is_a_fatal_bundle_error(tmp_path):
    with pytest.raises(ModelBundleError, match="No bundle manifest"):
        ModelRegistry(tmp_path).load()


def test_manifest_missing_an_artifact_key_is_rejected(tmp_path):
    _write_manifest(tmp_path, artifacts={"preprocessor": "p.joblib"})
    with pytest.raises(ModelBundleError, match="missing artifacts"):
        ModelRegistry(tmp_path).load()


def test_manifest_with_wrong_feature_spec_version_is_rejected(tmp_path):
    _write_manifest(tmp_path, feature_spec_version="9.9.9")
    with pytest.raises(ModelBundleError, match="feature spec version"):
        ModelRegistry(tmp_path).load()


def test_declared_but_absent_artifact_file_is_rejected(tmp_path):
    _write_manifest(tmp_path)
    with pytest.raises(ModelBundleError, match="does not exist"):
        ModelRegistry(tmp_path).load()


def test_manifest_round_trips_through_load(tmp_path):
    path = _write_manifest(tmp_path)
    manifest = BundleManifest.load(path)
    assert manifest.bundle_version == "bundle_v1"
    assert manifest.preprocessor_fit_samples == 10
    assert set(manifest.artifacts) >= {"preprocessor", "xgboost", "tabnet", "ensemble"}


@bundle_required
def test_wrong_population_preprocessor_is_rejected(tmp_path):
    """The failure a feature-spec-version check cannot catch: Chunk 3.2's
    System32-fit preprocessor declares the same spec version as the bundle's
    own, but was fit on a different population (209 rows, not 7000)."""
    real = BundleManifest.load(MODELS_DIR / MANIFEST_NAME)
    system32_preprocessor = MODELS_DIR / "preprocessor_v1.joblib"
    if not system32_preprocessor.exists():
        pytest.skip("Chunk 3.2's preprocessor_v1.joblib is not present.")

    # Point an otherwise-valid manifest at the wrong preprocessor.
    for name in real.artifacts.values():
        source = MODELS_DIR / name
        if source.exists():
            (tmp_path / name).write_bytes(source.read_bytes())
    swapped = dict(real.artifacts)
    swapped["preprocessor"] = "preprocessor_v1.joblib"
    (tmp_path / "preprocessor_v1.joblib").write_bytes(system32_preprocessor.read_bytes())
    _write_manifest(
        tmp_path,
        artifacts=swapped,
        preprocessor_fit_samples=real.preprocessor_fit_samples,
        training_data_tag=real.training_data_tag,
    )

    with pytest.raises(ModelBundleError, match="different population"):
        ModelRegistry(tmp_path).load()


# --- Engine behaviour (needs the real bundle) ---------------------------------


@bundle_required
def test_golden_vector_self_test_passes(engine):
    result = engine.self_test()
    assert result.verdict in ("ransomware", "benign")


@bundle_required
def test_golden_vector_self_test_passes_in_a_fresh_process():
    """Chunk 6.2 validation wording: "golden-vector test passes in a fresh
    process" -- run it in a real subprocess, not just a new object."""
    code = (
        "from voxa.core.inference.engine import get_engine; "
        "r = get_engine().self_test(); print('OK', r.verdict)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    assert "OK" in completed.stdout


@bundle_required
def test_predict_is_identical_across_ten_runs(engine):
    values = extract_features(FIXTURE).values
    results = [engine.predict(values) for _ in range(10)]

    verdicts = {r.verdict for r in results}
    probabilities = {r.ensemble_probability for r in results}
    assert len(verdicts) == 1
    assert len(probabilities) == 1  # pinned threads make this exact, not approximate


@bundle_required
def test_predict_returns_raw_and_calibrated_probabilities_and_timings(engine):
    result = engine.predict(extract_features(FIXTURE).values)

    for value in (
        result.xgboost_raw,
        result.tabnet_raw,
        result.xgboost_calibrated,
        result.tabnet_calibrated,
        result.ensemble_probability,
    ):
        assert 0.0 <= value <= 1.0

    assert result.threshold == engine.bundle.ensemble.threshold
    assert result.spec_version == FEATURE_SPEC_VERSION
    assert result.model_version == engine.bundle.model_version
    # Task 6: every stage the engine owns is measured, not estimated.
    assert result.timings.preprocess_ms > 0
    assert result.timings.xgboost_ms > 0
    assert result.timings.tabnet_ms > 0
    assert result.timings.total_ms > 0


@bundle_required
def test_predict_rejects_wrongly_ordered_features(engine):
    values = extract_features(FIXTURE).values
    scrambled = {name: values[name] for name in reversed(FEATURE_NAMES)}
    with pytest.raises(ValueError, match="frozen order"):
        engine.predict(scrambled)


@bundle_required
def test_get_engine_loads_once_and_reuses_the_same_instance():
    first = get_engine(MODELS_DIR)
    second = get_engine(MODELS_DIR)
    assert first is second


@bundle_required
def test_self_test_fails_loudly_on_a_tampered_golden_expectation(engine):
    """Task 5's purpose: a mismatched artifact must be caught immediately.
    Tampering with the recorded expectation is equivalent to the artifacts
    having drifted from it, and is reversible -- the committed golden file is
    never touched."""
    import dataclasses

    from voxa.core.inference.engine import SelfTestFailure

    assert engine.bundle.golden is not None
    tampered = json.loads(json.dumps(engine.bundle.golden))
    tampered["expected"]["ensemble_probability"] += 0.25
    drifted = InferenceEngine(dataclasses.replace(engine.bundle, golden=tampered))

    with pytest.raises(SelfTestFailure, match="ensemble_probability"):
        drifted.self_test()


@bundle_required
def test_calibrators_artifact_declares_the_frozen_spec_version():
    manifest = BundleManifest.load(MODELS_DIR / MANIFEST_NAME)
    calibrators = joblib.load(MODELS_DIR / manifest.artifacts["calibrators"])
    assert calibrators["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert set(calibrators["methods"]) == {"xgboost", "tabnet"}
