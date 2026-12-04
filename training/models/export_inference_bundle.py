"""Exports a self-consistent inference bundle. Roadmap Chunk 6.2 tasks 1 and 5.

Chunks 4.1-5.2 produced their artifacts at different times from different fits,
and two pieces the inference path needs were never persisted at all:

  * **The preprocessor the models were actually trained with.** `train_xgboost.main()`
    and `train_tabnet.main()` each fit a fresh `Preprocessor` on the EMBER-proxy
    training split and threw it away. The only saved preprocessor,
    `models/preprocessor_v1.joblib`, is Chunk 3.2's demonstration artifact, fit
    on 209 System32 binaries -- a different population, which both artifacts
    nonetheless label feature spec 1.0.0. Scoring with it would be silent
    training-serving skew.
  * **The calibrators.** Chunk 4.3 fit isotonic calibrators on the validation
    split in memory and reported their Brier scores, but never wrote them out.
    The ensemble's threshold (Chunk 5.1) was tuned on *calibrated*
    probabilities, so an inference path using raw ones would be applying that
    threshold to a different quantity than it was chosen for.

This script re-derives both from the same split and seed every earlier chunk
used, writes them beside the existing XGBoost/TabNet/ensemble artifacts, and
records a manifest plus a golden feature vector so
`voxa.core.inference.registry.ModelRegistry` can prove at startup that the
whole set belongs together.

The golden vector's features come from a real, committed PE fixture run through
the real extractor -- not synthetic numbers -- so the self-test exercises the
genuine extract -> preprocess -> predict path.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib

from training.data.ember_feature_proxy import to_feature_frame
from training.evaluation.calibrate import compare_on_validation, select_best_method
from training.evaluation.run_evaluation import (
    load_split,
    load_tabnet_model,
    load_xgboost_model,
)
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_SPEC_VERSION
from voxa.core.inference.engine import InferenceEngine
from voxa.core.inference.registry import MANIFEST_NAME, ModelRegistry
from voxa.core.preprocess import Preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
GOLDEN_PATH = REPO_ROOT / "voxa" / "core" / "inference" / "golden_vector.json"
GOLDEN_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "pe" / "minimal_exe.exe"

BUNDLE_VERSION = "bundle_v1"
TRAINING_DATA_TAG = "ember-proxy-random-70-15-15-seed42"

PREPROCESSOR_NAME = "preprocessor_inference_v1.joblib"
CALIBRATORS_NAME = "calibrators_v1.joblib"


def export_preprocessor(data: dict) -> int:
    """Refits on the same training rows the models saw. `load_split()` already
    fits one internally for its own transforms; this refits explicitly so the
    saved artifact is unambiguously the training-split fit, and returns the
    sample count the manifest records for the registry's population check."""
    train_frame = to_feature_frame(data["raw_train"])
    preprocessor = Preprocessor().fit(train_frame)
    preprocessor.save(MODELS_DIR / PREPROCESSOR_NAME)
    scaler = preprocessor._scaler  # noqa: SLF001 - the manifest records the fit size
    assert scaler is not None, "Preprocessor.fit() must leave a fitted scaler."
    return int(scaler.n_samples_seen_)


def export_calibrators(data: dict) -> dict[str, str]:
    """Refits the Chunk 4.3 calibrators on the validation split and persists
    them, selecting the method the same way Chunk 4.3 did (lower validation
    Brier score wins) so `docs/model_evaluation.md`'s reported choice and the
    shipped artifact cannot diverge."""
    xgb_model = load_xgboost_model()
    tabnet_model = load_tabnet_model()

    methods: dict[str, str] = {}
    calibrators: dict[str, object] = {}
    for name, model in (("xgboost", xgb_model), ("tabnet", tabnet_model)):
        comparison = compare_on_validation(model, data["X_val"], data["y_val"])
        method = select_best_method(comparison)
        methods[name] = method
        # CalibratedModel wraps (base_model, calibrator); only the 1-D
        # calibrator is bundle state -- the base model is already an artifact.
        calibrators[name] = comparison[method]["model"].calibrator

    joblib.dump(
        {
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "methods": methods,
            **calibrators,
        },
        MODELS_DIR / CALIBRATORS_NAME,
    )
    return methods


def write_manifest(preprocessor_fit_samples: int) -> None:
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "training_data_tag": TRAINING_DATA_TAG,
        "artifacts": {
            "preprocessor": PREPROCESSOR_NAME,
            "xgboost": "xgboost_v1.json",
            "tabnet": "tabnet_v1.zip",
            "ensemble": "ensemble_v1.json",
            "calibrators": CALIBRATORS_NAME,
            "shap_global": "shap_global_v1.joblib",
        },
        "preprocessor_fit_samples": preprocessor_fit_samples,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (MODELS_DIR / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_golden_vector() -> dict:
    """Task 5: a committed golden vector plus the output the current bundle
    actually produces for it. Regenerate this whenever the models are
    retrained -- the registry refuses to start if the recorded bundle version
    and the loaded one disagree, which is the point."""
    feature_vector = extract_features(GOLDEN_FIXTURE)

    # Load through the registry so the golden expectation is recorded from the
    # exact same path the self-test will later re-run, without the self-test.
    engine = InferenceEngine(ModelRegistry(MODELS_DIR).load())
    prediction = engine.predict(feature_vector.values)

    golden = {
        "bundle_version": BUNDLE_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "source_fixture": GOLDEN_FIXTURE.relative_to(REPO_ROOT).as_posix(),
        "sha256": feature_vector.sha256,
        "features": feature_vector.values,
        "expected": {
            "xgboost_raw": prediction.xgboost_raw,
            "tabnet_raw": prediction.tabnet_raw,
            "xgboost_calibrated": prediction.xgboost_calibrated,
            "tabnet_calibrated": prediction.tabnet_calibrated,
            "ensemble_probability": prediction.ensemble_probability,
            "verdict": prediction.verdict,
        },
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    return golden


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_split()

    fit_samples = export_preprocessor(data)
    methods = export_calibrators(data)
    write_manifest(fit_samples)

    # The golden vector must be written after the manifest, since recording it
    # requires loading the bundle the manifest describes.
    golden = write_golden_vector()

    # Prove the bundle the registry will load at startup actually passes its
    # own self-test before this script claims success.
    engine = InferenceEngine(ModelRegistry(MODELS_DIR).load())
    engine.self_test()

    print(f"Preprocessor fit on {fit_samples} rows -> models/{PREPROCESSOR_NAME}")
    print(f"Calibrators ({methods}) -> models/{CALIBRATORS_NAME}")
    print(f"Manifest -> models/{MANIFEST_NAME}")
    print(f"Golden vector -> {GOLDEN_PATH.relative_to(REPO_ROOT)}")
    print(f"Golden expectation: {golden['expected']}")
    print("Self-test passed.")


if __name__ == "__main__":
    main()
