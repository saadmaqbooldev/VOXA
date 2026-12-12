"""`InferenceEngine` -- load the bundle once, predict fast. Roadmap Chunk 6.2
tasks 2-6.

Loading dominates per-scan latency (the TabNet zip and XGBoost JSON are
megabytes each), so `get_engine()` builds exactly one engine per process and
every scan reuses it. Inference is pinned to CPU with a fixed thread count so
one scan cannot saturate the machine (task 4) -- and, as a useful side effect,
so a single-threaded reduction order makes repeated predictions on the same
input bit-identical, which is what makes task 5's golden-vector self-test and
the "identical verdict across ten runs" criterion meaningful rather than
approximately true.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xgboost as xgb

from voxa.config import settings
from voxa.core.ensemble import combine, is_disagreement
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.inference.registry import LoadedBundle, ModelBundleError, ModelRegistry
from voxa.core.models.prediction import PredictionResult, StageTimings
from voxa.core.models.scan_result import Verdict

INFERENCE_THREADS = 1
GOLDEN_TOLERANCE = 1e-6


class SelfTestFailure(RuntimeError):
    """Raised when the committed golden vector does not reproduce through the
    loaded bundle -- i.e. a corrupted or mismatched artifact (task 5)."""


def _pin_cpu_threads(threads: int = INFERENCE_THREADS) -> None:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        # Torch only allows this before any parallel work has started; a second
        # engine in the same process is fine with whatever the first one set.
        pass


class InferenceEngine:
    def __init__(self, bundle: LoadedBundle, threads: int = INFERENCE_THREADS):
        self._bundle = bundle
        self._threads = threads
        _pin_cpu_threads(threads)

    @property
    def bundle(self) -> LoadedBundle:
        return self._bundle

    @property
    def model_version(self) -> str:
        return self._bundle.model_version

    def _calibrate(self, calibrator: Any, method: str, raw: float) -> float:
        value = np.asarray([raw], dtype=np.float64)
        if method == "sigmoid":
            calibrated = calibrator.predict_proba(value.reshape(-1, 1))[:, 1]
        else:
            calibrated = calibrator.predict(value)
        return float(np.clip(calibrated, 0.0, 1.0)[0])

    def predict(self, values: dict[str, float]) -> PredictionResult:
        """`values` is one `FeatureVector.values` dict, exactly as
        `voxa.core.features.extract_features()` produces it. The preprocessing
        step goes through `Preprocessor.transform_single`, the same code path
        training used -- that shared path is the training-serving parity
        guarantee tests/unit/test_preprocess.py pins in CI."""
        if tuple(values.keys()) != FEATURE_NAMES:
            raise ValueError("predict() expects the 23 FEATURE_NAMES, in frozen order.")

        start = time.perf_counter()
        x = self._bundle.preprocessor.transform_single(values)
        preprocess_ms = (time.perf_counter() - start) * 1000

        row = np.asarray(x, dtype=np.float32).reshape(1, -1)

        start = time.perf_counter()
        xgb_raw = float(
            self._bundle.booster.predict(xgb.DMatrix(row, feature_names=list(FEATURE_NAMES)))[0]
        )
        xgboost_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        tabnet_raw = float(self._bundle.tabnet.predict_proba(row)[0, 1])
        tabnet_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        methods = self._bundle.calibration_methods
        xgb_cal = self._calibrate(
            self._bundle.xgboost_calibrator, methods.get("xgboost", "isotonic"), xgb_raw
        )
        tabnet_cal = self._calibrate(
            self._bundle.tabnet_calibrator, methods.get("tabnet", "isotonic"), tabnet_raw
        )
        ensemble_probability = combine(self._bundle.ensemble, xgb_cal, tabnet_cal)
        ensemble_ms = (time.perf_counter() - start) * 1000

        threshold = self._bundle.ensemble.threshold
        verdict: Verdict = "ransomware" if ensemble_probability >= threshold else "benign"

        return PredictionResult(
            xgboost_raw=xgb_raw,
            tabnet_raw=tabnet_raw,
            xgboost_calibrated=xgb_cal,
            tabnet_calibrated=tabnet_cal,
            ensemble_probability=ensemble_probability,
            verdict=verdict,
            # Agreement is judged on the calibrated probabilities, since those
            # are the ones the ensemble actually combined.
            models_agreed=not is_disagreement(xgb_cal, tabnet_cal),
            threshold=threshold,
            model_version=self._bundle.model_version,
            spec_version=FEATURE_SPEC_VERSION,
            timings=StageTimings(
                preprocess_ms=preprocess_ms,
                xgboost_ms=xgboost_ms,
                tabnet_ms=tabnet_ms,
                ensemble_ms=ensemble_ms,
            ),
        )

    def self_test(self, tolerance: float = GOLDEN_TOLERANCE) -> PredictionResult:
        """Task 5: run the committed golden feature vector through the full
        path and assert the recorded expectation still holds. A mismatch means
        the artifacts on disk are not the ones the golden file was recorded
        against -- corrupted, swapped, or legitimately retrained without
        regenerating the bundle."""
        golden = self._bundle.golden
        if golden is None:
            raise SelfTestFailure(
                "No golden_vector.json beside voxa/core/inference/registry.py. "
                "Generate it with `python -m training.models.export_inference_bundle`."
            )

        result = self.predict(golden["features"])
        expected = golden["expected"]
        for field_name in (
            "xgboost_raw",
            "tabnet_raw",
            "xgboost_calibrated",
            "tabnet_calibrated",
            "ensemble_probability",
        ):
            actual = getattr(result, field_name)
            if abs(actual - expected[field_name]) > tolerance:
                raise SelfTestFailure(
                    f"Golden-vector self-test failed on {field_name}: expected "
                    f"{expected[field_name]!r}, got {actual!r} (tolerance {tolerance}). "
                    "The loaded artifacts do not match the recorded golden output."
                )
        if result.verdict != expected["verdict"]:
            raise SelfTestFailure(
                f"Golden-vector self-test failed on verdict: expected "
                f"{expected['verdict']!r}, got {result.verdict!r}."
            )
        return result


_ENGINE: InferenceEngine | None = None


def get_engine(models_dir: Path | None = None, run_self_test: bool = True) -> InferenceEngine:
    """Task 2: one engine per process, built on first use and reused by every
    scan thereafter. `reset_engine()` exists for tests; production code should
    never need it."""
    global _ENGINE
    if _ENGINE is None:
        registry = ModelRegistry(models_dir or settings.models_dir, settings.bundle_manifest)
        _ENGINE = InferenceEngine(registry.load())
        if run_self_test:
            _ENGINE.self_test()
    return _ENGINE


def current_engine() -> InferenceEngine | None:
    """The loaded engine, or None if nothing has loaded one yet -- without
    building it. For callers that want a detail only the bundle knows (the GUI
    draws the operating threshold on its confidence gauge) but must not trigger
    a multi-second model load to get it, and must not reach into module
    privates to ask."""
    return _ENGINE


def unused_feature_names() -> tuple[str, ...]:
    """The features the loaded bundle's preprocessor found constant at fit time, and
    therefore replaces with the training constant before either model sees the row
    (ADR 0004).

    These are the features whose real value an analyst can read in the scan report but
    which contributed **nothing** to the verdict -- a distinction the report has to make,
    because showing `image_base = 5368709120` beside a confidence score implies the one
    informed the other, and here it did not.

    Deliberately built on `current_engine()` rather than `get_engine()`: a renderer must
    never trigger a multi-second model load just to label a column, so a process that
    has not loaded a bundle gets an empty tuple and the report simply omits the marking.
    Every failure degrades the same way, because a rendering helper must not be able to
    take a scan report down.
    """
    engine = current_engine()
    if engine is None:
        return ()
    try:
        return tuple(engine.bundle.preprocessor.degenerate_features())
    except Exception:  # noqa: BLE001 - a display hint, never a failure path
        return ()


def reset_engine() -> None:
    global _ENGINE
    _ENGINE = None


__all__ = [
    "InferenceEngine",
    "ModelBundleError",
    "SelfTestFailure",
    "current_engine",
    "get_engine",
    "reset_engine",
    "unused_feature_names",
]
