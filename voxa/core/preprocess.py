"""Fitted preprocessing transform, shared identically by training and inference.
Roadmap Chunk 3.2.

The whole point of this module existing separately from training/data/preprocess.py
is the training-serving parity guarantee: `Preprocessor.transform()` is the exact
same code whether it's called on a pandas DataFrame of many rows during training
(training/data/preprocess.py) or on a single dict of values coming out of
extract_features() at inference time (voxa/services/scan_service.py, Phase 6).
tests/unit/test_preprocess.py's parity test asserts both paths produce numerically
identical output and must stay in CI.

Steps, in order, fit on the training split only:
  1. Sentinel-aware imputation: mean_section_entropy/max_section_entropy use -1.0
     to mean "this PE had zero sections" (docs/feature_spec.md), which is real
     information, not a missing value in the statistical sense -- but a raw -1.0
     would corrupt a log1p/scaling step built for the 0-8 bit entropy range, so it
     is treated as missing for the purpose of this transform and imputed with the
     training median. Every other feature is FEATURE_METADATA "always_present" or
     "zero_if_absent", i.e. never actually missing -- no imputation needed there.
  2. log1p on the size/count-shaped features identified in the EDA
     (docs/eda_report.md's per-feature table) as heavy-tailed in raw scale (e.g.
     size_of_image: mean ~2.7M, std ~69M in the EMBER proxy sample -- std three
     orders of magnitude above the mean is exactly the shape log1p exists for).
     Entropy features are already bounded [0, 8] and are not log-transformed.
  3. StandardScaler, fit on the (imputed, log1p'd) training data.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION

SENTINEL_FEATURES: tuple[str, ...] = ("mean_section_entropy", "max_section_entropy")

LOG1P_FEATURES: tuple[str, ...] = (
    "size_of_code",
    "size_of_initialized_data",
    "size_of_uninitialized_data",
    "size_of_image",
    "size_of_headers",
    "imported_dll_count",
    "imported_function_count",
    "exported_function_count",
    "suspicious_api_import_count",
    "resource_count",
)


class PreprocessorVersionMismatch(ValueError):
    """Raised when a loaded preprocessor artifact was fit under a different
    FEATURE_SPEC_VERSION than the one currently frozen -- roadmap Chunk 2.3 task 5's
    versioning guarantee, extended to the preprocessor artifact."""


def _replace_sentinels_with_nan(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for feature in SENTINEL_FEATURES:
        frame.loc[frame[feature] == -1.0, feature] = np.nan
    return frame


def _apply_log1p(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for feature in LOG1P_FEATURES:
        frame[feature] = np.log1p(frame[feature].clip(lower=0))
    return frame


class Preprocessor:
    """Fit once on a training split, then call `transform` identically in
    training and inference. Not thread-safe to fit concurrently; safe to call
    `transform` concurrently once fitted (no mutable state is touched)."""

    def __init__(self) -> None:
        self._medians: dict[str, float] | None = None
        self._scaler: StandardScaler | None = None

    @property
    def is_fitted(self) -> bool:
        return self._scaler is not None

    def fit(self, frame: pd.DataFrame) -> Preprocessor:
        """Fit on a DataFrame with (at least) the 23 FEATURE_NAMES columns.
        Call this on the training split only -- never on validation or test."""
        ordered = frame[list(FEATURE_NAMES)].astype(float)
        ordered = _replace_sentinels_with_nan(ordered)
        # A column that is entirely missing in the training split has an
        # undefined (NaN) median; fall back to 0.0 rather than leaving NaN in
        # place, which would poison log1p/StandardScaler downstream. This is a
        # defensive fallback for a degenerate training set, not expected for a
        # real FEATURE_METADATA "always_present" field in production.
        raw_medians = ordered.median().to_dict()
        self._medians = {k: (0.0 if pd.isna(v) else v) for k, v in raw_medians.items()}
        ordered = ordered.fillna(self._medians)
        ordered = _apply_log1p(ordered)
        self._scaler = StandardScaler().fit(ordered.to_numpy())
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Training-side path: many rows at once."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor.fit() must be called before transform().")
        assert self._medians is not None and self._scaler is not None

        ordered = frame[list(FEATURE_NAMES)].astype(float)
        ordered = _replace_sentinels_with_nan(ordered)
        ordered = ordered.fillna(self._medians)
        ordered = _apply_log1p(ordered)
        return self._neutralise_degenerate(self._scaler.transform(ordered.to_numpy()))

    def degenerate_features(self) -> tuple[str, ...]:
        """Features that were constant across the entire training split.

        A constant column carries no information: no tree can split on it and no
        network weight can learn from it. Which features these are is a property
        of the fitted artifact, so it is exposed rather than hardcoded -- a
        preprocessor fit on better data would report none.
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor.fit() must be called first.")
        assert self._scaler is not None
        variances = getattr(self._scaler, "var_", None)
        if variances is None:
            return ()
        return tuple(
            name for index, name in enumerate(FEATURE_NAMES) if float(variances[index]) == 0.0
        )

    def _neutralise_degenerate(self, scaled: np.ndarray) -> np.ndarray:
        """Force constant-at-fit-time columns to 0.0, which is what the models
        were trained on.

        **Why this is a correctness fix and not a hack.** `StandardScaler` sets
        `scale_ = 1.0` for a zero-variance column purely to avoid dividing by
        zero; it does not mean the column is meaningfully scaled. With
        `mean_ = 0.0` as well, the "scaled" output is the raw input value,
        unbounded and on whatever scale the PE header happens to use.

        In this project's proxy training table four features are unreconstructable
        from EMBER's raw JSONL (`training/data/ember_feature_proxy.py::MISSING_FIELDS`),
        so they arrive as all-NaN, are median-imputed to a constant 0.0, and the
        models train on a column of zeros. At inference a real PE supplies real
        values, and `image_base` in particular is not log1p'd, so a 64-bit default
        base of 0x140000000 reaches the model as **5,368,709,120** while every
        properly-scaled feature sits within roughly [-2.5, 11.3].

        That is a train/serve mismatch, not a feature. XGBoost absorbs it because
        trees never split on a constant column, but TabNet is a neural network:
        measured, its logit gap ran to -1.7e7 and softmax saturated to exactly
        0.0000 for every real file, so the ensemble silently became
        `xgboost_weight x xgb_calibrated` and could never reach its own decision
        threshold. Presenting these columns the way training presented them --
        as zeros -- restores the match. Measured after the change, TabNet's logit
        gap returns to around -3 and its output varies again.

        Deliberately general: any zero-variance column is neutralised, not a
        hardcoded list of four names. A preprocessor fit on data where those
        features vary will report no degenerate columns and this becomes a no-op.
        """
        assert self._scaler is not None
        variances = getattr(self._scaler, "var_", None)
        if variances is None:  # pragma: no cover - a scaler always has var_ once fitted
            return scaled
        degenerate = np.asarray(variances) == 0.0
        if not degenerate.any():
            return scaled
        scaled = np.array(scaled, copy=True)
        scaled[..., degenerate] = 0.0
        return scaled

    def transform_single(self, values: dict[str, float]) -> np.ndarray:
        """Inference-side path: one FeatureVector.values dict, as produced by
        voxa.core.features.extract_features(...).values. Must be numerically
        identical to transform() on the equivalent single-row DataFrame -- that
        equivalence is exactly what tests/unit/test_preprocess.py's parity test
        checks, and what keeps training and inference from silently drifting
        apart (roadmap §2's training-serving-skew guarantee)."""
        frame = pd.DataFrame([values])
        return self.transform(frame)[0]

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted Preprocessor.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "feature_spec_version": FEATURE_SPEC_VERSION,
                "medians": self._medians,
                "scaler": self._scaler,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> Preprocessor:
        data = joblib.load(path)
        if data["feature_spec_version"] != FEATURE_SPEC_VERSION:
            raise PreprocessorVersionMismatch(
                f"Preprocessor at {path} was fit under feature spec version "
                f"{data['feature_spec_version']!r}, but the frozen spec is "
                f"{FEATURE_SPEC_VERSION!r}. Refuse to load a mismatched artifact."
            )
        obj = cls()
        obj._medians = data["medians"]
        obj._scaler = data["scaler"]
        return obj
