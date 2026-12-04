"""Calibrates model probabilities. Roadmap Chunk 4.3, task 1.

Takes an already-fitted, already-tuned model from Chunks 4.1/4.2 -- this
module never trains a classifier, only a probability-recalibration layer on
top of one. Fit and compared entirely on the validation split, never test, so
nothing here leaks into `training/evaluation/evaluate.py`'s held-out numbers.

Implemented as classic Platt scaling / isotonic regression on the model's raw
positive-class score -- a 1-D `LogisticRegression`/`IsotonicRegression` fit on
`(raw_proba, y_val)` -- rather than `sklearn.calibration.CalibratedClassifierCV`.
`CalibratedClassifierCV` (even wrapped in `FrozenEstimator`) still runs
sklearn's fitted-state/estimator-tag checks on the wrapped model, and neither
Chunk 4.1's loaded XGBoost booster nor Chunk 4.2's `TabNetClassifier.load_model()`
sets the attributes those checks look for, despite both having fully working
`predict_proba`. The 1-D approach sidesteps that entirely and is the textbook
definition of Platt scaling anyway.

**Confidence shown to the user (FR-3) must come from calibrated
probabilities**, per the roadmap -- this module is what produces those.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


class CalibratedModel:
    """A base model plus a fitted 1-D calibrator mapping its raw positive-
    class probability to a calibrated one. `predict_proba` is the only
    interface `training/evaluation/evaluate.py` needs."""

    def __init__(self, base_model: Any, calibrator: Any, method: str):
        self.base_model = base_model
        self.calibrator = calibrator
        self.method = method

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            calibrated = self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        else:
            calibrated = self.calibrator.predict(raw)
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return np.column_stack([1 - calibrated, calibrated])


def calibrate(
    model: Any, X_val: np.ndarray, y_val: np.ndarray, method: str = "sigmoid"
) -> CalibratedModel:
    """Platt scaling (`method="sigmoid"`) or isotonic regression
    (`method="isotonic"`), fit on the validation split's raw scores -- the
    base model itself is never refit here."""
    raw = model.predict_proba(X_val)[:, 1]
    if method == "sigmoid":
        calibrator: Any = LogisticRegression()
        calibrator.fit(raw.reshape(-1, 1), y_val)
    elif method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw, y_val)
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    return CalibratedModel(model, calibrator, method)


def reliability_curve(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
    return {
        "fraction_of_positives": frac_pos.tolist(),
        "mean_predicted_value": mean_pred.tolist(),
    }


def compare_on_validation(model: Any, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Task 1: fit both Platt and isotonic on validation, compare Brier score
    and reliability curve before/after -- all on validation, per the
    roadmap's own wording ("compare Brier scores and reliability curves
    before and after" calibrating "on the validation split")."""
    proba_before = model.predict_proba(X_val)[:, 1]
    results: dict = {
        "uncalibrated": {
            "brier": float(brier_score_loss(y_val, proba_before)),
            "reliability_curve": reliability_curve(y_val, proba_before),
        }
    }
    for method in ("sigmoid", "isotonic"):
        calibrated_model = calibrate(model, X_val, y_val, method=method)
        proba_after = calibrated_model.predict_proba(X_val)[:, 1]
        results[method] = {
            "model": calibrated_model,
            "brier": float(brier_score_loss(y_val, proba_after)),
            "reliability_curve": reliability_curve(y_val, proba_after),
        }
    return results


def select_best_method(results: dict) -> str:
    """Lower validation Brier score wins between sigmoid/isotonic --
    "uncalibrated" is excluded by construction (the roadmap requires
    calibrating, not deciding not to)."""
    candidates = {k: v["brier"] for k, v in results.items() if k != "uncalibrated"}
    return min(candidates, key=lambda k: candidates[k])
