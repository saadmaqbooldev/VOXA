"""Evaluates a calibrated model's test-set performance. Roadmap Chunk 4.3,
tasks 2-3.

**Split-scenario scope, stated plainly**: the roadmap asks for per-scenario
evaluation across all three Chunk 3.1 split scenarios (random, family-
disjoint, temporal). Those three scenarios are built from BODMAS's real
metadata (sha256/label/family/timestamp) and don't need raw binaries to
exist -- but evaluating a *model* on them does, since a model needs real
23-feature vectors for the files in each split, and BODMAS's raw binaries
were never acquired (the carried gap from every prior phase, most recently
`docs/xgboost_results.md` and `docs/tabnet_training.md`). This module only
evaluates the one scenario that has real feature vectors behind it: the
random 70/15/15 EMBER-proxy split already used throughout Chunks 3.3/4.1/4.2.
Family-disjoint and temporal evaluation stay structurally ready (the split
files already exist in `data/processed/splits/`) but produce no numbers here
until BODMAS's raw binaries are acquired and extracted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_curve

from training.models.baseline import evaluate as compute_metric_set


def tune_threshold_for_max_fpr(
    y_val: np.ndarray, proba_val: np.ndarray, max_fpr: float = 0.02
) -> dict:
    """Task 3: pick the validation-ROC operating point with the highest
    recall among thresholds whose false-positive rate does not exceed
    `max_fpr` -- the charter's ensemble-level target (`docs/charter.md`);
    the individual XGBoost/TabNet models are held to the same bar here since
    no ensemble exists yet (Phase 5)."""
    fpr, tpr, thresholds = roc_curve(y_val, proba_val)
    eligible = fpr <= max_fpr
    if not eligible.any():
        idx = int(np.argmin(fpr))
        target_met = False
    else:
        idx = int(np.argmax(np.where(eligible, tpr, -1.0)))
        target_met = True
    return {
        "threshold": float(thresholds[idx]),
        "val_fpr": float(fpr[idx]),
        "val_tpr": float(tpr[idx]),
        "target_fpr": max_fpr,
        "target_met": target_met,
    }


def evaluate_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    y_pred = (proba >= threshold).astype(int)
    return compute_metric_set(y_true, y_pred, proba)


def evaluate_model(
    name: str,
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_fpr: float = 0.02,
) -> dict:
    """Tasks 2-3 for one already-calibrated model: threshold tuned on
    validation (task 3), applied once to test (task 2) -- never re-tuned
    against test, which would be test-set leakage, and computed on test
    exactly once per the roadmap's own validation criterion for this chunk."""
    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    threshold_info = tune_threshold_for_max_fpr(y_val, proba_val, max_fpr)
    return {
        "name": name,
        "split_scenario": "random-ember-proxy",
        "threshold_info": threshold_info,
        "test_metrics_default_threshold": evaluate_at_threshold(y_test, proba_test, 0.5),
        "test_metrics_tuned_threshold": evaluate_at_threshold(
            y_test, proba_test, threshold_info["threshold"]
        ),
    }
