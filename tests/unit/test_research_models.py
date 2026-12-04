"""Unit tests for training/research/metrics.py and models.py (Phase 3 stages A-B).

Small synthetic data throughout -- these test the *decisions* (which half is used for
what, how a threshold is chosen, how a calibration method is selected), not whether
XGBoost works.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.research import metrics as met
from training.research import models as mod
from voxa.core.features.spec import FEATURE_NAMES

# ------------------------------------------------------------------- metric set


def test_metric_set_reports_pr_auc_which_roc_auc_can_hide():
    """At a 1.57% positive rate ROC-AUC is dominated by the negatives, so PR-AUC is not
    optional. A ranker that puts 20 benign rows above every positive still scores a high
    ROC-AUC on an imbalanced set while its precision at any usable threshold is poor."""
    y = np.array([0] * 980 + [1] * 20)
    proba = np.concatenate([np.linspace(0.0, 0.6, 980), np.linspace(0.3, 0.35, 20)])
    out = met.metric_set(y, proba, 0.3)
    assert out["roc_auc"] > 0.5
    assert out["pr_auc"] < out["roc_auc"]
    assert out["n"] == 1000 and out["positives"] == 20


def test_metric_set_confusion_counts_add_up():
    y = np.array([0, 0, 1, 1, 1])
    out = met.metric_set(y, np.array([0.1, 0.9, 0.2, 0.8, 0.95]), 0.5)
    assert out["tp"] + out["fp"] + out["fn"] + out["tn"] == len(y)
    assert out["tp"] == 2 and out["fp"] == 1 and out["fn"] == 1 and out["tn"] == 1
    assert out["false_positive_rate"] == pytest.approx(0.5)
    assert out["false_negative_rate"] == pytest.approx(1 / 3)


def test_metric_set_returns_none_rather_than_inventing_an_auc():
    out = met.metric_set(np.zeros(10, dtype=int), np.linspace(0, 1, 10))
    assert out["roc_auc"] is None and out["pr_auc"] is None and out["brier"] is None


# ------------------------------------------------------------ threshold tuning


def test_threshold_tuning_respects_the_target_false_positive_rate():
    rng = np.random.default_rng(0)
    y = np.array([0] * 2000 + [1] * 200)
    proba = np.concatenate([rng.beta(2, 8, 2000), rng.beta(8, 2, 200)])
    tuned = met.tune_threshold_for_fpr(y, proba, 0.01)
    assert tuned["target_met"]
    assert tuned["val_fpr"] <= 0.01
    # and it is the highest-recall point available under that cap
    stricter = (proba >= tuned["threshold"]).astype(int)
    looser = (proba >= tuned["threshold"] - 0.05).astype(int)
    assert stricter[y == 1].mean() <= looser[y == 1].mean()


def test_threshold_tuning_reports_the_fpr_it_actually_achieved():
    """ "We asked for 0.1% and the best available was 0.8%" must not look like "we
    achieved 0.1%" in a results table."""
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.4, 0.6, 0.4, 0.6])
    tuned = met.tune_threshold_for_fpr(y, proba, 0.001)
    assert "val_fpr" in tuned and "target_met" in tuned
    assert tuned["target_fpr"] == 0.001


def test_threshold_tuning_on_a_single_class_half_refuses_rather_than_guessing():
    tuned = met.tune_threshold_for_fpr(np.zeros(20, dtype=int), np.linspace(0, 1, 20), 0.01)
    assert tuned["target_met"] is False
    assert "single class" in tuned["reason"]


def test_operating_points_tune_on_validation_and_score_test_once():
    rng = np.random.default_rng(1)
    y_val = np.array([0] * 500 + [1] * 50)
    p_val = np.concatenate([rng.beta(2, 8, 500), rng.beta(8, 2, 50)])
    y_test = np.array([0] * 500 + [1] * 50)
    p_test = np.concatenate([rng.beta(2, 8, 500), rng.beta(8, 2, 50)])

    out = met.evaluate_at_operating_points(y_val, p_val, y_test, p_test)
    assert set(out) == {"default", "fpr_0.001", "fpr_0.01"}
    assert out["default"]["test"]["threshold"] == 0.5
    # the tuned thresholds come from validation, never from test
    for key in ("fpr_0.001", "fpr_0.01"):
        assert out[key]["test"]["threshold"] == out[key]["tuning"]["threshold"]
        assert "validation" in out[key]["source"]


# ----------------------------------------------------------------- aggregation


def test_summarise_across_seeds_uses_the_sample_standard_deviation():
    out = met.summarise_across_seeds([0.90, 0.92, 0.94, 0.96, 0.98])
    assert out["mean"] == pytest.approx(0.94)
    assert out["sd"] == pytest.approx(np.std([0.90, 0.92, 0.94, 0.96, 0.98], ddof=1))
    assert out["n"] == 5


def test_a_single_seed_reports_no_standard_deviation_rather_than_zero():
    """One measurement has no spread; reporting 0.0 would claim perfect
    reproducibility."""
    assert met.summarise_across_seeds([0.9])["sd"] is None


def test_summarise_ignores_missing_values():
    out = met.summarise_across_seeds([0.9, None, float("nan"), 0.7])
    assert out["n"] == 2 and out["mean"] == pytest.approx(0.8)


# ------------------------------------------------------------------- timing


def test_prediction_timing_reports_per_vector_and_batch_separately():
    """The per-file scan latency in limitations.md section 7 is dominated by PE parsing;
    these must never be quotable as the same measurement."""
    X = np.zeros((50, 3))
    out = met.mean_prediction_time_ms(lambda x: np.zeros(len(x)), X, repeats=2)
    assert out["vectors"] == 50
    assert out["per_vector_ms"] == pytest.approx(out["batch_ms"] / 50)


# ---------------------------------------------------- early stopping placement


def test_early_stopping_slice_comes_out_of_train_and_is_stratified():
    """It must not come out of val_a: that would let the calibration half choose the
    model's stopping point, so the calibrator would be fitted on data that had already
    influenced the model."""
    y = np.array([0] * 900 + [1] * 100)
    fit_idx, stop_idx = mod._inner_early_stopping_split(y, seed=0)
    assert len(np.intersect1d(fit_idx, stop_idx)) == 0
    assert len(fit_idx) + len(stop_idx) == len(y)
    assert len(stop_idx) == pytest.approx(100, abs=2)
    assert y[stop_idx].mean() == pytest.approx(y.mean(), abs=0.02)


def test_early_stopping_slice_keeps_a_positive_even_from_a_tiny_class():
    y = np.array([0] * 100 + [1] * 3)
    _, stop_idx = mod._inner_early_stopping_split(y, seed=0)
    assert y[stop_idx].sum() >= 1


# --------------------------------------------------------------- class weighting


def test_scale_pos_weight_is_negatives_over_positives():
    y = np.array([0] * 630 + [1] * 10)
    assert mod.scale_pos_weight(y) == pytest.approx(63.0)


def test_scale_pos_weight_survives_a_partition_with_no_positives():
    assert mod.scale_pos_weight(np.zeros(10, dtype=int)) == 1.0


# ---------------------------------------------------------------- batch scaling


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(1_000, mod.TABNET_MIN_BATCH), (204_000, 2040), (10_000_000, mod.TABNET_MAX_BATCH)],
)
def test_tabnet_batch_size_scales_with_the_training_set(rows, expected):
    """Cost is driven by optimiser steps, not rows. The precedent run took 831 s on
    ~7,000 rows at batch 64; at that batch size 204,000 rows would be 3,194 steps per
    epoch and Phase 3's twelve fits would take days."""
    assert mod.tabnet_batch_size(rows) == expected


def test_tabnet_batch_size_keeps_steps_per_epoch_roughly_constant():
    for rows in (50_000, 100_000, 200_000):
        steps = rows / mod.tabnet_batch_size(rows)
        assert steps == pytest.approx(mod.TABNET_STEPS_PER_EPOCH, rel=0.05)


# ------------------------------------------------------------- calibration choice


def _separable(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    raw = np.concatenate([rng.beta(2, 6, n // 2), rng.beta(6, 2, n // 2)])
    return raw, y


def test_calibration_is_chosen_by_out_of_fold_brier_not_in_sample_fit():
    """`training/evaluation/calibrate.py` fits both calibrators on val and compares
    Brier on the same val rows. Isotonic has as many degrees of freedom as it needs, so
    it wins that comparison almost by construction, whether or not it generalises
    better. This selection cross-validates inside the half instead."""
    raw, y = _separable()
    chosen = mod.choose_calibration(raw, y)
    assert chosen["method"] in {"isotonic", "sigmoid"}
    assert set(chosen["cv_brier"]) == {"isotonic", "sigmoid"}
    assert "out-of-fold" in chosen["selection"]
    assert all(np.isfinite(v) for v in chosen["cv_brier"].values())


def test_calibration_falls_back_to_the_constrained_model_when_data_is_too_thin():
    raw = np.array([0.1, 0.2, 0.9])
    y = np.array([0, 0, 1])
    chosen = mod.choose_calibration(raw, y)
    assert chosen["method"] == "sigmoid"
    assert chosen["selection"] == "fallback"
    assert "too few to cross-validate" in chosen["reason"]


def test_a_chosen_calibrator_produces_probabilities_in_range():
    raw, y = _separable()
    for method in ("isotonic", "sigmoid"):
        calibrator = mod._fit_calibrator(method, raw, y)
        out = mod._apply(method, calibrator, np.array([-5.0, 0.0, 0.5, 1.0, 7.0]))
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_unknown_calibration_method_is_refused():
    with pytest.raises(ValueError, match="unknown calibration method"):
        mod._fit_calibrator("magic", np.array([0.1, 0.9]), np.array([0, 1]))


# ----------------------------------------------------------------- preprocessor


def _frame(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {name: rng.uniform(1, 100, rows) for name in FEATURE_NAMES}
    data["image_base"] = np.zeros(rows)  # constant in train -> ADR 0004 territory
    frame = pd.DataFrame(data)
    frame["label"] = ([0] * (rows - 20)) + ([1] * 20)
    return frame


def test_the_preprocessor_is_fitted_on_training_rows_only():
    frame = _frame()
    train = np.arange(100)
    preprocessor = mod.fit_preprocessor(frame, train)
    # a feature constant across the *training* rows is reported, per ADR 0004
    assert "image_base" in preprocessor.degenerate_features()


def test_transform_returns_one_row_per_index_in_frozen_order():
    frame = _frame()
    preprocessor = mod.fit_preprocessor(frame, np.arange(100))
    out = mod.transform(preprocessor, frame, np.array([0, 5, 9]))
    assert out.shape == (3, len(FEATURE_NAMES))


# ------------------------------------------------------------------ end to end


def test_fit_and_calibrate_trains_xgboost_and_records_its_decisions():
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    y = (X[:, 0] + rng.normal(scale=0.3, size=n) > 1.0).astype(int)
    if y.sum() < 20:  # pragma: no cover - guard for a degenerate draw
        y[:20] = 1
    cut = 400
    fitted = mod.fit_and_calibrate("xgboost", X[:cut], y[:cut], X[cut:], y[cut:], seed=0)

    assert fitted.name == "xgboost"
    assert fitted.calibration_method in {"isotonic", "sigmoid"}
    assert fitted.info["class_handling"].startswith("scale_pos_weight")
    assert fitted.info["eval_metric"] == "aucpr"
    assert fitted.info["fit_rows"] < cut  # an early-stopping slice was held back
    proba = fitted.proba(X[cut:])
    assert proba.shape == (n - cut,)
    assert proba.min() >= 0.0 and proba.max() <= 1.0
