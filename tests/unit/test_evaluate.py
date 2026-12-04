import numpy as np

from training.evaluation.evaluate import (
    evaluate_at_threshold,
    evaluate_model,
    tune_threshold_for_max_fpr,
)


class _StubModel:
    """A model stub whose predict_proba is fixed per call-site, avoiding a
    real fit -- these tests are about the threshold/metric-selection logic,
    not any particular classifier."""

    def __init__(self, proba_val: np.ndarray, proba_test: np.ndarray):
        self._proba_val = proba_val
        self._proba_test = proba_test

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self._proba_val if len(X) == len(self._proba_val) else self._proba_test
        return np.column_stack([1 - proba, proba])


def test_tune_threshold_for_max_fpr_respects_target_when_achievable():
    rng = np.random.default_rng(0)
    y_val = np.array([0] * 400 + [1] * 100)
    proba_val = np.concatenate([rng.uniform(0, 0.3, size=400), rng.uniform(0.6, 1.0, size=100)])
    info = tune_threshold_for_max_fpr(y_val, proba_val, max_fpr=0.02)
    assert info["target_met"] is True
    assert info["val_fpr"] <= 0.02


def test_tune_threshold_for_max_fpr_flags_when_unachievable():
    # roc_curve always includes a trivial reject-everyone point (fpr=0), so
    # any non-negative target is technically "achievable" by that point --
    # the only way to force the fallback branch is a target below zero.
    rng = np.random.default_rng(0)
    y_val = np.array([0] * 50 + [1] * 50)
    proba_val = rng.uniform(size=100)
    info = tune_threshold_for_max_fpr(y_val, proba_val, max_fpr=-0.001)
    assert info["target_met"] is False


def test_evaluate_at_threshold_matches_manual_confusion_counts():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.4, 0.9])
    metrics = evaluate_at_threshold(y_true, proba, threshold=0.5)
    # pred = [0,1,0,1] -> tp=1 (idx3), fp=1 (idx1), fn=1 (idx2), tn=1 (idx0)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 1


def test_evaluate_model_never_retunes_threshold_against_test():
    rng = np.random.default_rng(0)
    y_val = np.array([0] * 200 + [1] * 50)
    proba_val = np.concatenate([rng.uniform(0, 0.4, 200), rng.uniform(0.6, 1.0, 50)])
    y_test = np.array([0] * 60 + [1] * 15)
    proba_test = np.concatenate([rng.uniform(0, 0.4, 60), rng.uniform(0.6, 1.0, 15)])

    model = _StubModel(proba_val, proba_test)
    X_val = np.zeros((len(y_val), 1))
    X_test = np.zeros((len(y_test), 1))

    result = evaluate_model("stub", model, X_val, y_val, X_test, y_test, max_fpr=0.02)
    assert (
        result["threshold_info"]["threshold"]
        == tune_threshold_for_max_fpr(y_val, proba_val, max_fpr=0.02)["threshold"]
    )
    assert "test_metrics_default_threshold" in result
    assert "test_metrics_tuned_threshold" in result
