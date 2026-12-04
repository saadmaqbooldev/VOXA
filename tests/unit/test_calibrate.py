import numpy as np
from sklearn.linear_model import LogisticRegression

from training.evaluation.calibrate import (
    calibrate,
    compare_on_validation,
    reliability_curve,
    select_best_method,
)


def _miscalibrated_model_and_data(seed: int = 0):
    """A deliberately overconfident model: fit on a tiny sample so its
    probabilities are poorly calibrated on a larger, independent validation
    set -- gives calibration something real to fix."""
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(30, 5))
    y_train = (X_train[:, 0] > 0).astype(int)
    model = LogisticRegression(C=1e6).fit(X_train, y_train)

    X_val = rng.normal(size=(400, 5))
    y_val = (X_val[:, 0] + rng.normal(scale=1.5, size=400) > 0).astype(int)
    return model, X_val, y_val


def test_calibrate_sigmoid_returns_fitted_calibrator_with_predict_proba():
    model, X_val, y_val = _miscalibrated_model_and_data()
    calibrated = calibrate(model, X_val, y_val, method="sigmoid")
    proba = calibrated.predict_proba(X_val)
    assert proba.shape == (400, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_reliability_curve_returns_matching_length_arrays():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    proba = rng.uniform(size=200)
    curve = reliability_curve(y, proba, n_bins=5)
    assert len(curve["fraction_of_positives"]) == len(curve["mean_predicted_value"])
    assert len(curve["fraction_of_positives"]) > 0


def test_compare_on_validation_includes_uncalibrated_and_both_methods():
    model, X_val, y_val = _miscalibrated_model_and_data()
    results = compare_on_validation(model, X_val, y_val)
    assert set(results.keys()) == {"uncalibrated", "sigmoid", "isotonic"}
    for key in ("uncalibrated", "sigmoid", "isotonic"):
        assert "brier" in results[key]
        assert "reliability_curve" in results[key]


def test_select_best_method_never_picks_uncalibrated():
    results = {
        "uncalibrated": {"brier": 0.01},
        "sigmoid": {"brier": 0.20},
        "isotonic": {"brier": 0.15},
    }
    assert select_best_method(results) == "isotonic"
