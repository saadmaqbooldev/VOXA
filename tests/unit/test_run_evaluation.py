import numpy as np
import pandas as pd
import xgboost as xgb

from training.evaluation.run_evaluation import (
    _XGBBoosterWrapper,
    calibrate_and_evaluate,
    parse_xgboost_best_params,
    run_error_analysis,
    run_xgboost_second_iteration,
)


def _synthetic_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_benign, n_malicious = 300, 60
    X_b = rng.normal(0, 1, size=(n_benign, 23))
    X_m = rng.normal(3, 1, size=(n_malicious, 23))
    X = np.vstack([X_b, X_m])
    y = np.array([0] * n_benign + [1] * n_malicious)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    n_train, n_val = 240, 60
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    def _raw_meta(n):
        r = np.random.default_rng(seed + 1)
        return pd.DataFrame(
            {
                "avclass": r.choice(["fam_a", "fam_b"], size=n),
                "number_of_sections": r.integers(1, 6, size=n),
                "size_of_code": r.uniform(1_000, 500_000, size=n),
                "max_section_entropy": r.uniform(0, 8, size=n),
                "label": None,
            }
        )

    raw_train = _raw_meta(n_train)
    raw_test = _raw_meta(len(X_test))

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "raw_train": raw_train,
        "raw_test": raw_test,
    }


def test_xgb_booster_wrapper_predict_proba_matches_native_booster(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 23))
    y = (X[:, 0] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=2, random_state=0)
    model.fit(X, y)

    save_path = tmp_path / "model.json"
    model.get_booster().save_model(str(save_path))

    booster = xgb.Booster()
    booster.load_model(str(save_path))
    wrapper = _XGBBoosterWrapper(booster)

    proba = wrapper.predict_proba(X)
    assert proba.shape == (100, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba[:, 1], model.predict_proba(X)[:, 1], atol=1e-5)


def test_parse_xgboost_best_params_reads_dict_literal(tmp_path):
    report = tmp_path / "xgboost_results.md"
    report.write_text(
        "- Best params: `{'max_depth': 9, 'learning_rate': 0.07, 'n_estimators': 410}`\n",
        encoding="utf-8",
    )
    params = parse_xgboost_best_params(report)
    assert params == {"max_depth": 9, "learning_rate": 0.07, "n_estimators": 410}


def test_calibrate_and_evaluate_returns_expected_keys():
    data = _synthetic_data()
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(data["X_train"], data["y_train"])

    result = calibrate_and_evaluate("xgboost", model, data)
    assert result["best_calibration_method"] in ("sigmoid", "isotonic")
    assert "evaluation" in result
    assert "calibrated_model" in result


def test_run_error_analysis_returns_weakest_segment_or_none():
    data = _synthetic_data()
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(data["X_train"], data["y_train"])

    result = run_error_analysis("xgboost", model, data)
    assert result["name"] == "xgboost"
    assert "weakest_segment" in result


def test_run_xgboost_second_iteration_produces_a_comparable_model():
    data = _synthetic_data()
    best_params = {
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_lambda": 1.0,
        "n_estimators": 50,
    }
    weakest_segment = {"dimension": "packing_proxy", "value": "high_entropy(>=7.0)"}

    result = run_xgboost_second_iteration(data, weakest_segment, best_params, extra_weight=2.0)
    assert result["n_reweighted_train_rows"] >= 0
    assert "test_metrics_tuned_threshold" in result["evaluation"]
