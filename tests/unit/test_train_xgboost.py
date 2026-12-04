"""Fast tests against synthetic data -- the real EMBER-proxy run
(docs/xgboost_results.md) is the integration-level validation; these check the
training/search code itself, independent of any real dataset's difficulty or
Optuna's multi-minute real search time.
"""

import numpy as np

from training.models.train_xgboost import (
    compute_feature_importance,
    compute_scale_pos_weight,
    run,
    save_model,
    train_default_baseline,
    train_final_model,
)
from voxa.core.features.spec import FEATURE_NAMES


def _separable_synthetic_data(n_benign: int = 400, n_malicious: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_features = 23
    X_benign = rng.normal(loc=0.0, scale=1.0, size=(n_benign, n_features))
    X_malicious = rng.normal(loc=3.0, scale=1.0, size=(n_malicious, n_features))
    X = np.vstack([X_benign, X_malicious])
    y = np.array([0] * n_benign + [1] * n_malicious)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def _three_way_split(X, y, seed=0):
    from sklearn.model_selection import train_test_split

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def test_compute_scale_pos_weight():
    y = np.array([0, 0, 0, 0, 1])
    assert compute_scale_pos_weight(y) == 4.0


def test_compute_scale_pos_weight_no_positives_returns_one():
    y = np.array([0, 0, 0])
    assert compute_scale_pos_weight(y) == 1.0


def test_default_baseline_beats_random_on_separable_data():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    model, val_auc = train_default_baseline(X_train, y_train, X_val, y_val)
    assert val_auc > 0.9


def test_final_model_respects_early_stopping_and_returns_best_iteration():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    best_params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_lambda": 1.0,
    }
    scale_pos_weight = compute_scale_pos_weight(y_train)
    model = train_final_model(X_train, y_train, X_val, y_val, best_params, scale_pos_weight)

    # Early stopping should kick in well before the full 200 rounds on this
    # trivially separable data.
    assert model.best_iteration < 200


def test_feature_importance_keys_match_frozen_feature_names():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    model, _ = train_default_baseline(X_train, y_train, X_val, y_val)
    importance = compute_feature_importance(model, X_val, y_val)

    assert set(importance["gain"].keys()) == set(FEATURE_NAMES)
    assert set(importance["permutation"].keys()) == set(FEATURE_NAMES)


def test_full_run_is_reproducible_from_seed():
    X, y = _separable_synthetic_data(seed=1)
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y, seed=1)

    r1 = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=3, seed=42)
    r2 = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=3, seed=42)

    assert r1["tuned_val_auc"] == r2["tuned_val_auc"]
    assert r1["best_params"] == r2["best_params"]


def test_full_run_beats_majority_class_floor_on_separable_data():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    result = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=3, seed=42)
    assert result["tuned_val_auc"] > 0.9  # majority-class floor on balanced-ish AUC is 0.5


def test_save_model_writes_a_loadable_json(tmp_path):
    import xgboost as xgb

    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)
    model, _ = train_default_baseline(X_train, y_train, X_val, y_val)

    save_path = tmp_path / "model.json"
    save_model(model, save_path)
    assert save_path.exists()

    loaded = xgb.Booster()
    loaded.load_model(str(save_path))
    assert loaded.num_boosted_rounds() > 0
