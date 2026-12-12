"""Fast tests against synthetic data -- the real EMBER-proxy run
(docs/tabnet_training.md) is the integration-level validation; these check the
training/search code itself, independent of any real dataset's difficulty or
Optuna's multi-minute real search time.
"""

import numpy as np

from training.models.train_tabnet import (
    compute_attention_importance,
    measure_inference_latency,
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
    X = np.vstack([X_benign, X_malicious]).astype("float32")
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


def test_default_baseline_beats_random_on_separable_data():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    model, val_auc = train_default_baseline(X_train, y_train, X_val, y_val)
    assert val_auc > 0.9


def test_final_model_respects_early_stopping_and_returns_best_epoch():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    best_params = {
        "n_d": 16,
        "n_a": 16,
        "n_steps": 3,
        "gamma": 1.3,
        "lambda_sparse": 1e-3,
        "learning_rate": 0.02,
        "batch_size": 256,
    }
    model = train_final_model(X_train, y_train, X_val, y_val, best_params)

    # Early stopping should kick in well before the full 100-epoch default on
    # this trivially separable data.
    assert model.best_epoch < 100


def test_attention_importance_keys_match_frozen_feature_names():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    model, _ = train_default_baseline(X_train, y_train, X_val, y_val)
    importance = compute_attention_importance(model, X_val)

    assert set(importance["aggregate"].keys()) == set(FEATURE_NAMES)
    assert len(importance["per_step_overall_mean"]) >= 1


def test_measure_inference_latency_returns_positive_timings():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    model, _ = train_default_baseline(X_train, y_train, X_val, y_val)
    latency = measure_inference_latency(model, X_val, n_repeats=5)

    assert latency["median_ms"] > 0
    assert latency["p95_ms"] >= latency["median_ms"]
    assert latency["n_repeats"] == 5


def test_full_run_beats_majority_class_floor_on_separable_data():
    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)

    result = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=3, seed=42)
    assert result["tuned_val_auc"] > 0.9  # majority-class floor on balanced-ish AUC is 0.5
    assert set(result["attention_importance"]["aggregate"].keys()) == set(FEATURE_NAMES)


def test_save_model_writes_a_loadable_zip(tmp_path):
    from pytorch_tabnet.tab_model import TabNetClassifier

    X, y = _separable_synthetic_data()
    X_train, y_train, X_val, y_val, X_test, y_test = _three_way_split(X, y)
    model, _ = train_default_baseline(X_train, y_train, X_val, y_val)

    save_path = tmp_path / "model"
    saved_path = save_model(model, save_path)
    assert saved_path.exists()
    assert saved_path.suffix == ".zip"

    loaded = TabNetClassifier()
    loaded.load_model(str(saved_path))
    proba = loaded.predict_proba(X_val[:1])
    assert proba.shape == (1, 2)
