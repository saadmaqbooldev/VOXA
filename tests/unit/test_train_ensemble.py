import numpy as np

from training.models.train_ensemble import (
    average_proba,
    build_config,
    combine_with_strategy,
    compare_strategies,
    disagreement_summary,
    fit_stacking_meta_model,
    tune_weight,
    weighted_proba,
)


def _synthetic_val(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 300
    y = rng.integers(0, 2, size=n)
    # XGBoost proba is a strong, well-separated signal; TabNet proba is noisy.
    proba_xgb = np.clip(y * 0.8 + rng.normal(0, 0.1, size=n) + 0.1, 0, 1)
    proba_tabnet = np.clip(y * 0.3 + rng.normal(0, 0.3, size=n) + 0.35, 0, 1)
    return proba_xgb, proba_tabnet, y


def test_average_proba_is_the_elementwise_mean():
    a = np.array([0.2, 0.8])
    b = np.array([0.4, 0.4])
    assert np.allclose(average_proba(a, b), [0.3, 0.6])


def test_weighted_proba_at_weight_one_equals_first_array():
    a = np.array([0.2, 0.8])
    b = np.array([0.9, 0.1])
    assert np.allclose(weighted_proba(a, b, 1.0), a)


def test_tune_weight_prefers_the_stronger_signal():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    result = tune_weight(proba_xgb, proba_tabnet, y)
    # XGBoost proba is the stronger, well-separated signal by construction.
    assert result["weight"] > 0.5


def test_fit_stacking_meta_model_returns_a_fitted_logistic_regression():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    meta_model = fit_stacking_meta_model(proba_xgb, proba_tabnet, y)
    assert meta_model.coef_.shape == (1, 2)


def test_compare_strategies_selects_a_valid_strategy_and_reports_all_three():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    comparison = compare_strategies(proba_xgb, proba_tabnet, y)
    assert set(comparison["results"].keys()) == {"average", "weighted", "stacking"}
    assert comparison["best_strategy"] in comparison["results"]


def test_build_config_for_weighted_strategy_carries_the_weight():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    comparison = compare_strategies(proba_xgb, proba_tabnet, y)
    comparison["best_strategy"] = "weighted"
    config = build_config(
        comparison,
        threshold=0.5,
        xgb_calibration_method="isotonic",
        tabnet_calibration_method="sigmoid",
    )
    assert config.strategy == "weighted"
    assert config.xgboost_weight == comparison["weight_result"]["weight"]
    assert config.stacking_coef is None


def test_build_config_for_stacking_strategy_carries_coefficients():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    comparison = compare_strategies(proba_xgb, proba_tabnet, y)
    comparison["best_strategy"] = "stacking"
    config = build_config(
        comparison,
        threshold=0.5,
        xgb_calibration_method="isotonic",
        tabnet_calibration_method="isotonic",
    )
    assert config.strategy == "stacking"
    assert config.stacking_coef is not None
    assert len(config.stacking_coef) == 2


def test_combine_with_strategy_average_matches_average_proba():
    proba_xgb, proba_tabnet, y = _synthetic_val()
    comparison = compare_strategies(proba_xgb, proba_tabnet, y)
    combined = combine_with_strategy(
        "average", proba_xgb, proba_tabnet, comparison["weight_result"], comparison["meta_model"]
    )
    assert np.allclose(combined, average_proba(proba_xgb, proba_tabnet))


def test_disagreement_summary_counts_large_gaps_only():
    proba_xgb = np.array([0.9, 0.5, 0.1])
    proba_tabnet = np.array([0.1, 0.55, 0.15])
    summary = disagreement_summary(proba_xgb, proba_tabnet, threshold=0.3)
    assert summary["n_disagreements"] == 1
    assert summary["n_total"] == 3
