import pytest

from voxa.core.ensemble import EnsembleConfig, combine, decide, is_disagreement


def test_average_strategy_is_the_plain_mean():
    config = EnsembleConfig(strategy="average", threshold=0.5)
    assert combine(config, 0.8, 0.4) == pytest.approx(0.6)


def test_weighted_strategy_respects_the_weight():
    config = EnsembleConfig(strategy="weighted", threshold=0.5, xgboost_weight=0.75)
    # 0.75*0.8 + 0.25*0.4 = 0.7
    assert combine(config, 0.8, 0.4) == pytest.approx(0.7)


def test_weighted_strategy_requires_a_weight():
    config = EnsembleConfig(strategy="weighted", threshold=0.5)
    with pytest.raises(ValueError):
        combine(config, 0.8, 0.4)


def test_stacking_strategy_is_a_logistic_combination():
    # intercept=0, coefs chosen so z=0 at (0.5, 0.5) -> proba=0.5
    config = EnsembleConfig(
        strategy="stacking",
        threshold=0.5,
        stacking_coef=(1.0, 1.0),
        stacking_intercept=-1.0,
    )
    assert combine(config, 0.5, 0.5) == pytest.approx(0.5)


def test_stacking_strategy_requires_coef_and_intercept():
    config = EnsembleConfig(strategy="stacking", threshold=0.5)
    with pytest.raises(ValueError):
        combine(config, 0.8, 0.4)


def test_unknown_strategy_raises():
    config = EnsembleConfig(strategy="bogus", threshold=0.5)
    with pytest.raises(ValueError):
        combine(config, 0.8, 0.4)


def test_is_disagreement_flags_large_gaps_only():
    assert is_disagreement(0.9, 0.1) is True
    assert is_disagreement(0.55, 0.45) is False


def test_decide_returns_full_decision_struct():
    config = EnsembleConfig(strategy="average", threshold=0.6)
    decision = decide(config, 0.9, 0.5)
    assert decision.proba == pytest.approx(0.7)
    assert decision.predicted_label == 1
    assert decision.disagreement is True  # |0.9-0.5| = 0.4 > 0.3
    assert decision.xgboost_proba == 0.9
    assert decision.tabnet_proba == 0.5


def test_config_round_trips_through_save_and_load(tmp_path):
    config = EnsembleConfig(
        strategy="stacking",
        threshold=0.42,
        stacking_coef=(1.2, -0.3),
        stacking_intercept=0.05,
        component_versions={"xgboost": "xgboost_v1", "tabnet": "tabnet_v1"},
    )
    path = tmp_path / "ensemble_v1.json"
    config.save(path)
    loaded = EnsembleConfig.load(path)
    assert loaded == config
