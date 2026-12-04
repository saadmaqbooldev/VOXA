"""Tests against small, self-trained synthetic models -- independent of
whatever the real EMBER-proxy run currently has on disk in models/, so these
stay fast and don't depend on Chunk 4.1/4.2's real artifacts existing.
"""

import warnings

import numpy as np
import pytest
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier

from voxa.core.explain import ExplainerCache, explain
from voxa.core.features.spec import FEATURE_NAMES


def _separable_synthetic_data(n_benign: int = 200, n_malicious: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_features = 23
    x_benign = rng.normal(loc=0.0, scale=1.0, size=(n_benign, n_features))
    x_malicious = rng.normal(loc=3.0, scale=1.0, size=(n_malicious, n_features))
    x = np.vstack([x_benign, x_malicious]).astype("float32")
    y = np.array([0] * n_benign + [1] * n_malicious)
    idx = rng.permutation(len(x))
    return x[idx], y[idx]


@pytest.fixture(scope="module")
def trained_models():
    X, y = _separable_synthetic_data()

    booster_model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    booster_model.fit(X, y)
    booster = booster_model.get_booster()
    booster.feature_names = list(FEATURE_NAMES)

    tabnet = TabNetClassifier(seed=0, device_name="cpu", verbose=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tabnet.fit(X, y, max_epochs=20, patience=20, batch_size=64, virtual_batch_size=32)

    return booster, tabnet, X


@pytest.fixture(autouse=True)
def _reset_explainer_cache():
    ExplainerCache.reset()
    yield
    ExplainerCache.reset()


def test_explainer_cache_reuses_same_object_for_same_booster(trained_models):
    booster, _, _ = trained_models
    first = ExplainerCache.get(booster)
    second = ExplainerCache.get(booster)
    assert first is second


def test_explainer_cache_rebuilds_for_a_different_booster(trained_models):
    booster, _, X = trained_models
    other_model = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=1)
    other_model.fit(X, (X[:, 0] > 0).astype(int))
    other_booster = other_model.get_booster()

    first = ExplainerCache.get(booster)
    second = ExplainerCache.get(other_booster)
    assert first is not second


def test_explain_returns_top_n_features_sorted_by_absolute_shap(trained_models):
    booster, tabnet, X = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}
    row = X[0]

    result = explain(row, row, booster, tabnet, median, top_n=5)
    assert len(result.top_features) == 5
    abs_values = [abs(f.shap_value) for f in result.top_features]
    assert abs_values == sorted(abs_values, reverse=True)


def test_explain_direction_matches_shap_sign(trained_models):
    booster, tabnet, X = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}
    row = X[0]

    result = explain(row, row, booster, tabnet, median, top_n=5)
    for f in result.top_features:
        expected = "increases" if f.shap_value > 0 else "decreases"
        assert f.direction == expected


def test_explain_tabnet_agrees_is_a_real_boolean_not_always_false(trained_models):
    booster, tabnet, X = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}

    # Across several samples, tabnet_agrees should take both values at least
    # once -- otherwise the top-k intersection logic is silently broken.
    seen = set()
    for row in X[:15]:
        result = explain(row, row, booster, tabnet, median, top_n=5)
        for f in result.top_features:
            seen.add(f.tabnet_agrees)
    assert seen == {True, False}


def test_explain_sentences_are_nonempty_strings(trained_models):
    booster, tabnet, X = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}
    row = X[0]

    result = explain(row, row, booster, tabnet, median, top_n=5)
    for f in result.top_features:
        assert isinstance(f.sentence, str)
        assert len(f.sentence) > 0


def test_explain_on_clearly_benign_sample_pushes_toward_benign(trained_models):
    """Roadmap Chunk 5.2 validation criterion: 'a sanity test asserts that
    for a clearly benign fixture the attributions push toward benign'."""
    booster, tabnet, _ = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}
    benign_row = np.zeros(23, dtype="float32")  # the benign cluster's center

    result = explain(benign_row, benign_row, booster, tabnet, median, top_n=5)
    net_shap = sum(f.shap_value for f in result.top_features)
    assert result.base_value + net_shap < 0.5


def test_explain_latency_is_fast_with_a_cached_explainer(trained_models):
    booster, tabnet, X = trained_models
    median = {name: 0.0 for name in FEATURE_NAMES}

    explain(X[0], X[0], booster, tabnet, median)  # warm the cache
    result = explain(X[1], X[1], booster, tabnet, median)
    assert result.latency_ms < 5000  # charter's whole-scan budget; this is one component
