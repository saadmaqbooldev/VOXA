"""Unit tests for training/research/statistics.py and explain.py (Phase 3, stage D).

These defend the claims the paper would make *from* these numbers: that the test is
paired, that an interval containing zero is reported as such, and that TabNet's masks
are never labelled as attributions.
"""

from __future__ import annotations

import numpy as np
import pytest

from training.research import explain as expl
from training.research import statistics as stats
from voxa.core.features.spec import FEATURE_NAMES

# ------------------------------------------------------------------- McNemar


def test_mcnemar_counts_only_the_discordant_pairs():
    y = np.array([0, 0, 1, 1, 1, 1])
    a = np.array([0, 0, 1, 1, 0, 0])  # wrong on two positives
    b = np.array([0, 0, 1, 1, 1, 1])  # right on everything
    out = stats.mcnemar_exact(y, a, b)
    assert out["only_a_correct"] == 0
    assert out["only_b_correct"] == 2
    assert out["discordant"] == 2
    assert out["both_correct"] == 4
    assert out["better"] == "b"


def test_mcnemar_on_identical_predictions_reports_nothing_to_test():
    """Not p = 0, and not an exception. Two models that agree everywhere are a real
    outcome on a saturated test set and must be reportable as one."""
    y = np.array([0, 1, 0, 1])
    out = stats.mcnemar_exact(y, y.copy(), y.copy())
    assert out["discordant"] == 0
    assert out["p_value"] == 1.0
    assert out["better"] is None
    assert "nothing to test" in out["note"]


def test_mcnemar_is_significant_only_when_the_disagreement_is_lopsided():
    y = np.zeros(100, dtype=int)
    # 20 rows where a is right and b is wrong, none the other way.
    a, b = y.copy(), y.copy()
    b[:20] = 1
    lopsided = stats.mcnemar_exact(y, a, b)
    assert lopsided["significant_at_0.05"]
    assert lopsided["better"] == "a"

    # The same 20 disagreements split evenly: no evidence either way.
    a2, b2 = y.copy(), y.copy()
    a2[:10] = 1
    b2[10:20] = 1
    balanced = stats.mcnemar_exact(y, a2, b2)
    assert not balanced["significant_at_0.05"]
    assert balanced["p_value"] == pytest.approx(1.0)


def test_mcnemar_uses_the_exact_test_not_the_chi_square_approximation():
    """With few discordant pairs the chi-square version is anti-conservative; the exact
    binomial on 5 vs 0 gives 0.0625, which must not come back below 0.05."""
    y = np.zeros(50, dtype=int)
    a, b = y.copy(), y.copy()
    b[:5] = 1
    out = stats.mcnemar_exact(y, a, b)
    assert out["p_value"] == pytest.approx(0.0625)
    assert not out["significant_at_0.05"]


# ----------------------------------------------------------------- bootstrap


def _two_models(n: int = 2000, positives: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n - positives) + [1] * positives)
    strong = np.concatenate([rng.beta(1, 14, n - positives), rng.beta(10, 1, positives)])
    weak = np.concatenate([rng.beta(2, 5, n - positives), rng.beta(3, 3, positives)])
    return y, strong, weak


def test_bootstrap_interval_brackets_the_observed_difference_for_a_clear_gap():
    y, strong, weak = _two_models()
    out = stats.bootstrap_metric_difference(y, strong, weak, 0.5, 0.5, resamples=400)
    assert out["observed_difference"] > 0
    assert out["ci_low"] <= out["observed_difference"] <= out["ci_high"]
    assert out["ci_excludes_zero"]
    assert out["share_favouring_a"] > 0.95


def test_bootstrap_reports_an_interval_containing_zero_rather_than_a_verdict():
    """The case that matters: stage C's weighted ensemble beat XGBoost by 0.0028 PR-AUC.
    Two identical models must come back with an interval around zero and
    `ci_excludes_zero` false, not with a winner."""
    y, strong, _ = _two_models()
    out = stats.bootstrap_metric_difference(y, strong, strong.copy(), 0.5, 0.5, resamples=400)
    assert out["observed_difference"] == pytest.approx(0.0)
    assert not out["ci_excludes_zero"]
    assert out["ci_low"] <= 0.0 <= out["ci_high"]


def test_bootstrap_is_paired_so_a_shared_resample_cancels_common_variance():
    """An unpaired interval would be wider. Two models differing by one swapped row
    should give a tight interval; if the resamples were independent it would be dominated
    by each model's own sampling error."""
    y, strong, _ = _two_models()
    nudged = strong.copy()
    nudged[0] = 1.0  # one extra false positive
    out = stats.bootstrap_metric_difference(y, nudged, strong, 0.5, 0.5, resamples=400)
    assert out["paired"] is True
    assert abs(out["ci_high"] - out["ci_low"]) < 0.02


def test_bootstrap_holds_the_validation_tuned_thresholds_fixed():
    y, strong, weak = _two_models()
    out = stats.bootstrap_metric_difference(y, strong, weak, 0.73, 0.21, resamples=50)
    assert out["thresholds"] == {"a": 0.73, "b": 0.21}


def test_bootstrap_excludes_resamples_with_no_positive_row():
    y = np.array([0] * 20 + [1])
    proba = np.linspace(0, 1, 21)
    out = stats.bootstrap_metric_difference(y, proba, proba.copy(), 0.5, 0.5, resamples=200)
    assert out["skipped_resamples"] > 0
    assert out["usable_resamples"] + out["skipped_resamples"] == 200


def test_bootstrap_refuses_an_unknown_metric():
    y, strong, weak = _two_models()
    with pytest.raises(ValueError, match="unknown metric"):
        stats.bootstrap_metric_difference(y, strong, weak, 0.5, 0.5, metric="accuracy")


def test_bootstrap_is_reproducible_from_its_seed():
    y, strong, weak = _two_models()
    first = stats.bootstrap_metric_difference(y, strong, weak, 0.5, 0.5, resamples=100, seed=7)
    second = stats.bootstrap_metric_difference(y, strong, weak, 0.5, 0.5, resamples=100, seed=7)
    assert first["ci_low"] == second["ci_low"] and first["ci_high"] == second["ci_high"]


# ------------------------------------------------------------ rank stability


def test_rank_stability_separates_overall_agreement_from_top_k_churn():
    """The case a paper must not miss: a high Spearman with a churning top-5 means the
    'most important features' sentence is not reproducible even though the ordering is."""
    names = [f"f{i}" for i in range(10)]
    base = np.arange(10, 0, -1).astype(float)
    swapped = base.copy()
    swapped[0], swapped[1] = base[1], base[0]  # the top two trade places
    out = stats.rank_stability({0: base, 1: swapped}, names, top_k=2)
    assert out["mean_spearman"] > 0.95
    assert out["top_k_in_every_seed"] == ["f0", "f1"]
    assert out["top_k_stability"] == 1.0


def test_rank_stability_detects_a_genuinely_unstable_ranking():
    names = [f"f{i}" for i in range(10)]
    ascending = np.arange(10).astype(float)
    out = stats.rank_stability({0: ascending, 1: ascending[::-1].copy()}, names, top_k=3)
    assert out["mean_spearman"] == pytest.approx(-1.0)
    assert out["top_k_in_every_seed"] == []
    assert out["top_k_stability"] == 0.0


def test_rank_stability_needs_two_seeds():
    out = stats.rank_stability({0: np.arange(5).astype(float)}, [f"f{i}" for i in range(5)])
    assert out["mean_spearman"] is None
    assert "at least two seeds" in out["note"]


def test_rank_stability_reports_the_spread_of_each_feature_rank():
    names = [f"f{i}" for i in range(4)]
    out = stats.rank_stability(
        {0: np.array([4.0, 3, 2, 1]), 1: np.array([1.0, 3, 2, 4])}, names, top_k=2
    )
    by_feature = {row["feature"]: row for row in out["features_by_mean_rank"]}
    assert by_feature["f0"]["rank_sd"] > 0
    assert by_feature["f1"]["rank_sd"] == pytest.approx(0.0)


# ------------------------------------------------------------- attribution


def test_explain_sample_is_shared_and_deterministic():
    first = expl.sample_rows(10_000, limit=100, seed=3)
    second = expl.sample_rows(10_000, limit=100, seed=3)
    assert np.array_equal(first, second)
    assert len(first) == 100
    assert np.array_equal(expl.sample_rows(50, limit=100), np.arange(50))


def test_tabnet_masks_are_labelled_attention_not_attribution():
    """The mislabel this module exists to prevent. A mask is non-negative and carries no
    direction, so `mean_signed` must be absent and `kind` must say attention."""

    class _FakeTabNet:
        def explain(self, X):
            return np.abs(np.asarray(X, dtype=float)), None

    out = expl.tabnet_attention(_FakeTabNet(), np.array([[1.0, -2.0], [3.0, 4.0]]))
    assert out["kind"] == "attention"
    assert out["mean_signed"] is None
    assert "must not be read" in out["note"]


def test_xgboost_shap_contributions_are_attributions_with_a_direction():
    import xgboost as xgb

    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    y = (X[:, 0] > 0.5).astype(int)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(X, y)

    out = expl.xgboost_shap(model, X)
    assert out["kind"] == "attribution"
    assert out["mean_signed"] is not None
    assert len(out["mean_abs"]) == len(FEATURE_NAMES)
    # the one feature the label depends on must dominate
    assert int(np.argmax(out["mean_abs"])) == 0


def test_shap_contributions_plus_base_reconstruct_the_margin():
    """The property that makes TreeSHAP an attribution rather than a heuristic: the
    contributions are additive and sum to the model's own output."""
    import xgboost as xgb

    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = (X[:, 2] + X[:, 5] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=15, max_depth=3, random_state=0)
    model.fit(X, y)

    contributions = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    margins = model.get_booster().predict(xgb.DMatrix(X), output_margin=True)
    assert np.allclose(contributions.sum(axis=1), margins, atol=1e-4)


def test_explain_fitted_refuses_a_model_it_has_no_method_for():
    with pytest.raises(ValueError, match="no attribution method"):
        expl.explain_fitted("randomforest", object(), np.zeros((2, 3)))


# --------------------------------------------------------------- ablation


def test_ablation_removes_a_feature_without_changing_the_column_count():
    """The frozen contract (ADR A-1) must not move. A zeroed *scaled* column substitutes
    that feature's training mean -- ADR 0004's mechanism -- so the model still receives
    23 columns in the frozen order and no bundle becomes incompatible."""
    from training.research.stage_d import ablate

    matrix = np.ones((5, len(FEATURE_NAMES)))
    out = ablate(matrix, ["timedatestamp"])
    assert out.shape == matrix.shape
    column = list(FEATURE_NAMES).index("timedatestamp")
    assert np.all(out[:, column] == 0.0)
    assert np.all(np.delete(out, column, axis=1) == 1.0)


def test_ablation_does_not_mutate_its_input():
    from training.research.stage_d import ablate

    matrix = np.ones((3, len(FEATURE_NAMES)))
    ablate(matrix, ["size_of_code"])
    assert np.all(matrix == 1.0)


def test_ablation_refuses_a_name_outside_the_frozen_contract():
    from training.research.stage_d import ablate

    with pytest.raises(ValueError, match="not features in the frozen contract"):
        ablate(np.ones((2, len(FEATURE_NAMES))), ["entropy_of_everything"])


def test_top_features_is_ranked_and_named():
    importance = np.zeros(len(FEATURE_NAMES))
    importance[3] = 5.0
    importance[7] = 9.0
    top = expl.top_features(importance, list(FEATURE_NAMES), k=2)
    assert [row["rank"] for row in top] == [1, 2]
    assert top[0]["feature"] == FEATURE_NAMES[7]
    assert top[1]["feature"] == FEATURE_NAMES[3]


# ------------------------------------------------- bundle export (Phase 5 step 2)


def test_global_shap_works_on_a_booster_whose_feature_names_are_set():
    """Regression test for a real failure during the first bundle_v2 export.

    The exporter sets `booster.feature_names` because the registry validates them, and
    XGBoost then refuses a DMatrix that carries no names -- so building one from a bare
    array raised `ValueError: data did not contain feature names`. The DMatrix must be
    constructed with the names, not rely on being called before they are set.
    """
    import xgboost as xgb

    from training.research.export_bundle import global_shap

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = (X[:, 1] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=0)
    model.fit(X, y)
    booster = model.get_booster()
    booster.feature_names = list(FEATURE_NAMES)

    out = global_shap(booster, X)
    assert set(out) == set(FEATURE_NAMES)
    assert all(value >= 0.0 for value in out.values())
    assert out[FEATURE_NAMES[1]] == max(out.values())


def test_the_shipped_threshold_is_only_kept_when_it_meets_the_fpr_target():
    from training.research.export_bundle import DEFAULT_THRESHOLD, choose_threshold

    rng = np.random.default_rng(0)
    y = np.array([0] * 4000 + [1] * 60)
    clean = np.concatenate([rng.beta(1, 40, 4000), rng.beta(20, 1, 60)])
    kept = choose_threshold(y, clean)
    assert kept["threshold"] == DEFAULT_THRESHOLD
    assert kept["target_met"] and kept["val_fpr"] <= kept["target_fpr"]

    # A model whose 0.5 cut is far too loose must not ship 0.5.
    loose = np.concatenate([rng.uniform(0.4, 1.0, 4000), rng.uniform(0.6, 1.0, 60)])
    tuned = choose_threshold(y, loose)
    assert tuned["threshold"] != DEFAULT_THRESHOLD
    assert "default_rejected" in tuned
