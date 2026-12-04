"""Unit tests for training/research/ensembles.py (fix-plan Phase 3, stage C).

The property these defend is the one the fix plan singles out: stacking must be fitted
on data it is not then judged on. `training/models/train_ensemble.py::compare_strategies`
fits the meta-model on the validation scores and scores it on those same rows, which
compares stacking against average and weighted on unequal terms.
"""

from __future__ import annotations

import numpy as np
import pytest

from training.research import ensembles as ens


def _scores(n: int = 2000, positives: int = 60, seed: int = 0):
    """Calibrated-looking probabilities where XGBoost is clearly the stronger ranker.

    The overlap is deliberate. An earlier version of this fixture made both models
    near-perfect, average precision saturated at 1.0 for most of the weight grid, and
    the tests were asserting against an arbitrary tie-break -- which is how the tie-break
    flaw in `tune_weight` was found.
    """
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n - positives) + [1] * positives)
    xgb = np.concatenate([rng.beta(1, 12, n - positives), rng.beta(5, 2, positives)])
    # TabNet overlaps the negatives heavily: a genuinely weaker ranker, not a noisier
    # copy of the same one.
    tabnet = np.concatenate([rng.beta(2, 5, n - positives), rng.beta(3, 4, positives)])
    return xgb, tabnet, y


# ------------------------------------------------------------- combination rules


def test_average_is_the_unweighted_mean():
    e = ens.Ensemble("average")
    out = e.combine(np.array([0.2, 1.0]), np.array([0.4, 0.0]))
    assert out == pytest.approx([0.3, 0.5])


def test_weighted_respects_the_weight():
    e = ens.Ensemble("weighted", weight=0.75)
    out = e.combine(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert out == pytest.approx([0.75, 0.25])


def test_a_weight_of_one_ignores_tabnet_entirely():
    """The degenerate case the shipped bundle effectively sat in, per limitations.md
    section 3: worth being able to express and recognise."""
    e = ens.Ensemble("weighted", weight=1.0)
    out = e.combine(np.array([0.3, 0.8]), np.array([0.0, 0.0]))
    assert out == pytest.approx([0.3, 0.8])


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError, match="unknown strategy"):
        ens.Ensemble("magic").combine(np.array([0.1]), np.array([0.1]))


def test_stacking_requires_a_fitted_meta_model():
    with pytest.raises(AssertionError):
        ens.Ensemble("stacking").combine(np.array([0.1]), np.array([0.1]))


# ------------------------------------------------------------- the three-way split


def test_the_tuning_half_is_split_into_two_disjoint_pieces():
    fit_idx, thr_idx = ens.split_tuning_half(101, seed=0)
    assert np.intersect1d(fit_idx, thr_idx).size == 0
    assert len(fit_idx) + len(thr_idx) == 101
    assert abs(len(fit_idx) - len(thr_idx)) <= 1


def test_the_tuning_split_moves_with_the_seed():
    a, _ = ens.split_tuning_half(400, seed=0)
    b, _ = ens.split_tuning_half(400, seed=1)
    assert not np.array_equal(a, b)


# ------------------------------------------------------------------- weight tuning


def test_weight_tuning_prefers_the_stronger_model():
    xgb, tabnet, y = _scores()
    result = ens.tune_weight(xgb, tabnet, y)
    assert result["weight"] > 0.5
    assert "average precision" in result["criterion"]
    assert len(result["grid_scores"]) == len(ens.WEIGHT_GRID)


def test_weight_tuning_breaks_ties_toward_the_least_committed_blend():
    """Found by a failing test, not by inspection. When both models rank the fitting
    half nearly perfectly, many weights score identically and `max` returns the *first*
    of them -- weight 0.0, handing the whole decision to TabNet purely because the grid
    ascends. Ties now resolve to the weight closest to 0.5, and the tie width is
    reported so a wide tie is not presented as a finding."""
    identical = np.array([0.1] * 90 + [0.9] * 10)
    y = np.array([0] * 90 + [1] * 10)
    result = ens.tune_weight(identical, identical.copy(), y)
    assert result["weight"] == 0.5
    assert result["tied_weights"] == len(ens.WEIGHT_GRID)
    assert "closest to 0.5" in result["tie_break"]


def test_weight_tuning_uses_average_precision_not_roc_auc():
    """At a 1.57% positive rate every weight in the grid scores within a fraction of a
    point on ROC-AUC, so that criterion cannot distinguish them. The recorded criterion
    string is what a reader checks, so it is asserted."""
    xgb, tabnet, y = _scores()
    assert "average precision" in ens.tune_weight(xgb, tabnet, y)["criterion"]


def test_weight_tuning_can_be_restricted_to_weights_that_reach_a_target_fpr():
    xgb, tabnet, y = _scores()
    result = ens.tune_weight(xgb, tabnet, y, target_fpr=0.001)
    assert "restricted" in result["criterion"]
    assert result["weight"] in ens.WEIGHT_GRID


def test_weight_tuning_survives_a_single_class_half():
    xgb, tabnet, _ = _scores()
    y = np.zeros(len(xgb), dtype=int)
    result = ens.tune_weight(xgb, tabnet, y)
    assert result["weight"] in ens.WEIGHT_GRID
    assert result["best_score"] is None


# ----------------------------------------------------------------------- stacking


def test_stacking_meta_model_is_class_weighted():
    """Unweighted, a logistic regression on a 1.57%-positive half learns to predict the
    negative class and the stack is strictly worse than either base model."""
    xgb, tabnet, y = _scores()
    _, info = ens.fit_stacking(xgb, tabnet, y)
    assert info["class_weight"] == "balanced"
    assert info["positives"] == int(y.sum())


def test_stacking_learns_a_positive_coefficient_for_the_stronger_model():
    xgb, tabnet, y = _scores()
    _, info = ens.fit_stacking(xgb, tabnet, y)
    assert info["coefficients"]["xgboost"] > 0


def test_stacking_is_not_fitted_on_the_rows_it_is_thresholded_on():
    """The fix plan's stacking requirement, made checkable. The meta-model must be fitted
    on the ensemble-fitting piece and thresholded on the other one."""
    xgb, tabnet, y = _scores()
    built = ens.build_all(xgb, tabnet, y, seed=0)
    use = built["validation_use"]
    assert use["ensemble_fitting_rows"] + use["threshold_tuning_rows"] == len(y)
    assert (
        built["ensembles"]["stacking"]["info"]["meta_model"]["rows"] == use["ensemble_fitting_rows"]
    )


def test_stacking_meta_model_records_where_it_was_fitted():
    xgb, tabnet, y = _scores()
    _, info = ens.fit_stacking(xgb, tabnet, y)
    assert "out-of-sample" in info["fitted_on"]


# ------------------------------------------------------------------ build + score


def test_build_all_produces_the_three_strategies_with_thresholds():
    xgb, tabnet, y = _scores()
    built = ens.build_all(xgb, tabnet, y, seed=0)
    assert set(built["ensembles"]) == set(ens.STRATEGIES)
    for entry in built["ensembles"].values():
        assert set(entry["thresholds"]) == {"default", "fpr_0.001", "fpr_0.01"}
        assert entry["thresholds"]["default"]["threshold"] == 0.5


def test_score_test_applies_every_strategy_at_every_threshold_once():
    xgb_v, tabnet_v, y_v = _scores(seed=0)
    xgb_t, tabnet_t, y_t = _scores(seed=1)
    built = ens.build_all(xgb_v, tabnet_v, y_v, seed=0)
    scored = ens.score_test(built, xgb_t, tabnet_t, y_t)

    assert set(scored) == set(ens.STRATEGIES)
    for entry in scored.values():
        assert set(entry["operating_points"]) == {"default", "fpr_0.001", "fpr_0.01"}
        # the threshold applied to test is the one tuned on validation, unchanged
        for block in entry["operating_points"].values():
            assert block["test"]["threshold"] == block["tuning"]["threshold"]
        # test probabilities are returned so stage D's statistics cannot recompute
        # them differently
        assert entry["test_proba"].shape == y_t.shape


def test_the_average_baseline_is_not_fitted_to_anything():
    xgb, tabnet, y = _scores()
    built = ens.build_all(xgb, tabnet, y, seed=0)
    average = built["ensembles"]["average"]
    assert average["weight"] is None
    assert "nothing is fitted" in average["info"]["chosen"]


def test_weighted_and_stacking_beat_the_average_baseline_on_a_clear_case():
    """Not a guarantee in general -- recorded here as a sanity check that the machinery
    can express an improvement at all, on data where one model is clearly stronger."""
    xgb_v, tabnet_v, y_v = _scores(seed=0)
    xgb_t, tabnet_t, y_t = _scores(seed=1)
    built = ens.build_all(xgb_v, tabnet_v, y_v, seed=0)
    scored = ens.score_test(built, xgb_t, tabnet_t, y_t)
    average_pr = scored["average"]["operating_points"]["default"]["test"]["pr_auc"]
    weighted_pr = scored["weighted"]["operating_points"]["default"]["test"]["pr_auc"]
    stacking_pr = scored["stacking"]["operating_points"]["default"]["test"]["pr_auc"]
    assert weighted_pr >= average_pr
    assert stacking_pr >= average_pr
