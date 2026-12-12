"""Statistical tests for fix-plan Phase 3, stage D.

The fix plan asks for three things no existing script in this repository does:

  - **five seeds, reported as mean +/- SD**, so a single lucky split cannot be the result;
  - an **exact McNemar test** between the ensemble and the best single model, because the
    two models are evaluated on *the same test rows* and an unpaired test would throw
    away exactly the information that makes the comparison sensitive;
  - a **bootstrap 95% confidence interval for the F1 difference**, because stage C
    measured the weighted ensemble at test PR-AUC 0.9792 against XGBoost's 0.9764 and a
    gap of 0.0028 on 1,069 positives is not self-evidently a real difference.

Everything here consumes probabilities that were computed once and saved
(`reports/research/stage_*.npz`). Nothing refits a model, so no test row can influence
any choice at this stage -- by the time these functions run, every threshold, weight and
meta-model is already fixed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: Resamples for the paired bootstrap. 2,000 is enough for a 95% percentile interval on
#: a difference this size; the interval's own Monte-Carlo error at 2,000 is well under
#: the third decimal place the results tables report.
BOOTSTRAP_RESAMPLES = 2_000

#: Features whose rank agreement is compared across seeds, for the SHAP stability claim.
TOP_K = 5


# ----------------------------------------------------------------- McNemar


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Exact (binomial) McNemar test on the two models' *errors*, not their scores.

    Only the discordant pairs carry information: rows where exactly one of the two
    models is right. Under the null hypothesis that the two are equally accurate, each
    discordant pair is a fair coin, so the exact two-sided p-value is the binomial tail.

    The exact form rather than the chi-square approximation because the discordant count
    here is small -- at XGBoost's 0.9677 F1 the two models disagree on a few hundred rows
    out of 68,000, and below roughly 25 discordant pairs the chi-square version is
    anti-conservative.
    """
    from scipy.stats import binomtest

    y_true = np.asarray(y_true).astype(int)
    correct_a = np.asarray(pred_a).astype(int) == y_true
    correct_b = np.asarray(pred_b).astype(int) == y_true

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b

    if discordant == 0:
        return {
            "test": "exact McNemar (binomial)",
            "only_a_correct": 0,
            "only_b_correct": 0,
            "discordant": 0,
            "p_value": 1.0,
            "better": None,
            "significant_at_0.05": False,
            "note": (
                "the two models classify every test row identically, so there is " "nothing to test"
            ),
        }

    result = binomtest(only_a, discordant, 0.5, alternative="two-sided")
    p_value = float(result.pvalue)
    return {
        "test": "exact McNemar (binomial)",
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "discordant": discordant,
        "both_correct": int(np.sum(correct_a & correct_b)),
        "both_wrong": int(np.sum(~correct_a & ~correct_b)),
        "p_value": p_value,
        "better": ("a" if only_a > only_b else "b" if only_b > only_a else None),
        "significant_at_0.05": bool(p_value < 0.05),
    }


# --------------------------------------------------------------- bootstrap


def _outcome_masks(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = np.asarray(y_true).astype(int) == 1
    predicted = np.asarray(proba, dtype=float) >= threshold
    return (predicted & positive), (predicted & ~positive), (~predicted & positive)


def _f1_from_counts(tp: float, fp: float, fn: float) -> float:
    denominator = 2.0 * tp + fp + fn
    return float(2.0 * tp / denominator) if denominator else 0.0


def _recall_from_counts(tp: float, fp: float, fn: float) -> float:
    return float(tp / (tp + fn)) if (tp + fn) else 0.0


def _precision_from_counts(tp: float, fp: float, fn: float) -> float:
    return float(tp / (tp + fp)) if (tp + fp) else 0.0


_METRICS = {
    "f1": _f1_from_counts,
    "recall": _recall_from_counts,
    "precision": _precision_from_counts,
}


def bootstrap_metric_difference(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    metric: str = "f1",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap 95% percentile CI for metric(a) - metric(b) on the test set.

    **Paired**: one resample of *row positions* is applied to both models, so the
    interval describes the difference between them rather than the sum of their separate
    sampling errors. Resampling the two independently would widen the interval enough to
    hide a real difference.

    Thresholds are the ones already tuned on validation and are held fixed through every
    resample. Re-tuning them inside the bootstrap would measure the threshold tuner's
    variance as well, and would let test rows choose a threshold.

    Confusion counts are accumulated as weighted sums of per-row outcome masks rather
    than by rebuilding a prediction vector each time, which is what makes 2,000
    resamples over 68,000 rows cheap.
    """
    if metric not in _METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(_METRICS)}")
    fn_metric = _METRICS[metric]

    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)
    tp_a, fp_a, fn_a = _outcome_masks(y_true, proba_a, threshold_a)
    tp_b, fp_b, fn_b = _outcome_masks(y_true, proba_b, threshold_b)

    observed = fn_metric(tp_a.sum(), fp_a.sum(), fn_a.sum()) - fn_metric(
        tp_b.sum(), fp_b.sum(), fn_b.sum()
    )

    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=float)
    skipped = 0
    for i in range(resamples):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        if not (weights * (y_true == 1)).sum():
            # A resample with no positive row has an undefined F1 for both models; it is
            # counted and excluded rather than scored as 0.0, which would drag the
            # interval down with an artefact of the resampling.
            skipped += 1
            differences[i] = np.nan
            continue
        differences[i] = fn_metric(
            float(weights[tp_a].sum()), float(weights[fp_a].sum()), float(weights[fn_a].sum())
        ) - fn_metric(
            float(weights[tp_b].sum()), float(weights[fp_b].sum()), float(weights[fn_b].sum())
        )

    usable = differences[np.isfinite(differences)]
    if usable.size == 0:  # pragma: no cover - needs a test set with no positives
        return {
            "metric": metric,
            "observed_difference": observed,
            "ci_low": None,
            "ci_high": None,
            "resamples": resamples,
            "skipped_resamples": skipped,
            "note": "no resample contained a positive row",
        }

    low, high = (float(v) for v in np.percentile(usable, [2.5, 97.5]))
    return {
        "metric": metric,
        "paired": True,
        "observed_difference": observed,
        "ci_low": low,
        "ci_high": high,
        "ci_excludes_zero": bool(low > 0.0 or high < 0.0),
        "share_favouring_a": float((usable > 0).mean()),
        "resamples": int(resamples),
        "usable_resamples": int(usable.size),
        "skipped_resamples": int(skipped),
        "thresholds": {"a": float(threshold_a), "b": float(threshold_b)},
        "interpretation": (
            "a 95% percentile interval that contains 0 means this test set cannot "
            "distinguish the two models at this operating point"
        ),
    }


# ----------------------------------------------------- cross-seed aggregation


def rank_stability(
    importances: dict[int, Sequence[float]],
    feature_names: Sequence[str],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Spearman rank agreement of per-feature importance across seeds.

    The fix plan asks whether the explanation is stable, not merely whether it exists.
    Reported three ways because they can disagree: the pairwise Spearman correlation of
    the full 23-feature ranking, the mean rank of each feature, and the overlap of the
    top-k sets. A high Spearman with a churning top-5 is the case that matters for a
    paper -- it means the headline "most important features" sentence is not reproducible
    even though the overall ordering is.
    """
    from scipy.stats import spearmanr

    seeds = sorted(importances)
    if len(seeds) < 2:
        return {
            "seeds": seeds,
            "pairwise_spearman": {},
            "mean_spearman": None,
            "note": "rank stability needs at least two seeds",
        }

    matrix = np.array([np.asarray(importances[s], dtype=float) for s in seeds])
    pairwise: dict[str, float] = {}
    for i, left in enumerate(seeds):
        for right in seeds[i + 1 :]:
            rho = spearmanr(matrix[i], matrix[seeds.index(right)]).statistic
            pairwise[f"{left}-{right}"] = float(rho)

    # Rank 1 = most important.
    ranks = np.array([(-row).argsort().argsort() + 1 for row in matrix], dtype=float)
    mean_rank = ranks.mean(axis=0)
    order = mean_rank.argsort()

    top_sets = [set(np.asarray(feature_names)[(-row).argsort()[:top_k]]) for row in matrix]
    always = set.intersection(*top_sets)
    ever = set.union(*top_sets)

    values = list(pairwise.values())
    return {
        "seeds": seeds,
        "pairwise_spearman": pairwise,
        "mean_spearman": float(np.mean(values)),
        "min_spearman": float(np.min(values)),
        "features_by_mean_rank": [
            {
                "feature": str(feature_names[i]),
                "mean_rank": float(mean_rank[i]),
                "rank_sd": float(ranks[:, i].std(ddof=1)),
                "mean_importance": float(matrix[:, i].mean()),
            }
            for i in order
        ],
        "top_k": int(top_k),
        "top_k_in_every_seed": sorted(always),
        "top_k_in_any_seed": sorted(ever),
        "top_k_stability": float(len(always) / len(ever)) if ever else None,
    }
