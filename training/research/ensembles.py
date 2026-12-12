"""Ensembles for fix-plan Phase 3, with the stacking deviation fixed.

The fix plan asks for three ensembles, "all chosen on validation":

  - plain average at threshold 0.5 (the baseline),
  - weighted average, with weight and threshold tuned for a target false-positive rate,
  - stacking, **only with real out-of-fold predictions**.

That last clause names a real defect in `training/models/train_ensemble.py`:
`compare_strategies` fits the stacking meta-model on `(proba_xgb_val, proba_tabnet_val)`
and then scores that same meta-model on those same validation rows. A logistic
regression evaluated on its own training rows is optimistically biased, so stacking was
being compared against average and weighted on unequal terms -- it got to fit the data
it was judged on and they did not.

**Three sequential steps need three disjoint pieces of validation data.** Calibration
produces the scores that ensemble fitting consumes, and ensemble fitting produces the
scores that threshold tuning consumes. The fix plan's rule ("use separate validation
halves where one step's output feeds another") therefore needs applying twice, not once:

  - `val_a`            -> fit the calibrators, choose isotonic vs sigmoid.
  - `val_b` first half  -> fit the stacking meta-model and tune the blend weight.
  - `val_b` second half -> tune every threshold.
  - `test`             -> scored once, never consulted.

Calibrated probabilities on `val_b` are out-of-sample for the base models (fitted on
train) *and* for the calibrators (fitted on `val_a`), which is what makes them honest
inputs to a meta-model. Fitting the meta-model on `val_a` instead would have been worse
than the original bug: the calibrators were fitted there, so isotonic maps those rows
almost perfectly and the meta-model would learn from scores no future row will resemble.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from training.research.metrics import (
    DEFAULT_THRESHOLD,
    TARGET_FPRS,
    metric_set,
    tune_threshold_for_fpr,
)

#: Blend weights searched for the weighted average, 0.00 to 1.00 in steps of 0.05 --
#: the same grid `training/models/train_ensemble.py` uses, kept identical so the two
#: results are comparable.
WEIGHT_GRID: tuple[float, ...] = tuple(round(w, 2) for w in np.arange(0.0, 1.01, 0.05))

STRATEGIES = ("average", "weighted", "stacking")


@dataclass
class Ensemble:
    """One fitted combination rule, plus how it was chosen."""

    strategy: str
    info: dict = field(default_factory=dict)
    weight: float | None = None
    meta_model: Any = None

    def combine(self, proba_xgb: np.ndarray, proba_tabnet: np.ndarray) -> np.ndarray:
        proba_xgb = np.asarray(proba_xgb, dtype=float)
        proba_tabnet = np.asarray(proba_tabnet, dtype=float)
        if self.strategy == "average":
            return (proba_xgb + proba_tabnet) / 2.0
        if self.strategy == "weighted":
            assert self.weight is not None
            return self.weight * proba_xgb + (1.0 - self.weight) * proba_tabnet
        if self.strategy == "stacking":
            assert self.meta_model is not None
            features = np.column_stack([proba_xgb, proba_tabnet])
            return np.asarray(self.meta_model.predict_proba(features)[:, 1], dtype=float)
        raise ValueError(f"unknown strategy {self.strategy!r}")


def split_tuning_half(index_length: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Divide the validation tuning half into fit and threshold pieces.

    Positions within `val_b`, shuffled so the two pieces are exchangeable. Returned as
    positions rather than row ids because the caller already holds `val_b`'s score
    arrays and indexes into them directly.
    """
    rng = np.random.default_rng(seed + 9000)
    shuffled = rng.permutation(index_length)
    cut = index_length // 2
    return np.sort(shuffled[:cut]), np.sort(shuffled[cut:])


def tune_weight(
    proba_xgb: np.ndarray,
    proba_tabnet: np.ndarray,
    y: np.ndarray,
    target_fpr: float | None = None,
) -> dict[str, Any]:
    """Pick the blend weight on the ensemble-fitting piece of validation.

    Scored by **average precision**, not ROC-AUC, which is where this departs from
    `train_ensemble.py::tune_weight`. At a 1.57% positive rate ROC-AUC is dominated by
    the 98.4% of rows that are benign, and every weight in the grid scores within a
    fraction of a point of every other -- the criterion cannot distinguish them.
    Average precision is sensitive to exactly the part of the ranking that matters.

    `target_fpr` additionally restricts the search to weights that can *reach* that
    false-positive rate with a non-trivial recall, so "tuned for a target FPR" means
    what it says rather than being a threshold decision wearing a weight's clothes.
    """
    y = np.asarray(y).astype(int)
    scores: dict[float, float] = {}
    for weight in WEIGHT_GRID:
        combined = weight * proba_xgb + (1.0 - weight) * proba_tabnet
        if len(np.unique(y)) < 2:
            scores[weight] = float("nan")
            continue
        score = float(average_precision_score(y, combined))
        if target_fpr is not None:
            tuned = tune_threshold_for_fpr(y, combined, target_fpr)
            # A weight that cannot hit the target at all is not a candidate for a
            # result reported *as* hitting that target.
            if not tuned["target_met"]:
                score = -1.0
        scores[weight] = score
    # Ties are common and must not be broken by grid order. When both models rank the
    # fitting half nearly perfectly, many weights score identically, and `max` would
    # return the *first* of them -- weight 0.0, which hands the whole decision to TabNet
    # purely because the grid ascends. Among tied weights the one closest to 0.5 is
    # chosen instead: the least committed blend, which is the honest answer when the
    # data cannot distinguish them. How many tied is reported, because a wide tie means
    # the weight does not matter on this data and should not be presented as a finding.
    finite = {w: v for w, v in scores.items() if np.isfinite(v)}
    if not finite:
        best, tied = 0.5, len(scores)
    else:
        best_score = max(finite.values())
        tied_weights = [w for w, v in finite.items() if abs(v - best_score) <= 1e-12]
        best = min(tied_weights, key=lambda w: (abs(w - 0.5), -w))
        tied = len(tied_weights)
    return {
        "weight": float(best),
        "criterion": "average precision on the ensemble-fitting half"
        + (f", restricted to weights reaching FPR <= {target_fpr:g}" if target_fpr else ""),
        "tie_break": "closest to 0.5 among equally-scoring weights",
        "tied_weights": int(tied),
        "grid_scores": {
            str(k): (None if not np.isfinite(v) else round(v, 6)) for k, v in scores.items()
        },
        "best_score": (
            None if best not in scores or not np.isfinite(scores[best]) else float(scores[best])
        ),
    }


def fit_stacking(
    proba_xgb: np.ndarray, proba_tabnet: np.ndarray, y: np.ndarray
) -> tuple[LogisticRegression, dict]:
    """Fit the meta-model on genuinely out-of-sample base-model scores.

    `class_weight="balanced"` because the fitting half carries the corpus's 1.57%
    positive rate; an unweighted logistic regression on that would learn to predict the
    negative class and the stack would be strictly worse than either base model.
    """
    features = np.column_stack([proba_xgb, proba_tabnet])
    meta = LogisticRegression(class_weight="balanced", max_iter=1000)
    meta.fit(features, np.asarray(y).astype(int))
    return meta, {
        "coefficients": {
            "xgboost": float(meta.coef_[0][0]),
            "tabnet": float(meta.coef_[0][1]),
            "intercept": float(meta.intercept_[0]),
        },
        "fitted_on": "the ensemble-fitting half of val_b (out-of-sample for both base "
        "models and both calibrators)",
        "class_weight": "balanced",
        "rows": int(len(y)),
        "positives": int((np.asarray(y) == 1).sum()),
    }


def build_all(
    proba_xgb_val_b: np.ndarray,
    proba_tabnet_val_b: np.ndarray,
    y_val_b: np.ndarray,
    seed: int,
    target_fprs: Sequence[float] = TARGET_FPRS,
) -> dict[str, Any]:
    """Fit all three ensembles on the first half of `val_b`, tune thresholds on the
    second half, and return everything needed to score test exactly once.
    """
    fit_idx, thr_idx = split_tuning_half(len(y_val_b), seed)
    y_fit, y_thr = y_val_b[fit_idx], y_val_b[thr_idx]

    ensembles: dict[str, Ensemble] = {
        "average": Ensemble(
            "average",
            info={
                "rule": "unweighted mean of the two calibrated probabilities",
                "chosen": "nothing is fitted; this is the baseline the others must beat",
            },
        )
    }

    weight_result = tune_weight(proba_xgb_val_b[fit_idx], proba_tabnet_val_b[fit_idx], y_fit)
    ensembles["weighted"] = Ensemble(
        "weighted", info={"weight_selection": weight_result}, weight=weight_result["weight"]
    )

    meta, meta_info = fit_stacking(proba_xgb_val_b[fit_idx], proba_tabnet_val_b[fit_idx], y_fit)
    ensembles["stacking"] = Ensemble("stacking", info={"meta_model": meta_info}, meta_model=meta)

    out: dict[str, Any] = {
        "validation_use": {
            "ensemble_fitting_rows": int(len(fit_idx)),
            "ensemble_fitting_positives": int((y_fit == 1).sum()),
            "threshold_tuning_rows": int(len(thr_idx)),
            "threshold_tuning_positives": int((y_thr == 1).sum()),
            "note": (
                "val_b is halved because three sequential steps (calibrate, combine, "
                "threshold) each consume the previous step's output. val_a fitted the "
                "calibrators."
            ),
        },
        "ensembles": {},
    }

    for name, ensemble in ensembles.items():
        combined_thr = ensemble.combine(proba_xgb_val_b[thr_idx], proba_tabnet_val_b[thr_idx])
        thresholds: dict[str, Any] = {
            "default": {"threshold": DEFAULT_THRESHOLD, "source": "fixed at 0.5, not tuned"}
        }
        for target in target_fprs:
            thresholds[f"fpr_{target:g}"] = tune_threshold_for_fpr(y_thr, combined_thr, target)
        out["ensembles"][name] = {
            "strategy": name,
            "info": ensemble.info,
            "weight": ensemble.weight,
            "thresholds": thresholds,
            "_object": ensemble,
        }
    return out


def score_test(
    built: dict[str, Any],
    proba_xgb_test: np.ndarray,
    proba_tabnet_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Apply every ensemble at every threshold to test, once.

    Returns metrics plus the combined test probabilities, which stage D needs for the
    McNemar test and the bootstrap confidence interval -- recomputing them there would
    risk recomputing them differently.
    """
    results: dict[str, Any] = {}
    for name, entry in built["ensembles"].items():
        ensemble: Ensemble = entry["_object"]
        combined = ensemble.combine(proba_xgb_test, proba_tabnet_test)
        points: dict[str, Any] = {}
        for key, tuning in entry["thresholds"].items():
            points[key] = {
                "tuning": tuning,
                "test": metric_set(y_test, combined, tuning["threshold"]),
            }
        results[name] = {
            "strategy": name,
            "weight": entry["weight"],
            "info": entry["info"],
            "operating_points": points,
            "test_proba": combined,
        }
    return results
