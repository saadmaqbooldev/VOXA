"""Model training and calibration for fix-plan Phase 3.

Three things here differ deliberately from `training/models/` and
`training/evaluation/calibrate.py`, and each is a correctness choice rather than a
preference.

**1. Early stopping uses a slice of train, not validation.** The existing
`train_final_model` functions stop on the validation set. With Phase 3's four-way split
that would let `val_a` both choose the model's stopping point *and* fit its calibrator,
so the calibrator would be fitted on data that had already influenced the model. An
inner stratified slice of train (`EARLY_STOPPING_FRACTION`) is used instead, leaving
`val_a` purely for calibration and `val_b` purely for thresholds and ensemble weights.

**2. The calibration method is chosen by cross-validated Brier score inside `val_a`,
not by Brier on the same rows the calibrator was fitted to.**
`training/evaluation/calibrate.py::compare_on_validation` fits both calibrators on
`X_val` and compares their Brier scores on `X_val`. Isotonic regression is far more
flexible than Platt scaling, so it can fit those exact rows better almost by
construction -- the comparison is biased towards isotonic whether or not isotonic
generalises better. Here each method is scored by k-fold CV *within* `val_a`, the winner
is chosen on that out-of-fold score, and only then is it refitted on all of `val_a`.

**3. TabNet's class handling is sampling, not loss weighting, and is labelled as such.**
`scale_pos_weight` reweights XGBoost's *loss*; pytorch-tabnet's `weights=1` performs
balanced *sampling*. They are not the same intervention and the results record which
each model got.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.preprocess import Preprocessor

#: Share of the training partition held back purely to early-stop on.
EARLY_STOPPING_FRACTION = 0.10

#: Folds used to choose isotonic vs sigmoid inside the calibration half.
CALIBRATION_CV_FOLDS = 5

#: TabNet cost is driven by optimiser *steps*, not rows, so batch size must scale with
#: the training set. Measured precedent: the Chunk 4.3 run took 831 s for one fit on
#: ~7,000 rows at `batch_size=64` (109 steps/epoch). At that batch size, 204,000 rows
#: would be 3,194 steps/epoch and the 12 fits Phase 3 needs would take days.
TABNET_STEPS_PER_EPOCH = 100
TABNET_MIN_BATCH = 256
TABNET_MAX_BATCH = 4096

XGB_PARAMS: dict[str, Any] = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 1,
    "tree_method": "hist",
    "n_jobs": 0,
}
XGB_N_ESTIMATORS = 600
XGB_EARLY_STOPPING_ROUNDS = 30

TABNET_PARAMS: dict[str, Any] = {
    "n_d": 16,
    "n_a": 16,
    "n_steps": 4,
    "gamma": 1.3,
    "lambda_sparse": 1e-4,
}
TABNET_MAX_EPOCHS = 60
TABNET_PATIENCE = 10
TABNET_LR = 0.02


def tabnet_batch_size(n_train: int) -> int:
    """Batch size that keeps the step count per epoch roughly constant."""
    raw = max(1, n_train // TABNET_STEPS_PER_EPOCH)
    return int(min(TABNET_MAX_BATCH, max(TABNET_MIN_BATCH, raw)))


@dataclass
class Fitted:
    """One trained-and-calibrated model, plus everything measured while fitting it."""

    name: str
    model: Any
    calibrator: Any
    calibration_method: str
    info: dict = field(default_factory=dict)

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))[:, 1]

    def proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated positive-class probability."""
        raw = self.raw_proba(X)
        if self.calibration_method == "sigmoid":
            out = self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        else:
            out = self.calibrator.predict(raw)
        return np.clip(np.asarray(out, dtype=float), 0.0, 1.0)


# ------------------------------------------------------------------ preprocessing


def fit_preprocessor(frame: pd.DataFrame, train_index: np.ndarray) -> Preprocessor:
    """Fit the **shipped** `voxa.core.preprocess.Preprocessor` on the training rows only.

    Deliberately the production class rather than a research reimplementation: it carries
    the sentinel handling, the log1p list and the ADR 0004 constant-feature
    neutralisation, so a model trained here sees exactly what the deployed engine would
    feed it. Fitting on anything but train would leak.
    """
    return Preprocessor().fit(frame.iloc[train_index][list(FEATURE_NAMES)])


def transform(preprocessor: Preprocessor, frame: pd.DataFrame, index: np.ndarray) -> np.ndarray:
    return preprocessor.transform(frame.iloc[index][list(FEATURE_NAMES)])


def _inner_early_stopping_split(
    y: np.ndarray, seed: int, fraction: float = EARLY_STOPPING_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified fit/early-stopping division *inside* the training partition."""
    rng = np.random.default_rng(seed + 7000)
    fit_parts: list[np.ndarray] = []
    stop_parts: list[np.ndarray] = []
    for value in (0, 1):
        members = np.where(y == value)[0]
        shuffled = rng.permutation(members)
        n_stop = max(1, int(round(len(shuffled) * fraction))) if len(shuffled) > 1 else 0
        stop_parts.append(shuffled[:n_stop])
        fit_parts.append(shuffled[n_stop:])
    return np.concatenate(fit_parts), np.concatenate(stop_parts)


# --------------------------------------------------------------------- base models


def scale_pos_weight(y_train: np.ndarray) -> float:
    """Negatives over positives, the standard XGBoost class-imbalance correction.

    Computed from the **training** labels only. At this corpus's 1.57% positive rate it
    is roughly 63, so it is doing real work rather than being a formality.
    """
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    return float(negatives / positives) if positives else 1.0


def train_xgboost(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[Any, dict]:
    fit_idx, stop_idx = _inner_early_stopping_split(y, seed)
    weight = scale_pos_weight(y[fit_idx])
    model = xgb.XGBClassifier(
        n_estimators=XGB_N_ESTIMATORS,
        early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=weight,
        random_state=seed,
        **XGB_PARAMS,
    )
    started = time.perf_counter()
    model.fit(
        X[fit_idx],
        y[fit_idx],
        eval_set=[(X[stop_idx], y[stop_idx])],
        verbose=False,
    )
    info = {
        "fit_seconds": round(time.perf_counter() - started, 2),
        "fit_rows": int(len(fit_idx)),
        "early_stopping_rows": int(len(stop_idx)),
        "scale_pos_weight": weight,
        "best_iteration": int(getattr(model, "best_iteration", -1)),
        "n_estimators_cap": XGB_N_ESTIMATORS,
        # `aucpr`, not `auc`: at a 1.57% positive rate, ROC-AUC on the stopping slice is
        # dominated by the negatives and barely moves, so it is a poor stopping signal.
        "eval_metric": "aucpr",
        "class_handling": "scale_pos_weight (loss reweighting)",
        "params": dict(XGB_PARAMS),
    }
    return model, info


def train_tabnet(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[Any, dict]:
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    fit_idx, stop_idx = _inner_early_stopping_split(y, seed)
    batch = tabnet_batch_size(len(fit_idx))
    torch.manual_seed(seed)
    model = TabNetClassifier(
        **TABNET_PARAMS,
        seed=seed,
        device_name="cpu",
        optimizer_params={"lr": TABNET_LR},
        verbose=0,
    )
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            X[fit_idx],
            y[fit_idx],
            eval_set=[(X[stop_idx], y[stop_idx])],
            eval_metric=["auc"],
            max_epochs=TABNET_MAX_EPOCHS,
            patience=TABNET_PATIENCE,
            batch_size=batch,
            virtual_batch_size=max(64, batch // 8),
            weights=1,
        )
    info = {
        "fit_seconds": round(time.perf_counter() - started, 2),
        "fit_rows": int(len(fit_idx)),
        "early_stopping_rows": int(len(stop_idx)),
        "batch_size": batch,
        "virtual_batch_size": max(64, batch // 8),
        "best_epoch": int(getattr(model, "best_epoch", -1)),
        "max_epochs": TABNET_MAX_EPOCHS,
        # Named precisely: this is balanced *sampling*, not loss reweighting, and so is
        # not the same intervention XGBoost's scale_pos_weight performs.
        "class_handling": "weights=1 (balanced sampling, NOT loss reweighting)",
        "params": dict(TABNET_PARAMS),
        "learning_rate": TABNET_LR,
    }
    return model, info


# --------------------------------------------------------------------- calibration


def _fit_calibrator(method: str, raw: np.ndarray, y: np.ndarray) -> Any:
    if method == "sigmoid":
        calibrator: Any = LogisticRegression()
        calibrator.fit(raw.reshape(-1, 1), y)
        return calibrator
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw, y)
        return calibrator
    raise ValueError(f"unknown calibration method {method!r}")


def _apply(method: str, calibrator: Any, raw: np.ndarray) -> np.ndarray:
    if method == "sigmoid":
        out = calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
    else:
        out = calibrator.predict(raw)
    return np.clip(np.asarray(out, dtype=float), 0.0, 1.0)


def choose_calibration(
    raw_val_a: np.ndarray, y_val_a: np.ndarray, folds: int = CALIBRATION_CV_FOLDS
) -> dict[str, Any]:
    """Pick isotonic or sigmoid by **out-of-fold** Brier score inside the calibration half.

    Why not simply compare Brier on the rows each calibrator was fitted to, as
    `training/evaluation/calibrate.py` does: isotonic regression is a step function with
    as many degrees of freedom as it needs, so it can fit those exact rows better than a
    two-parameter sigmoid almost regardless of which generalises better. Scoring in-sample
    therefore selects isotonic by construction. Cross-validating inside `val_a` costs
    nothing but a few seconds and makes the comparison mean something.

    Falls back to sigmoid when the half is too small or single-class to cross-validate --
    the more constrained model, which is the right default when there is too little data
    to tell.
    """
    raw_val_a = np.asarray(raw_val_a, dtype=float)
    y_val_a = np.asarray(y_val_a).astype(int)
    positives = int((y_val_a == 1).sum())
    usable = min(folds, positives, int((y_val_a == 0).sum()))

    if usable < 2:
        method = "sigmoid"
        return {
            "method": method,
            "selection": "fallback",
            "reason": (
                f"calibration half has {positives} positive(s); too few to cross-validate, "
                "so the more constrained model is used"
            ),
            "cv_brier": {},
            "calibrator": _fit_calibrator(method, raw_val_a, y_val_a),
        }

    splitter = StratifiedKFold(n_splits=usable, shuffle=True, random_state=0)
    scores: dict[str, list[float]] = {"isotonic": [], "sigmoid": []}
    for fit_idx, score_idx in splitter.split(raw_val_a.reshape(-1, 1), y_val_a):
        for method in scores:
            try:
                calibrator = _fit_calibrator(method, raw_val_a[fit_idx], y_val_a[fit_idx])
                predicted = _apply(method, calibrator, raw_val_a[score_idx])
                scores[method].append(float(brier_score_loss(y_val_a[score_idx], predicted)))
            except Exception:  # noqa: BLE001 - a degenerate fold must not kill selection
                scores[method].append(float("inf"))

    cv_brier = {m: float(np.mean(v)) for m, v in scores.items()}
    method = min(cv_brier, key=lambda m: cv_brier[m])
    return {
        "method": method,
        "selection": f"lowest {usable}-fold out-of-fold Brier inside the calibration half",
        "cv_brier": cv_brier,
        "calibrator": _fit_calibrator(method, raw_val_a, y_val_a),
    }


def fit_and_calibrate(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_a: np.ndarray,
    y_val_a: np.ndarray,
    seed: int,
) -> Fitted:
    """Train one base model on train, then calibrate it on the calibration half only."""
    trainer = {"xgboost": train_xgboost, "tabnet": train_tabnet}[name]
    model, info = trainer(X_train, y_train, seed)
    raw_val_a = np.asarray(model.predict_proba(X_val_a))[:, 1]
    chosen = choose_calibration(raw_val_a, y_val_a)
    info["calibration"] = {
        "method": chosen["method"],
        "selection": chosen["selection"],
        "cv_brier": chosen["cv_brier"],
        "reason": chosen.get("reason"),
    }
    return Fitted(name, model, chosen["calibrator"], chosen["method"], info)
