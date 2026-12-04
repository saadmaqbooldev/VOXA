"""Optuna hyperparameter search for TabNet. Roadmap Chunk 4.2, task 2.

TabNet trials are far more expensive than XGBoost's (each is a full neural-
network training run, not a boosted-tree fit), so this search uses a much
smaller budget than `training/models/tuning/xgb_search.py`'s 50 trials, and a
single held-out validation split rather than 5-fold CV -- still with early
stopping against that same validation split per trial, so an expensive trial
still stops as soon as it plateaus.
"""

from __future__ import annotations

import warnings

import numpy as np
import optuna
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import roc_auc_score

# Documented bounds (also enforced directly in _suggest_params below).
SEARCH_SPACE_BOUNDS = {
    "n_d": "int[8, 64]",
    "n_a": "int[8, 64]",
    "n_steps": "int[3, 7]",
    "gamma": "float[1.0, 2.0]",
    "lambda_sparse": "float[1e-4, 1e-2] (log scale)",
    "learning_rate": "float[1e-3, 5e-2] (log scale)",
    "batch_size": "categorical, capped to the training-set size (see _batch_size_choices)",
}

# Candidate batch sizes, largest first. TabNet's own library default
# (batch_size=1024) silently produces a single, near-degenerate batch on a
# training set far smaller than that -- confirmed while building this module:
# on ~250 training rows, batch_size=1024 got stuck at best_val_auc ~0.02
# (worse than chance) while a training-set-appropriate batch size reached
# AUC 1.0. So batch size choices are capped below the actual training-set
# size, not offered unconditionally.
_BATCH_SIZE_CANDIDATES = (1024, 512, 256, 128, 64)


def _batch_size_choices(n_train: int) -> list[int]:
    choices = [b for b in _BATCH_SIZE_CANDIDATES if b <= n_train]
    return choices or [_BATCH_SIZE_CANDIDATES[-1]]


def _suggest_params(trial: optuna.Trial, n_train: int) -> dict:
    return {
        "n_d": trial.suggest_int("n_d", 8, 64),
        "n_a": trial.suggest_int("n_a", 8, 64),
        "n_steps": trial.suggest_int("n_steps", 3, 7),
        "gamma": trial.suggest_float("gamma", 1.0, 2.0),
        "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-4, 1e-2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 5e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", _batch_size_choices(n_train)),
    }


def _objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    max_epochs: int,
    patience: int,
) -> float:
    params = _suggest_params(trial, n_train=len(X_train))
    batch_size = params.pop("batch_size")
    learning_rate = params.pop("learning_rate")

    torch.manual_seed(seed)
    model = TabNetClassifier(
        **params,
        seed=seed,
        device_name="cpu",
        optimizer_params={"lr": learning_rate},
        verbose=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=["auc"],
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=min(128, batch_size),
            weights=1,
        )

    val_auc = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
    trial.set_user_attr("best_epoch", int(model.best_epoch))
    return val_auc


def run_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 15,
    seed: int = 42,
    max_epochs: int = 100,
    patience: int = 15,
) -> optuna.Study:
    """Single-split-validated Optuna search over SEARCH_SPACE_BOUNDS,
    optimizing validation ROC-AUC. Returns the completed Study;
    `study.best_params` includes `batch_size` and `learning_rate`, and
    `study.best_trial.user_attrs["best_epoch"]` is the early-stopped epoch
    that actually achieved the best score."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, X_val, y_val, seed, max_epochs, patience),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return study
