"""Optuna hyperparameter search for XGBoost. Roadmap Chunk 4.1, task 2.

Each trial's score is the best mean 5-fold CV ROC-AUC `xgb.cv` reaches under
early stopping -- not a single train/test split, so the search itself already
guards a bit against overfitting to one particular fold before the final model
is even trained.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

# Documented bounds (also enforced directly in _suggest_params below).
SEARCH_SPACE_BOUNDS = {
    "max_depth": "int[3, 10]",
    "learning_rate": "float[0.01, 0.3] (log scale)",
    "n_estimators": "int[50, 500]",
    "subsample": "float[0.5, 1.0]",
    "colsample_bytree": "float[0.5, 1.0]",
    "min_child_weight": "int[1, 10]",
    "gamma": "float[0.0, 5.0]",
    "reg_lambda": "float[0.0, 10.0]",
}


def _suggest_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
    }


def _objective(
    trial: optuna.Trial,
    dtrain: xgb.DMatrix,
    scale_pos_weight: float,
    seed: int,
    early_stopping_rounds: int,
) -> float:
    params = _suggest_params(trial)
    n_estimators = trial.suggest_int("n_estimators", 50, 500)

    booster_params = {
        **params,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale_pos_weight,
        "seed": seed,
    }

    cv_results = xgb.cv(
        booster_params,
        dtrain,
        num_boost_round=n_estimators,
        nfold=5,
        stratified=True,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed,
        metrics="auc",
        verbose_eval=False,
    )
    cv_results = cast(pd.DataFrame, cv_results)
    best_round = int(cv_results["test-auc-mean"].idxmax())
    best_auc = float(cv_results["test-auc-mean"].iloc[best_round])
    trial.set_user_attr("best_iteration", best_round + 1)
    return best_auc


def run_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    n_trials: int = 50,
    seed: int = 42,
    early_stopping_rounds: int = 20,
) -> optuna.Study:
    """5-fold-CV Optuna search over the space in SEARCH_SPACE_BOUNDS, optimizing
    ROC-AUC. Returns the completed Study; `study.best_params` includes
    `n_estimators`, and `study.best_trial.user_attrs["best_iteration"]` is the
    early-stopped round count that actually achieved the best score."""
    dtrain = xgb.DMatrix(X_train, label=y_train)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        lambda trial: _objective(trial, dtrain, scale_pos_weight, seed, early_stopping_rounds),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return study
