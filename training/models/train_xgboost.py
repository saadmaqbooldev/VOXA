"""Trains, tunes, and serializes the XGBoost classifier. Roadmap Chunk 4.1.

Sequence: default-parameter reference model -> Optuna hyperparameter search
(training/models/tuning/xgb_search.py) -> final model retrained on the best
params with early stopping against the validation split -> native (gain) and
permutation feature importance -> serialized to XGBoost's own JSON format.

**Scope, stated plainly** (same as training/models/baseline.py): the real run
in docs/xgboost_results.md uses EMBER's malicious/benign proxy features, not
BODMAS ransomware -- BODMAS's raw binaries were never acquired (documented
since docs/eda_report.md). This validates the training pipeline machinery
end-to-end on real data and a real label; it is not the ransomware-specific
model the final report needs.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from training.models.tuning.xgb_search import run_search
from voxa.core.features.spec import FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
MLRUNS_DIR = REPO_ROOT / "mlruns"
SEED = 42


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    return n_neg / n_pos if n_pos else 1.0


def train_default_baseline(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int = SEED
) -> tuple[xgb.XGBClassifier, float]:
    """Task 1: an untuned reference point every tuned result is compared against."""
    scale_pos_weight = compute_scale_pos_weight(y_train)
    model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight, random_state=seed, eval_metric="auc"
    )
    model.fit(X_train, y_train)
    val_auc = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
    return model, val_auc


def train_final_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    best_params: dict,
    scale_pos_weight: float,
    seed: int = SEED,
    early_stopping_rounds: int = 20,
    sample_weight: np.ndarray | None = None,
) -> xgb.XGBClassifier:
    """Task 3: retrain on the tuned hyperparameters with early stopping against
    the validation split -- the chosen iteration count is model.best_iteration,
    recorded by the caller, not re-derived from the CV search's own estimate.
    `sample_weight` is optional, per-row training weight on top of
    `scale_pos_weight`'s class-level balancing -- used by
    training/evaluation/error_analysis.py's Chunk 4.3 improvement iteration to
    upweight a specific error-prone segment, not part of the original Chunk
    4.1 tuning run."""
    params = dict(best_params)
    n_estimators = params.pop("n_estimators")
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        **params,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        sample_weight=sample_weight,
        verbose=False,
    )
    return model


def compute_feature_importance(
    model: xgb.XGBClassifier, X_val: np.ndarray, y_val: np.ndarray, seed: int = SEED
) -> dict:
    """Task 5: native (gain) importance from the booster, plus permutation
    importance on the validation split, both keyed by real feature names."""
    booster = model.get_booster()
    booster.feature_names = list(FEATURE_NAMES)
    gain_raw = booster.get_score(importance_type="gain")
    gain = {name: gain_raw.get(name, 0.0) for name in FEATURE_NAMES}

    perm = permutation_importance(
        model, X_val, y_val, scoring="roc_auc", n_repeats=10, random_state=seed
    )
    permutation = {name: float(perm.importances_mean[i]) for i, name in enumerate(FEATURE_NAMES)}

    return {"gain": gain, "permutation": permutation}


def run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_trials: int = 50,
    seed: int = SEED,
) -> dict:
    scale_pos_weight = compute_scale_pos_weight(y_train)

    default_model, default_val_auc = train_default_baseline(X_train, y_train, X_val, y_val, seed)

    study = run_search(X_train, y_train, scale_pos_weight, n_trials=n_trials, seed=seed)
    best_params = dict(study.best_params)
    best_iteration = study.best_trial.user_attrs["best_iteration"]

    final_model = train_final_model(
        X_train, y_train, X_val, y_val, best_params, scale_pos_weight, seed=seed
    )
    tuned_val_auc = float(roc_auc_score(y_val, final_model.predict_proba(X_val)[:, 1]))
    tuned_test_auc = float(roc_auc_score(y_test, final_model.predict_proba(X_test)[:, 1]))

    importance = compute_feature_importance(final_model, X_val, y_val, seed=seed)

    return {
        "scale_pos_weight": scale_pos_weight,
        "default_val_auc": default_val_auc,
        "search_best_cv_auc": study.best_value,
        "search_n_trials": n_trials,
        "best_params": best_params,
        "best_iteration_from_search": best_iteration,
        "final_model_best_iteration": int(final_model.best_iteration),
        "tuned_val_auc": tuned_val_auc,
        "tuned_test_auc": tuned_test_auc,
        "feature_importance": importance,
        "model": final_model,
        "study": study,
    }


def save_model(model: xgb.XGBClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(path))


def log_to_mlflow(result: dict, split_scenario_tag: str, seed: int) -> None:
    """Same local SQLite-backed store as training/models/baseline.py so both
    live in one queryable experiment history."""
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("voxa-xgboost")
    with mlflow.start_run(run_name="xgboost_tuned"):
        mlflow.set_tag("split_scenario", split_scenario_tag)
        mlflow.log_param("seed", seed)
        mlflow.log_param("search_n_trials", result["search_n_trials"])
        for key, value in result["best_params"].items():
            mlflow.log_param(f"best_{key}", value)
        mlflow.log_metric("scale_pos_weight", result["scale_pos_weight"])
        mlflow.log_metric("default_val_auc", result["default_val_auc"])
        mlflow.log_metric("search_best_cv_auc", result["search_best_cv_auc"])
        mlflow.log_metric("tuned_val_auc", result["tuned_val_auc"])
        mlflow.log_metric("tuned_test_auc", result["tuned_test_auc"])
        mlflow.log_metric("final_model_best_iteration", result["final_model_best_iteration"])


def write_report(result: dict, report_path: Path) -> None:
    gain_sorted = sorted(
        result["feature_importance"]["gain"].items(), key=lambda kv: kv[1], reverse=True
    )
    perm_sorted = sorted(
        result["feature_importance"]["permutation"].items(), key=lambda kv: kv[1], reverse=True
    )

    lines = [
        "# XGBoost results",
        "",
        "Per roadmap Chunk 4.1. Generated by `python -m training.models.train_xgboost`.",
        "",
        "**Scope.** EMBER malicious/benign proxy features, not BODMAS ransomware --"
        " same documented gap as `docs/baseline_results.md`. Validates the tuning"
        " pipeline end-to-end on a real label and real reconstructed features.",
        "",
        f"- `scale_pos_weight` (from this run's actual training split): "
        f"{result['scale_pos_weight']:.4f}",
        f"- Default-params validation ROC-AUC: {result['default_val_auc']:.4f}",
        f"- Optuna search: {result['search_n_trials']} trials, best CV ROC-AUC "
        f"{result['search_best_cv_auc']:.4f}",
        f"- Best params: `{result['best_params']}`",
        f"- Chosen iteration count (early stopping): " f"{result['final_model_best_iteration']}",
        f"- **Tuned validation ROC-AUC: {result['tuned_val_auc']:.4f}**",
        f"- **Tuned test ROC-AUC: {result['tuned_test_auc']:.4f}**",
        "",
        "## Comparison against the Chunk 3.3 baseline",
        "",
        "Validation criterion (roadmap Chunk 4.1): tuned validation ROC-AUC must"
        " beat the logistic-regression baseline (`docs/baseline_results.md`,"
        f" ROC-AUC 0.8595 on this same EMBER-proxy validation set) by a recorded"
        f" margin. Margin achieved: {result['tuned_val_auc'] - 0.8595:+.4f}.",
        "",
        "## Feature importance",
        "",
        "### Gain (native, top 10)",
        "",
        "| Feature | Gain |",
        "| --- | --- |",
    ]
    for name, value in gain_sorted[:10]:
        lines.append(f"| `{name}` | {value:.2f} |")

    lines += [
        "",
        "### Permutation importance on validation (top 10, mean ROC-AUC drop)",
        "",
        "| Feature | Mean importance |",
        "| --- | --- |",
    ]
    for name, value in perm_sorted[:10]:
        lines.append(f"| `{name}` | {value:.4f} |")

    lines += [
        "",
        "## Comparison against EDA expectations",
        "",
        "`docs/eda_report.md` ranked `max_section_entropy`, `timedatestamp` and"
        " `mean_section_entropy` highest by mutual information on this same"
        " EMBER-proxy population, and the Chunk 3.3 decision tree's first two"
        " splits were `max_section_entropy` then `imported_function_count`."
        " The top gain/permutation features above should be read against that"
        " expectation, not blindly -- large agreement is a consistency check"
        " passing, not large disagreement being wrong by definition.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    from sklearn.model_selection import train_test_split

    from training.data.eda import sample_ember_records
    from training.data.ember_feature_proxy import to_feature_frame
    from voxa.core.preprocess import Preprocessor

    raw = sample_ember_records()
    frame = to_feature_frame(raw)

    train_val, test = train_test_split(
        frame, test_size=0.15, stratify=frame["label"], random_state=SEED
    )
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, stratify=train_val["label"], random_state=SEED
    )

    pre = Preprocessor().fit(train)
    X_train, X_val, X_test = pre.transform(train), pre.transform(val), pre.transform(test)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    y_test = test["label"].to_numpy()

    result = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=50, seed=SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_model(result["model"], MODELS_DIR / "xgboost_v1.json")

    report_path = REPO_ROOT / "docs" / "xgboost_results.md"
    write_report(result, report_path)

    log_to_mlflow(result, split_scenario_tag="random-ember-proxy", seed=SEED)

    print(f"Default val AUC: {result['default_val_auc']:.4f}")
    print(f"Tuned val AUC: {result['tuned_val_auc']:.4f}")
    print(f"Tuned test AUC: {result['tuned_test_auc']:.4f}")
    print(f"Report: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
