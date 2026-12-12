"""Selects and tunes the ensemble combiner. Roadmap Chunk 5.1.

Reuses Chunk 4.3's exact loading/splitting/calibration machinery
(`training.evaluation.run_evaluation`) so the val/test probabilities here are
identical to the ones `docs/model_evaluation.md` reports for the individual
models -- no re-split, no re-calibration surface drift.

**Stacking deviation, stated plainly**: the roadmap's task 1 asks for the
stacking meta-model to train on "out-of-fold probabilities from Chunk 3.1's
CV folds". Chunk 3.1's 5-fold CV is built against BODMAS's real metadata, not
the EMBER-proxy data XGBoost/TabNet were actually trained on (the same
carried BODMAS-raw-binaries gap as every Phase 3/4 chunk) -- and even if it
were wired to this data, repeating Chunk 4.2's ~1-2 hour TabNet tuning run 5
more times per CV fold is not a reasonable cost for this proxy-validation
pipeline. The stacking meta-model here is instead fit on the validation
split's calibrated probabilities (both base models were fit on train only, so
validation is still legitimately held-out for them) -- a standard, simpler
stacking setup, just not literally cross-validated out-of-fold. Flagged here
and in the generated report, not hidden.

**Scope**: same carried EMBER-proxy-not-BODMAS-ransomware gap as every
Chunk 4.x module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.evaluation.evaluate import evaluate_at_threshold, tune_threshold_for_max_fpr
from training.evaluation.run_evaluation import (
    calibrate_and_evaluate,
    load_split,
    load_tabnet_model,
    load_xgboost_model,
)
from voxa.core.ensemble import DISAGREEMENT_THRESHOLD, EnsembleConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
WEIGHT_GRID = tuple(round(w, 2) for w in np.arange(0.0, 1.01, 0.05))


def average_proba(proba_xgb: np.ndarray, proba_tabnet: np.ndarray) -> np.ndarray:
    return (proba_xgb + proba_tabnet) / 2.0


def weighted_proba(proba_xgb: np.ndarray, proba_tabnet: np.ndarray, weight: float) -> np.ndarray:
    return weight * proba_xgb + (1.0 - weight) * proba_tabnet


def tune_weight(proba_xgb_val: np.ndarray, proba_tabnet_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Task 1/2: grid search over WEIGHT_GRID, select on validation ROC-AUC."""
    best_weight, best_auc = 0.5, -1.0
    for weight in WEIGHT_GRID:
        combined = weighted_proba(proba_xgb_val, proba_tabnet_val, weight)
        auc = roc_auc_score(y_val, combined)
        if auc > best_auc:
            best_weight, best_auc = weight, auc
    return {"weight": best_weight, "val_auc": best_auc}


def fit_stacking_meta_model(
    proba_xgb_val: np.ndarray, proba_tabnet_val: np.ndarray, y_val: np.ndarray
) -> LogisticRegression:
    X_meta = np.column_stack([proba_xgb_val, proba_tabnet_val])
    meta_model = LogisticRegression()
    meta_model.fit(X_meta, y_val)
    return meta_model


def stacking_proba(
    meta_model: LogisticRegression, proba_xgb: np.ndarray, proba_tabnet: np.ndarray
) -> np.ndarray:
    X_meta = np.column_stack([proba_xgb, proba_tabnet])
    return np.asarray(meta_model.predict_proba(X_meta)[:, 1])


def compare_strategies(
    proba_xgb_val: np.ndarray, proba_tabnet_val: np.ndarray, y_val: np.ndarray
) -> dict:
    """Task 2: compare all three strategies on validation; select on ROC-AUC
    with false-negative rate as the tie-breaker (a missed ransomware sample
    costs more than a false alarm)."""
    weight_result = tune_weight(proba_xgb_val, proba_tabnet_val, y_val)
    meta_model = fit_stacking_meta_model(proba_xgb_val, proba_tabnet_val, y_val)

    candidates = {
        "average": average_proba(proba_xgb_val, proba_tabnet_val),
        "weighted": weighted_proba(proba_xgb_val, proba_tabnet_val, weight_result["weight"]),
        "stacking": stacking_proba(meta_model, proba_xgb_val, proba_tabnet_val),
    }

    results = {}
    for name, proba in candidates.items():
        y_pred = (proba >= 0.5).astype(int)
        fn = int(((y_val == 1) & (y_pred == 0)).sum())
        tp = int(((y_val == 1) & (y_pred == 1)).sum())
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        results[name] = {"val_auc": float(roc_auc_score(y_val, proba)), "val_fnr": fnr}

    best_name = max(results, key=lambda n: (results[n]["val_auc"], -results[n]["val_fnr"]))
    return {
        "results": results,
        "best_strategy": best_name,
        "weight_result": weight_result,
        "meta_model": meta_model,
    }


def build_config(
    strategy_comparison: dict,
    threshold: float,
    xgb_calibration_method: str,
    tabnet_calibration_method: str,
) -> EnsembleConfig:
    strategy = strategy_comparison["best_strategy"]
    xgboost_weight = None
    stacking_coef = None
    stacking_intercept = None
    if strategy == "weighted":
        xgboost_weight = strategy_comparison["weight_result"]["weight"]
    elif strategy == "stacking":
        meta_model = strategy_comparison["meta_model"]
        coef = meta_model.coef_[0]
        stacking_coef = (float(coef[0]), float(coef[1]))
        stacking_intercept = float(meta_model.intercept_[0])

    return EnsembleConfig(
        strategy=strategy,
        threshold=threshold,
        xgboost_weight=xgboost_weight,
        stacking_coef=stacking_coef,
        stacking_intercept=stacking_intercept,
        component_versions={
            "xgboost": "xgboost_v1",
            "tabnet": "tabnet_v1",
            "xgboost_calibration": xgb_calibration_method,
            "tabnet_calibration": tabnet_calibration_method,
        },
    )


def combine_with_strategy(
    strategy: str,
    proba_xgb: np.ndarray,
    proba_tabnet: np.ndarray,
    weight_result: dict,
    meta_model: LogisticRegression,
) -> np.ndarray:
    if strategy == "average":
        return average_proba(proba_xgb, proba_tabnet)
    if strategy == "weighted":
        return weighted_proba(proba_xgb, proba_tabnet, weight_result["weight"])
    return stacking_proba(meta_model, proba_xgb, proba_tabnet)


def disagreement_summary(
    proba_xgb: np.ndarray, proba_tabnet: np.ndarray, threshold: float = DISAGREEMENT_THRESHOLD
) -> dict:
    """Task 4: surfaced in the report, not hidden behind the combined number."""
    flags = np.abs(proba_xgb - proba_tabnet) > threshold
    return {
        "n_disagreements": int(flags.sum()),
        "n_total": int(len(flags)),
        "disagreement_rate": float(flags.mean()) if len(flags) else 0.0,
        "threshold": threshold,
    }


def write_report(
    strategy_comparison: dict,
    config: EnsembleConfig,
    threshold_info: dict,
    disagreement: dict,
    comparison_table: dict,
    report_path: Path,
) -> None:
    lines = [
        "# Ensemble results",
        "",
        "Per roadmap Chunk 5.1. Generated by `python -m training.models.train_ensemble`.",
        "",
        "**Scope.** EMBER malicious/benign proxy features, not BODMAS ransomware --"
        " same documented gap as `docs/xgboost_results.md`, `docs/tabnet_training.md`"
        " and `docs/model_evaluation.md`.",
        "",
        "**Stacking deviation, stated plainly**: the stacking meta-model is fit on"
        " the validation split's calibrated probabilities, not true cross-validated"
        " out-of-fold predictions from Chunk 3.1's CV folds -- see this module's"
        " docstring for why. Both base models were fit on train only, so"
        " validation is still legitimately held-out for them.",
        "",
        "## Strategy comparison (task 2, validation split)",
        "",
        "| Strategy | Validation ROC-AUC | Validation FNR |",
        "| --- | --- | --- |",
    ]
    for name, result in strategy_comparison["results"].items():
        marker = " **(selected)**" if name == strategy_comparison["best_strategy"] else ""
        lines.append(f"| `{name}`{marker} | {result['val_auc']:.4f} | {result['val_fnr']:.4f} |")

    lines += [
        "",
        f"Selected strategy: **{config.strategy}**"
        f" (ROC-AUC primary, false-negative rate as tie-breaker).",
    ]
    if config.strategy == "weighted":
        lines.append(f"Tuned weight (XGBoost side): {config.xgboost_weight:.2f}")
    elif config.strategy == "stacking" and config.stacking_coef is not None:
        coef_xgb, coef_tabnet = config.stacking_coef
        lines.append(
            f"Stacking coefficients: xgboost={coef_xgb:.4f},"
            f" tabnet={coef_tabnet:.4f}, intercept={config.stacking_intercept:.4f}"
        )

    lines += [
        "",
        "## Ensemble threshold (task 3)",
        "",
        f"Tuned on validation for max FPR {threshold_info['target_fpr']}: "
        f"threshold={threshold_info['threshold']:.4f}, "
        f"val FPR={threshold_info['val_fpr']:.4f}, "
        f"val TPR={threshold_info['val_tpr']:.4f}, "
        f"target met: {threshold_info['target_met']}.",
        "",
        "## Model disagreement (task 4, test split)",
        "",
        f"{disagreement['n_disagreements']}/{disagreement['n_total']} test rows"
        f" ({disagreement['disagreement_rate']:.4f}) have |XGBoost proba - TabNet proba|"
        f" > {disagreement['threshold']} -- surfaced here rather than hidden behind the"
        " combined ensemble number. A per-scan 'models disagree' flag"
        " (`voxa.core.ensemble.is_disagreement`) is available to the UI for exactly"
        " this reason.",
        "",
        "## XGBoost vs TabNet vs Ensemble (task 6, test split, each model's own tuned threshold)",
        "",
        "| Metric | XGBoost | TabNet | Ensemble |",
        "| --- | --- | --- | --- |",
    ]
    metric_keys = ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate")
    for key in metric_keys:
        row = " | ".join(
            f"{comparison_table[name][key]:.4f}" for name in ("xgboost", "tabnet", "ensemble")
        )
        lines.append(f"| `{key}` | {row} |")

    ensemble_auc = comparison_table["ensemble"]["roc_auc"]
    best_single_auc = max(
        comparison_table["xgboost"]["roc_auc"], comparison_table["tabnet"]["roc_auc"]
    )
    verdict = (
        "beats the better single model"
        if ensemble_auc > best_single_auc
        else "does NOT beat the better single model"
    )
    lines += [
        "",
        f"**Result: the ensemble {verdict}** on test ROC-AUC"
        f" ({ensemble_auc:.4f} vs best single-model {best_single_auc:.4f})."
        " Reported as-is per the roadmap's own validation criterion: an accurate"
        " negative result is a legitimate and defensible finding here, not a failure"
        " to hide.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = load_split()

    xgb_model = load_xgboost_model()
    tabnet_model = load_tabnet_model()

    xgb_result = calibrate_and_evaluate("xgboost", xgb_model, data)
    tabnet_result = calibrate_and_evaluate("tabnet", tabnet_model, data)

    proba_xgb_val = xgb_result["calibrated_model"].predict_proba(data["X_val"])[:, 1]
    proba_tabnet_val = tabnet_result["calibrated_model"].predict_proba(data["X_val"])[:, 1]
    proba_xgb_test = xgb_result["calibrated_model"].predict_proba(data["X_test"])[:, 1]
    proba_tabnet_test = tabnet_result["calibrated_model"].predict_proba(data["X_test"])[:, 1]

    strategy_comparison = compare_strategies(proba_xgb_val, proba_tabnet_val, data["y_val"])

    ensemble_proba_val = combine_with_strategy(
        strategy_comparison["best_strategy"],
        proba_xgb_val,
        proba_tabnet_val,
        strategy_comparison["weight_result"],
        strategy_comparison["meta_model"],
    )
    threshold_info = tune_threshold_for_max_fpr(data["y_val"], ensemble_proba_val)

    config = build_config(
        strategy_comparison,
        threshold_info["threshold"],
        xgb_result["best_calibration_method"],
        tabnet_result["best_calibration_method"],
    )
    config.save(MODELS_DIR / "ensemble_v1.json")

    ensemble_proba_test = combine_with_strategy(
        strategy_comparison["best_strategy"],
        proba_xgb_test,
        proba_tabnet_test,
        strategy_comparison["weight_result"],
        strategy_comparison["meta_model"],
    )
    disagreement = disagreement_summary(proba_xgb_test, proba_tabnet_test)

    comparison_table = {
        "xgboost": evaluate_at_threshold(
            data["y_test"], proba_xgb_test, xgb_result["evaluation"]["threshold_info"]["threshold"]
        ),
        "tabnet": evaluate_at_threshold(
            data["y_test"],
            proba_tabnet_test,
            tabnet_result["evaluation"]["threshold_info"]["threshold"],
        ),
        "ensemble": evaluate_at_threshold(data["y_test"], ensemble_proba_test, config.threshold),
    }

    report_path = REPO_ROOT / "docs" / "ensemble_results.md"
    write_report(
        strategy_comparison, config, threshold_info, disagreement, comparison_table, report_path
    )

    print(f"Selected strategy: {config.strategy}")
    print(f"Ensemble test ROC-AUC: {comparison_table['ensemble']['roc_auc']:.4f}")
    print(f"XGBoost test ROC-AUC: {comparison_table['xgboost']['roc_auc']:.4f}")
    print(f"TabNet test ROC-AUC: {comparison_table['tabnet']['roc_auc']:.4f}")
    print(f"Report: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
