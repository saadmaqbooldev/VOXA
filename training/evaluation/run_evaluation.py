"""Orchestrates roadmap Chunk 4.3 end-to-end: calibration, test-set
evaluation, error analysis, and one improvement iteration, for both the
Chunk 4.1 XGBoost model and the Chunk 4.2 TabNet model. Writes
`docs/model_evaluation.md`.

Reuses the exact same EMBER-proxy data-loading and 70/15/15 split (same seed)
as `training/models/train_xgboost.py` and `training/models/train_tabnet.py`,
so the val/test rows here are identical to the ones those models were
tuned/early-stopped against -- no re-split, no new leakage surface.

**Scope**: same carried EMBER-proxy-not-BODMAS-ransomware gap as every
module this one imports; see their docstrings. Not repeated per-section here.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.model_selection import train_test_split

from training.data.eda import sample_ember_records
from training.data.ember_feature_proxy import to_feature_frame
from training.evaluation.calibrate import compare_on_validation, select_best_method
from training.evaluation.error_analysis import (
    build_error_meta,
    find_weakest_segment,
    label_errors,
    segment_mask,
)
from training.evaluation.evaluate import evaluate_model
from training.models.train_xgboost import compute_scale_pos_weight
from training.models.train_xgboost import train_final_model as retrain_xgboost
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.preprocess import Preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
SEED = 42


class _XGBBoosterWrapper:
    """Chunk 4.1 serializes only the XGBoost *booster* (portable JSON), not
    the sklearn XGBClassifier wrapper. This gives the loaded booster a
    predict_proba(X) -> (n, 2) interface so it's interchangeable with
    XGBClassifier/TabNetClassifier for calibrate.py/evaluate.py, without
    duplicating the training-time fit machinery here."""

    def __init__(self, booster: xgb.Booster):
        self._booster = booster
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # The saved booster has feature_names embedded (train_xgboost.py's
        # compute_feature_importance sets them before save_model), so a
        # plain DMatrix(X) without matching names is rejected at predict
        # time -- pass them explicitly.
        proba_pos = self._booster.predict(xgb.DMatrix(X, feature_names=list(FEATURE_NAMES)))
        return np.column_stack([1 - proba_pos, proba_pos])


def load_xgboost_model() -> _XGBBoosterWrapper:
    booster = xgb.Booster()
    booster.load_model(str(MODELS_DIR / "xgboost_v1.json"))
    return _XGBBoosterWrapper(booster)


def load_tabnet_model() -> TabNetClassifier:
    model = TabNetClassifier()
    model.load_model(str(MODELS_DIR / "tabnet_v1.zip"))
    return model


def load_split(seed: int = SEED):
    """Identical split logic/seed to train_xgboost.main()/train_tabnet.main(),
    but split on the raw (named-field) frame first so error-analysis grouping
    columns (avclass, number_of_sections, ...) stay row-aligned with the
    numeric feature frame derived from the same subset."""
    raw = sample_ember_records()

    raw_train_val, raw_test = train_test_split(
        raw, test_size=0.15, stratify=raw["label"], random_state=seed
    )
    raw_train, raw_val = train_test_split(
        raw_train_val, test_size=0.15 / 0.85, stratify=raw_train_val["label"], random_state=seed
    )

    train = to_feature_frame(raw_train)
    val = to_feature_frame(raw_val)
    test = to_feature_frame(raw_test)

    pre = Preprocessor().fit(train)
    X_train, X_val, X_test = pre.transform(train), pre.transform(val), pre.transform(test)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    y_test = test["label"].to_numpy()

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "raw_train": raw_train,
        "raw_val": raw_val,
        "raw_test": raw_test,
    }


def calibrate_and_evaluate(name: str, model, data: dict, max_fpr: float = 0.02) -> dict:
    comparison = compare_on_validation(model, data["X_val"], data["y_val"])
    best_method = select_best_method(comparison)
    calibrated_model = comparison[best_method]["model"]

    evaluation = evaluate_model(
        name,
        calibrated_model,
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
        max_fpr,
    )
    return {
        "calibration_comparison": comparison,
        "best_calibration_method": best_method,
        "evaluation": evaluation,
        "calibrated_model": calibrated_model,
    }


def run_error_analysis(name: str, model, data: dict) -> dict:
    meta_test = build_error_meta(data["raw_test"])
    proba_test = model.predict_proba(data["X_test"])[:, 1]
    y_pred = (proba_test >= 0.5).astype(int)
    error_type = label_errors(data["y_test"], y_pred)

    weakest = find_weakest_segment(meta_test, error_type)
    return {
        "name": name,
        "weakest_segment": weakest,
        "meta_test": meta_test,
        "error_type": error_type,
    }


def run_xgboost_second_iteration(
    data: dict, weakest_segment: dict, best_params: dict, extra_weight: float = 3.0
) -> dict:
    """Task 6: retrain XGBoost's Chunk 4.1 architecture (`best_params`, the
    tuned hyperparameters `docs/xgboost_results.md` recorded) with extra
    sample weight on the training rows matching the weakest test-set segment
    error analysis flagged, and report whether test performance changed.
    Iteration 1's model is untouched by this -- both stay documented
    (roadmap: "keep the losing variant documented, not deleted")."""
    meta_train = build_error_meta(data["raw_train"])
    dimension = weakest_segment["dimension"]
    value = weakest_segment["value"]
    mask = segment_mask(meta_train, dimension, value)
    sample_weight = np.where(mask, extra_weight, 1.0)

    scale_pos_weight = compute_scale_pos_weight(data["y_train"])

    model_v2 = retrain_xgboost(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        best_params,
        scale_pos_weight,
        sample_weight=sample_weight,
    )
    evaluation_v2 = evaluate_model(
        "xgboost_iteration2", model_v2, data["X_val"], data["y_val"], data["X_test"], data["y_test"]
    )
    return {
        "dimension": dimension,
        "value": value,
        "extra_weight": extra_weight,
        "n_reweighted_train_rows": int(mask.sum()),
        "model": model_v2,
        "evaluation": evaluation_v2,
    }


def parse_xgboost_best_params(report_path: Path) -> dict:
    """`docs/xgboost_results.md`'s "Best params: `{...}`" line is a literal
    Python dict repr -- parsed back with ast.literal_eval rather than
    hand-rolled string splitting."""
    text = report_path.read_text(encoding="utf-8")
    match = re.search(r"Best params: `(\{.*\})`", text)
    if not match:
        raise ValueError(f"Could not find 'Best params:' line in {report_path}")
    return dict(ast.literal_eval(match.group(1)))


def _metrics_table(metrics: dict) -> list[str]:
    keys = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
        "prediction_latency_ms_per_sample",
    )
    lines = ["| Metric | Value |", "| --- | --- |"]
    for key in keys:
        if key in metrics and metrics[key] is not None:
            lines.append(f"| `{key}` | {metrics[key]:.4f} |")
    lines.append(
        f"| `tp/tn/fp/fn` | {metrics['tp']}/{metrics['tn']}/{metrics['fp']}/{metrics['fn']} |"
    )
    return lines


def write_report(
    xgb_result: dict,
    tabnet_result: dict,
    xgb_errors: dict,
    tabnet_errors: dict,
    iteration2: dict,
    report_path: Path,
) -> None:
    lines = [
        "# Model evaluation",
        "",
        "Per roadmap Chunk 4.3. Generated by" " `python -m training.evaluation.run_evaluation`.",
        "",
        "**Scope.** EMBER malicious/benign proxy features, not BODMAS"
        " ransomware -- same documented gap as `docs/xgboost_results.md` and"
        " `docs/tabnet_training.md`. Only the random 70/15/15 split scenario"
        " is evaluated here (see this module's docstring for why"
        " family-disjoint/temporal evaluation isn't meaningful yet).",
        "",
        "## Calibration (task 1, validation split only)",
        "",
    ]

    for name, result in (("XGBoost", xgb_result), ("TabNet", tabnet_result)):
        comparison = result["calibration_comparison"]
        lines += [
            f"### {name}",
            "",
            f"- Uncalibrated validation Brier score: {comparison['uncalibrated']['brier']:.4f}",
            f"- Sigmoid (Platt) validation Brier score: {comparison['sigmoid']['brier']:.4f}",
            f"- Isotonic validation Brier score: {comparison['isotonic']['brier']:.4f}",
            f"- **Selected method: {result['best_calibration_method']}**"
            " (lower validation Brier score wins)",
            "",
        ]

    lines += ["## Test-set evaluation (tasks 2-3, computed once per model)", ""]
    for name, result in (("XGBoost", xgb_result), ("TabNet", tabnet_result)):
        evaluation = result["evaluation"]
        threshold_info = evaluation["threshold_info"]
        lines += [
            f"### {name} (calibrated: {result['best_calibration_method']})",
            "",
            f"Threshold tuned on validation for max FPR {threshold_info['target_fpr']}: "
            f"threshold={threshold_info['threshold']:.4f}, "
            f"val FPR={threshold_info['val_fpr']:.4f}, "
            f"val TPR={threshold_info['val_tpr']:.4f}, "
            f"target met: {threshold_info['target_met']}.",
            "",
            "**At default threshold 0.5:**",
            "",
            *_metrics_table(evaluation["test_metrics_default_threshold"]),
            "",
            "**At tuned threshold:**",
            "",
            *_metrics_table(evaluation["test_metrics_tuned_threshold"]),
            "",
        ]

    lines += ["## Error analysis (tasks 4-5)", ""]
    for name, errors in (("XGBoost", xgb_errors), ("TabNet", tabnet_errors)):
        weakest = errors["weakest_segment"]
        lines += [f"### {name}", ""]
        if weakest is None:
            lines.append(
                "No grouping had a segment with at least 10 test samples and a"
                " nonzero error rate -- errors are too sparse or too evenly"
                " spread to isolate a weakest segment on this proxy dataset."
            )
        else:
            lines += [
                f"Weakest segment: `{weakest['dimension']} = {weakest['value']}`,"
                f" error rate {weakest['error_rate']:.4f}"
                f" ({weakest['n_errors']}/{weakest['n']} test rows).",
                "",
                "Full table for that dimension:",
                "",
                "| Group | n | n_errors | error_rate |",
                "| --- | --- | --- | --- |",
            ]
            for idx, row in weakest["table"].iterrows():
                n, n_errors, rate = int(row["n"]), int(row["n_errors"]), row["error_rate"]
                lines.append(f"| `{idx}` | {n} | {n_errors} | {rate:.4f} |")
        lines.append("")

    lines += [
        "## Improvement iteration (task 6)",
        "",
        "XGBoost was chosen for the second iteration (higher baseline"
        " accuracy makes the effect of a targeted reweighting easier to"
        " read). The training rows matching iteration 1's weakest XGBoost"
        " test segment were upweighted "
        f"{iteration2['extra_weight']}x ({iteration2['n_reweighted_train_rows']}"
        " training rows matched) and the Chunk 4.1 architecture was"
        " retrained from scratch with that sample weight, keeping the same"
        " tuned hyperparameters.",
        "",
        "| | Iteration 1 (tuned, no reweighting) | Iteration 2 (reweighted) |",
        "| --- | --- | --- |",
    ]
    v1_metrics = xgb_result["evaluation"]["test_metrics_tuned_threshold"]
    v2_metrics = iteration2["evaluation"]["test_metrics_tuned_threshold"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        v1 = v1_metrics.get(key)
        v2 = v2_metrics.get(key)
        if v1 is not None and v2 is not None:
            lines.append(f"| `{key}` | {v1:.4f} | {v2:.4f} |")

    delta_auc = (v2_metrics.get("roc_auc") or 0) - (v1_metrics.get("roc_auc") or 0)
    verdict = "helped" if delta_auc > 0 else ("no change" if delta_auc == 0 else "did not help")
    lines += [
        "",
        f"**Result: reweighting {verdict}** (test ROC-AUC change: {delta_auc:+.4f})."
        " Both iterations are kept -- iteration 1's model"
        " (`models/xgboost_v1.json`) is what Phase 5's ensemble uses; iteration"
        " 2 is a documented experiment, not a replacement, per the roadmap's"
        ' own instruction to "keep the losing variant documented, not'
        ' deleted" (this applies whether or not iteration 2 actually won).',
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data = load_split()

    xgb_model = load_xgboost_model()
    tabnet_model = load_tabnet_model()

    xgb_result = calibrate_and_evaluate("xgboost", xgb_model, data)
    tabnet_result = calibrate_and_evaluate("tabnet", tabnet_model, data)

    xgb_errors = run_error_analysis("xgboost", xgb_result["calibrated_model"], data)
    tabnet_errors = run_error_analysis("tabnet", tabnet_result["calibrated_model"], data)

    best_params = parse_xgboost_best_params(REPO_ROOT / "docs" / "xgboost_results.md")
    weakest = xgb_errors["weakest_segment"]
    if weakest is not None:
        iteration2 = run_xgboost_second_iteration(data, weakest, best_params)
    else:
        # No weakest segment to target -- iteration 2 upweights nothing
        # (extra_weight applied to an empty mask), which is a legitimate,
        # documented "no meaningful segment found" outcome rather than a
        # crash.
        iteration2 = run_xgboost_second_iteration(
            data, {"dimension": "section_count", "value": -1}, best_params
        )

    report_path = REPO_ROOT / "docs" / "model_evaluation.md"
    write_report(xgb_result, tabnet_result, xgb_errors, tabnet_errors, iteration2, report_path)

    print(f"XGBoost calibration: {xgb_result['best_calibration_method']}")
    print(f"TabNet calibration: {tabnet_result['best_calibration_method']}")
    print(f"XGBoost weakest segment: {xgb_errors['weakest_segment']}")
    print(f"Report: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
