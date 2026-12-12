"""Metrics and threshold selection for fix-plan Phase 3.

Separate from `training/models/baseline.py::evaluate`, which this extends rather than
replaces. That function already returns accuracy, precision, recall, F1, ROC-AUC, FPR,
FNR and the confusion counts; the fix plan additionally requires **PR-AUC** and **mean
detection time per vector**, and PR-AUC is not optional on this data: at a 1.57%
positive rate, ROC-AUC is dominated by the 98.4% of rows that are benign and can look
excellent while precision is poor. Average precision is the metric that notices.

Thresholds are reported at three operating points, all of them chosen on validation and
applied once to test:

  - **0.5** — the naive default, reported because every paper quotes it.
  - **FPR 0.1%** and **FPR 1%** — the operating points a deployment would actually use.
    `docs/charter.md` caps FPR at 2%; 0.1% and 1% are stricter, and on 335,293 benign
    rows even 1% is 3,353 false alarms, which is the number that makes the trade-off
    concrete.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

#: Target false-positive rates for validation-tuned thresholds, per the fix plan.
TARGET_FPRS: tuple[float, ...] = (0.001, 0.01)

#: The naive threshold, reported alongside the tuned ones rather than instead of them.
DEFAULT_THRESHOLD = 0.5


def metric_set(
    y_true: np.ndarray, proba: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Every metric the fix plan asks for, at one threshold.

    `roc_auc` and `pr_auc` are threshold-independent and are returned anyway, so one row
    of a results table is self-contained. They are `None` when the partition holds a
    single class -- which happens, and reporting 0.0 or 0.5 there would be inventing a
    number.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    both_classes = len(np.unique(y_true)) > 1

    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positives": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, proba)) if both_classes else None,
        "brier": float(brier_score_loss(y_true, proba)) if both_classes else None,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def tune_threshold_for_fpr(
    y_val: np.ndarray, proba_val: np.ndarray, target_fpr: float
) -> dict[str, Any]:
    """Highest-recall validation threshold whose validation FPR does not exceed
    `target_fpr`.

    Differs from `training/evaluation/evaluate.py::tune_threshold_for_max_fpr` in what it
    does when the target is unreachable. That function falls back to the lowest-FPR point
    and sets `target_met = False`; this one does the same but also returns the FPR it
    actually achieved, because "we asked for 0.1% and the best available was 0.8%" and
    "we achieved 0.1%" must not look alike in a results table.

    `roc_curve` always includes a threshold above every score (FPR 0, TPR 0), so an
    eligible point always exists and the returned threshold never flags anything in the
    worst case -- a useless but honest operating point, not an error.
    """
    y_val = np.asarray(y_val).astype(int)
    proba_val = np.asarray(proba_val, dtype=float)
    if len(np.unique(y_val)) < 2:
        return {
            "threshold": float("inf"),
            "target_fpr": float(target_fpr),
            "target_met": False,
            "val_fpr": 0.0,
            "val_tpr": 0.0,
            "reason": "validation half holds a single class; no ROC curve exists",
        }

    fpr, tpr, thresholds = roc_curve(y_val, proba_val)
    eligible = fpr <= target_fpr
    if eligible.any():
        index = int(np.argmax(np.where(eligible, tpr, -1.0)))
        met = True
    else:  # pragma: no cover - roc_curve always yields an FPR-0 point
        index = int(np.argmin(fpr))
        met = False
    return {
        "threshold": float(thresholds[index]),
        "target_fpr": float(target_fpr),
        "target_met": bool(met),
        "val_fpr": float(fpr[index]),
        "val_tpr": float(tpr[index]),
    }


def evaluate_at_operating_points(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    y_test: np.ndarray,
    proba_test: np.ndarray,
    target_fprs: Sequence[float] = TARGET_FPRS,
) -> dict[str, Any]:
    """Thresholds tuned on validation, then applied **once** to test.

    The validation scores passed here must come from the half reserved for tuning
    (`val_b`), never from the half the calibrators were fitted on, and never from test.
    Keeping that straight is the caller's job; this function cannot check it, so the
    returned dict records which threshold came from where.
    """
    out: dict[str, Any] = {
        "default": {
            "source": "fixed at 0.5, not tuned",
            "test": metric_set(y_test, proba_test, DEFAULT_THRESHOLD),
        }
    }
    for target in target_fprs:
        tuned = tune_threshold_for_fpr(y_val, proba_val, target)
        out[f"fpr_{target:g}"] = {
            "source": f"tuned on the validation tuning half for FPR <= {target:g}",
            "tuning": tuned,
            "test": metric_set(y_test, proba_test, tuned["threshold"]),
        }
    return out


def mean_prediction_time_ms(
    predict: Callable[[np.ndarray], Any], X: np.ndarray, repeats: int = 3
) -> dict[str, float]:
    """Mean wall-clock prediction time **per feature vector**, in milliseconds.

    Batched, and the fix plan asks for time per vector, so this is a throughput figure
    divided by the batch -- explicitly *not* comparable to the single-file scan latency in
    `docs/limitations.md` §7, which is dominated by PE parsing and entropy over section
    bytes. Recorded as a separate field name for that reason: `per_vector_ms` alongside
    `batch_ms`, so the two can never be quoted as the same measurement.

    The minimum across repeats is reported rather than the mean: a slower run measures
    the machine's other work, not the model.
    """
    timings = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        predict(X)
        timings.append((time.perf_counter() - start) * 1000.0)
    batch_ms = float(min(timings))
    return {
        "batch_ms": batch_ms,
        "per_vector_ms": batch_ms / len(X) if len(X) else float("nan"),
        "vectors": int(len(X)),
        "repeats": int(max(1, repeats)),
    }


def summarise_across_seeds(values: Sequence[float]) -> dict[str, float | int | None]:
    """Mean +/- SD over seeds, as the fix plan requires for the random and family splits.

    The **sample** standard deviation (ddof=1), because five seeds are a sample of the
    seed distribution, not its population; with n=5 the difference is not negligible.
    A single value yields `sd = None` rather than 0.0, since one measurement has no
    spread and reporting 0.0 would claim perfect reproducibility.
    """
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"mean": None, "sd": None, "n": 0, "min": None, "max": None}
    return {
        "mean": float(np.mean(clean)),
        "sd": float(np.std(clean, ddof=1)) if len(clean) > 1 else None,
        "n": len(clean),
        "min": float(min(clean)),
        "max": float(max(clean)),
    }
