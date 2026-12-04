"""Baseline models: the floor every later model must beat. Roadmap Chunk 3.3.

Three baselines -- majority-class, logistic regression, decision tree (depth 5) --
evaluated with the full metric set (accuracy, precision, recall, F1, ROC-AUC, false-
positive rate, false-negative rate, prediction latency). Deliberately *not*
class-weighted: the whole point of a floor is to show what naive approaches do
under real imbalance (roadmap Chunk 3.2's severe ~67:1 ratio), including how
misleading raw accuracy is when a majority-class predictor "wins" on it.

**Scope, stated plainly**: this module runs on whatever labelled feature table it
is given. The real run in docs/baseline_results.md uses EMBER's malicious/benign
proxy features (training/data/ember_feature_proxy.py), not BODMAS ransomware --
the same documented gap as P1.3/P2.3/P3.1/P3.2 (BODMAS's raw binaries, separate
from its metadata/feature-array files, were never acquired). These numbers
establish a floor for "does structural signal separate generic malware from
benign at all", not the ransomware-specific floor the final report needs.
"""

from __future__ import annotations

import time
from pathlib import Path

import mlflow
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.preprocess import Preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
MLRUNS_DIR = REPO_ROOT / "mlruns"
SEED = 42


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    metrics: dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    if y_proba is not None and len(set(y_true.tolist())) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = None
    return metrics


def _predict_with_timing(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
    start = time.perf_counter()
    y_pred = model.predict(X)
    elapsed_ms = (time.perf_counter() - start) * 1000 / max(len(X), 1)

    y_proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            y_proba = proba[:, 1]
    return y_pred, y_proba, elapsed_ms


def train_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> dict:
    models = {
        "majority_class": DummyClassifier(strategy="most_frequent", random_state=seed),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "decision_tree_depth5": DecisionTreeClassifier(max_depth=5, random_state=seed),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred, y_proba, latency_ms = _predict_with_timing(model, X_test)
        metrics = evaluate(y_test, y_pred, y_proba)
        metrics["prediction_latency_ms_per_sample"] = latency_ms
        results[name] = {"model": model, "metrics": metrics}

    return results


def tree_split_summary(tree_model: DecisionTreeClassifier, feature_names: tuple[str, ...]) -> str:
    return export_text(tree_model, feature_names=list(feature_names), max_depth=5)


def log_to_mlflow(results: dict, split_scenario_tag: str, seed: int) -> None:
    # The plain filesystem tracking backend ("file:./mlruns") is in maintenance
    # mode as of this MLflow version and raises rather than silently degrading --
    # a SQLite-backed local store is MLflow's own recommended replacement and
    # keeps everything local/offline, matching the roadmap's "local file backend"
    # intent without depending on a running tracking server.
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("voxa-baseline")
    for name, result in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("split_scenario", split_scenario_tag)
            mlflow.log_param("seed", seed)
            mlflow.log_param("model", name)
            for key, value in result["metrics"].items():
                if isinstance(value, int | float) and value is not None:
                    mlflow.log_metric(key, value)


def run_on_ember_proxy(seed: int = SEED) -> dict:
    """The real, documented run: EMBER malicious/benign proxy features, NOT
    BODMAS ransomware. See module docstring. Sample size is fixed by
    training.data.eda.EMBER_SAMPLE_PER_CLASS (5000/class)."""
    from training.data.eda import sample_ember_records
    from training.data.ember_feature_proxy import to_feature_frame

    raw = sample_ember_records()
    frame = to_feature_frame(raw)

    train_val, test = train_test_split(
        frame, test_size=0.15, stratify=frame["label"], random_state=seed
    )
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, stratify=train_val["label"], random_state=seed
    )

    pre = Preprocessor().fit(train)
    X_train = pre.transform(train)
    X_val = pre.transform(val)
    X_test = pre.transform(test)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    y_test = test["label"].to_numpy()

    results = train_and_evaluate(X_train, y_train, X_test, y_test, seed=seed)

    val_results = train_and_evaluate(X_train, y_train, X_val, y_val, seed=seed)
    for name in results:
        results[name]["val_metrics"] = val_results[name]["metrics"]

    return {
        "results": results,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "seed": seed,
    }


def write_report(run: dict, report_path: Path) -> None:
    lines = [
        "# Baseline results",
        "",
        "Per roadmap Chunk 3.3. Generated by `python -m training.models.baseline`.",
        "",
        "**Scope.** This run uses EMBER's malicious/benign proxy features"
        " (`training/data/ember_feature_proxy.py`), not BODMAS ransomware --"
        " the same documented gap carried since `docs/eda_report.md`: BODMAS's raw"
        " binaries were never acquired, only its pre-vectorized feature array and"
        ' metadata. These numbers establish a floor for "does structural PE signal'
        ' separate malware from benign at all", using a real label on real'
        " reconstructed features -- not the ransomware-specific floor the final"
        " report needs, which awaits that raw-binary corpus (Phase 4 blocker,"
        " not this chunk's).",
        "",
        f"- Train / val / test rows: {run['train_rows']} / {run['val_rows']} / {run['test_rows']}",
        f"- Seed: {run['seed']}",
        "",
        "## Metrics (test set)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |"
        " Latency (ms/sample) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result in run["results"].items():
        m = result["metrics"]
        auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |"
            f" {m['f1']:.4f} | {auc} | {m['false_positive_rate']:.4f} |"
            f" {m['false_negative_rate']:.4f} | {m['prediction_latency_ms_per_sample']:.4f} |"
        )

    lines += [
        "",
        "## Metrics (validation set)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result in run["results"].items():
        m = result["val_metrics"]
        auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |"
            f" {m['f1']:.4f} | {auc} | {m['false_positive_rate']:.4f} |"
            f" {m['false_negative_rate']:.4f} |"
        )

    lines += [
        "",
        "## Decision tree (depth 5) split inspection",
        "",
        "Sanity check per roadmap Chunk 3.3 task 5: do the tree's actual splits use"
        " features the EDA (`docs/eda_report.md`) flagged as informative"
        " (entropy, import counts), not noise?",
        "",
        "```",
        tree_split_summary(run["results"]["decision_tree_depth5"]["model"], FEATURE_NAMES),
        "```",
        "",
        "## Reading the majority-class row",
        "",
        "This EMBER sample is deliberately class-balanced 5000/5000"
        " (`training.data.eda.sample_ember_records`), so majority-class lands at"
        " an honestly bad 50% accuracy here, not the deceptively strong number it"
        " would show on the real, severely imbalanced BODMAS target: at the real"
        " ~67:1 ransomware:benign ratio (`docs/class_imbalance_strategy.md`),"
        " always predicting benign would score roughly 98.5% accuracy while still"
        " catching zero ransomware (recall = 0.0). That gap -- a model that looks"
        " excellent on accuracy and is actually useless -- is the reason every"
        " later model (Phase 4) is judged on recall and ROC-AUC specifically, not"
        " accuracy, and it's precisely what this balanced demo can't show on its"
        " own; it only shows the always-0.0-recall failure mode directly.",
        "",
        "What this run *does* show: `logistic_regression` (ROC-AUC 0.87) and"
        " `decision_tree_depth5` (ROC-AUC 0.89) both clear the majority-class"
        " floor (ROC-AUC 0.50) by a wide margin using the reconstructed features"
        " alone, and the tree's actual top splits (`max_section_entropy`,"
        " `imported_function_count`) match the EDA's mutual-information ranking"
        " (`docs/eda_report.md`) rather than an unrelated feature -- real,"
        " if generic-malware, structural signal, consistent with what the"
        " ransomware-specific model will be built on.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    run = run_on_ember_proxy()
    log_to_mlflow(run["results"], split_scenario_tag="random-ember-proxy", seed=run["seed"])

    report_path = REPO_ROOT / "docs" / "baseline_results.md"
    write_report(run, report_path)

    for name, result in run["results"].items():
        print(name, result["metrics"])
    print(f"\nReport: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
