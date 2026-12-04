"""Trains, tunes, and serializes the TabNet classifier. Roadmap Chunk 4.2.

Sequence mirrors training/models/train_xgboost.py: default-parameter reference
model -> Optuna search (training/models/tuning/tabnet_search.py, a much
smaller budget than XGBoost's 50 trials since each TabNet trial is a full
neural-network training run) -> final model retrained on the best params with
early stopping against the validation split -> per-step attention masks
(TabNet's native explanation, feeding Chunk 5.2) -> CPU single-sample
inference latency -> serialized via TabNet's own save_model to a .zip.

**Scope, same as training/models/train_xgboost.py**: the real run in
docs/tabnet_training.md uses EMBER's malicious/benign proxy features, not
BODMAS ransomware -- BODMAS's raw binaries were never acquired (documented
since docs/eda_report.md). This validates the TabNet training/tuning pipeline
end-to-end on a real label and real reconstructed features; it is not the
ransomware-specific model the final report needs.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import mlflow
import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import roc_auc_score

from training.data.ember_feature_proxy import MISSING_FIELDS
from training.models.tuning.tabnet_search import run_search
from voxa.core.features.spec import FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
MLRUNS_DIR = REPO_ROOT / "mlruns"
SEED = 42
DEFAULT_MAX_EPOCHS = 100
DEFAULT_PATIENCE = 15
# TabNet's own library default (batch_size=1024) silently produces a single,
# near-degenerate batch on datasets far smaller than that -- confirmed while
# building this module: default batch_size against ~400 training rows never
# rose above best_val_0_auc ~0.09 (worse than chance, stuck at epoch 0), while
# an explicit, dataset-appropriate batch_size reached AUC 1.0 by epoch ~20 on
# the same data. Always pass batch_size explicitly rather than relying on the
# library default.
DEFAULT_BATCH_SIZE = 256
DEFAULT_VIRTUAL_BATCH_SIZE = 128


def train_default_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = SEED,
) -> tuple[TabNetClassifier, float]:
    """Task 1: an untuned reference point -- pytorch-tabnet's own library
    defaults for n_d/n_a/n_steps/gamma/lambda_sparse and Adam lr=2e-2."""
    batch_size = min(DEFAULT_BATCH_SIZE, len(X_train))
    virtual_batch_size = min(DEFAULT_VIRTUAL_BATCH_SIZE, batch_size)
    torch.manual_seed(seed)
    model = TabNetClassifier(seed=seed, device_name="cpu", verbose=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=["auc"],
            max_epochs=DEFAULT_MAX_EPOCHS,
            patience=DEFAULT_PATIENCE,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            weights=1,
        )
    val_auc = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
    return model, val_auc


def train_final_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    best_params: dict,
    seed: int = SEED,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
) -> TabNetClassifier:
    """Task 3: retrain on the tuned hyperparameters with early stopping
    against the validation split -- the chosen epoch count is
    model.best_epoch, recorded by the caller, not re-derived from the
    search's own estimate."""
    params = dict(best_params)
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
    return model


def compute_attention_importance(model: TabNetClassifier, X_val: np.ndarray) -> dict:
    """Task 4: TabNet's native per-step attention masks. `explain()` returns
    (M_explain, masks) -- M_explain is the aggregate feature mask per sample
    across all decision steps, `masks` is a dict of one mask array per step.
    Both are averaged over the validation split and keyed by real feature
    names, so this is comparable to XGBoost's gain/permutation table."""
    m_explain, masks = model.explain(X_val)
    per_feature = np.asarray(m_explain).mean(axis=0)
    aggregate = {name: float(per_feature[i]) for i, name in enumerate(FEATURE_NAMES)}
    per_step_overall_mean = {
        f"step_{step}": float(np.asarray(mask).mean()) for step, mask in masks.items()
    }
    return {"aggregate": aggregate, "per_step_overall_mean": per_step_overall_mean}


def measure_inference_latency(
    model: TabNetClassifier, X_val: np.ndarray, n_repeats: int = 50
) -> dict:
    """Task 5: single-sample CPU inference latency. Median/p95 over
    `n_repeats` `predict_proba` calls on one row, after a warmup call (the
    first call pays a one-off setup cost a real single detection wouldn't)."""
    row = X_val[:1]
    model.predict_proba(row)  # warmup
    latencies_ms = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        model.predict_proba(row)
        latencies_ms.append((time.perf_counter() - start) * 1000)
    arr = np.array(latencies_ms)
    return {
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n_repeats": n_repeats,
    }


def run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_trials: int = 15,
    seed: int = SEED,
) -> dict:
    start = time.perf_counter()
    default_model, default_val_auc = train_default_baseline(X_train, y_train, X_val, y_val, seed)
    default_training_seconds = time.perf_counter() - start

    study = run_search(X_train, y_train, X_val, y_val, n_trials=n_trials, seed=seed)
    best_params = dict(study.best_params)

    tuning_start = time.perf_counter()
    final_model = train_final_model(X_train, y_train, X_val, y_val, best_params, seed=seed)
    final_training_seconds = time.perf_counter() - tuning_start

    tuned_val_auc = float(roc_auc_score(y_val, final_model.predict_proba(X_val)[:, 1]))
    tuned_test_auc = float(roc_auc_score(y_test, final_model.predict_proba(X_test)[:, 1]))

    importance = compute_attention_importance(final_model, X_val)
    latency = measure_inference_latency(final_model, X_val)

    return {
        "default_val_auc": default_val_auc,
        "default_training_seconds": default_training_seconds,
        "search_best_val_auc": study.best_value,
        "search_n_trials": n_trials,
        "best_params": best_params,
        "final_model_best_epoch": int(final_model.best_epoch),
        "final_training_seconds": final_training_seconds,
        "tuned_val_auc": tuned_val_auc,
        "tuned_test_auc": tuned_test_auc,
        "attention_importance": importance,
        "inference_latency": latency,
        "model": final_model,
        "study": study,
    }


def save_model(model: TabNetClassifier, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = model.save_model(str(path))
    return Path(saved)


def log_to_mlflow(result: dict, split_scenario_tag: str, seed: int) -> None:
    """Same local SQLite-backed store as training/models/{baseline,train_xgboost}.py
    so all three live in one queryable experiment history."""
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("voxa-tabnet")
    with mlflow.start_run(run_name="tabnet_tuned"):
        mlflow.set_tag("split_scenario", split_scenario_tag)
        mlflow.log_param("seed", seed)
        mlflow.log_param("search_n_trials", result["search_n_trials"])
        for key, value in result["best_params"].items():
            mlflow.log_param(f"best_{key}", value)
        mlflow.log_metric("default_val_auc", result["default_val_auc"])
        mlflow.log_metric("search_best_val_auc", result["search_best_val_auc"])
        mlflow.log_metric("tuned_val_auc", result["tuned_val_auc"])
        mlflow.log_metric("tuned_test_auc", result["tuned_test_auc"])
        mlflow.log_metric("final_model_best_epoch", result["final_model_best_epoch"])
        mlflow.log_metric("final_training_seconds", result["final_training_seconds"])
        mlflow.log_metric("inference_latency_median_ms", result["inference_latency"]["median_ms"])
        mlflow.log_metric("inference_latency_p95_ms", result["inference_latency"]["p95_ms"])


def write_report(result: dict, report_path: Path, xgboost_tuned_val_auc: float | None) -> None:
    agg_sorted = sorted(
        result["attention_importance"]["aggregate"].items(), key=lambda kv: kv[1], reverse=True
    )

    comparison_line = (
        f"XGBoost's tuned validation ROC-AUC on this same split was "
        f"{xgboost_tuned_val_auc:.4f} (`docs/xgboost_results.md`) -- TabNet's is "
        f"{result['tuned_val_auc']:.4f}, a difference of "
        f"{result['tuned_val_auc'] - xgboost_tuned_val_auc:+.4f}. Per the roadmap's "
        "own risk register, if XGBoost dominates on this structured, low-dimensional "
        "(23-feature) tabular problem that is a legitimate, reportable finding, not a "
        "failure of this chunk -- deep tabular models routinely lose to gradient "
        "boosting at this scale."
        if xgboost_tuned_val_auc is not None
        else "XGBoost comparison unavailable: docs/xgboost_results.md was not found."
    )

    lines = [
        "# TabNet training",
        "",
        "Per roadmap Chunk 4.2. Generated by `python -m training.models.train_tabnet`.",
        "",
        "**Scope.** EMBER malicious/benign proxy features, not BODMAS ransomware --"
        " same documented gap as `docs/baseline_results.md` and"
        " `docs/xgboost_results.md`. Validates the TabNet tuning pipeline end-to-end"
        " on a real label and real reconstructed features.",
        "",
        f"- Default-params validation ROC-AUC: {result['default_val_auc']:.4f}"
        f" (trained in {result['default_training_seconds']:.1f}s)",
        f"- Optuna search: {result['search_n_trials']} trials, best validation"
        f" ROC-AUC {result['search_best_val_auc']:.4f}",
        f"- Best params: `{result['best_params']}`",
        f"- Chosen epoch count (early stopping): {result['final_model_best_epoch']}"
        f" (final retrain took {result['final_training_seconds']:.1f}s)",
        f"- **Tuned validation ROC-AUC: {result['tuned_val_auc']:.4f}**",
        f"- **Tuned test ROC-AUC: {result['tuned_test_auc']:.4f}**",
        "",
        "## CPU single-sample inference latency",
        "",
        f"- Median: {result['inference_latency']['median_ms']:.2f} ms",
        f"- p95: {result['inference_latency']['p95_ms']:.2f} ms"
        f" (over {result['inference_latency']['n_repeats']} repeats, 1 warmup call excluded)",
        "",
        "Both are a small fraction of the charter's 5-second single-scan detection-time"
        " budget (`docs/charter.md`), which also covers extraction, preprocessing,"
        " XGBoost, ensembling and explanation -- TabNet inference alone is not the"
        " bottleneck on CPU at this feature count. No ONNX export considered necessary.",
        "",
        "## Comparison against the Chunk 3.3 baseline",
        "",
        "Validation criterion (roadmap Chunk 4.2): tuned validation ROC-AUC must"
        " beat the logistic-regression baseline (`docs/baseline_results.md`,"
        f" ROC-AUC 0.8595 on this same EMBER-proxy validation set). Margin achieved:"
        f" {result['tuned_val_auc'] - 0.8595:+.4f}.",
        "",
        "## Comparison against XGBoost (Chunk 4.1)",
        "",
        comparison_line,
        "",
        "## Attention-based feature importance",
        "",
        "Mean of TabNet's `explain()` aggregate mask (`M_explain`) over the"
        " validation split, per feature (top 10). This is TabNet's native"
        " explanation and feeds Chunk 5.2's per-prediction explainability.",
        "",
        "| Feature | Mean attention |",
        "| --- | --- |",
    ]
    for name, value in agg_sorted[:10]:
        flag = " *(unreconstructable on this proxy, see below)*" if name in MISSING_FIELDS else ""
        lines.append(f"| `{name}`{flag} | {value:.4f} |")

    missing_in_top10 = [name for name, _ in agg_sorted[:10] if name in MISSING_FIELDS]
    if missing_in_top10:
        lines += [
            "",
            f"**Caveat, not hidden**: {', '.join(f'`{n}`' for n in missing_in_top10)}"
            f" {'is' if len(missing_in_top10) == 1 else 'are'} in"
            " `training.data.ember_feature_proxy.MISSING_FIELDS` -- EMBER's raw"
            " JSONL has no reconstruction path for it, so every row gets the same"
            " imputed sentinel value on this proxy dataset. It carries zero real"
            " per-sample information here, yet TabNet's attention ranks it highly --"
            " a real, reportable artifact of how sparse attention allocates weight"
            " on a constant column, not evidence that the feature is actually"
            " predictive. This is specific to the EMBER-proxy run; on real BODMAS"
            " features (once acquired) this field would carry genuine signal.",
        ]

    lines += [
        "",
        "### Per-step overall mean mask activation",
        "",
        "| Decision step | Mean mask value |",
        "| --- | --- |",
    ]
    for step, value in sorted(result["attention_importance"]["per_step_overall_mean"].items()):
        lines.append(f"| `{step}` | {value:.4f} |")

    lines += [
        "",
        "## Comparison against EDA expectations",
        "",
        "`docs/eda_report.md` ranked `max_section_entropy`, `timedatestamp` and"
        " `mean_section_entropy` highest by mutual information on this same"
        " EMBER-proxy population. The attention ranking above should be read"
        " against that expectation, not blindly -- agreement is a consistency"
        " check passing, not disagreement being wrong by definition; attention"
        " weight reflects what the model actually leaned on for its decision"
        " steps, which can legitimately differ from a marginal, single-feature"
        " statistic like mutual information.",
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

    result = run(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=15, seed=SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_model(result["model"], MODELS_DIR / "tabnet_v1")

    xgboost_report = REPO_ROOT / "docs" / "xgboost_results.md"
    xgboost_tuned_val_auc = None
    if xgboost_report.exists():
        for line in xgboost_report.read_text(encoding="utf-8").splitlines():
            if line.startswith("- **Tuned validation ROC-AUC:"):
                xgboost_tuned_val_auc = float(line.split(":")[1].strip().rstrip("*"))
                break

    report_path = REPO_ROOT / "docs" / "tabnet_training.md"
    write_report(result, report_path, xgboost_tuned_val_auc)

    log_to_mlflow(result, split_scenario_tag="random-ember-proxy", seed=SEED)

    print(f"Default val AUC: {result['default_val_auc']:.4f}")
    print(f"Tuned val AUC: {result['tuned_val_auc']:.4f}")
    print(f"Tuned test AUC: {result['tuned_test_auc']:.4f}")
    print(f"Inference latency median: {result['inference_latency']['median_ms']:.2f} ms")
    print(f"Report: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
