"""Phase 5 step 2: export an inference bundle trained on the real ransomware label.

`bundle_v1` was trained on the EMBER *proxy* with a binary malware label, which is
`docs/limitations.md` section 1 -- no model in that bundle had ever seen a ransomware
label. This script writes the ransomware-labelled bundle from the Phase 1 table, so the
CLI, the GUI and the web interface score what the project claims to detect.

**Now writing `bundle_v3`.** v2 was exported on 2026-12-05 and is already superseded: it
was trained before `virlock` entered the allow-list (5,344 positives with `wannacry` at
63.1%, so Stage D's family-split SD was +/-0.3228) and before Decision 5 corrected
`suspicious_api_import_count`, which a paired measurement showed changed 32.8% of rows.
v3 trains on the 2026-12-09 rebuild: 8,462 positives, 14 families, `wannacry` down to
39.8%, family-split SD down to +/-0.0973.

**No superseded file is touched.** Every v3 artifact has its own name, so both older
bundles stay on disk and stay loadable:

    ModelRegistry(settings.models_dir, "bundle_v1.json").load()
    ModelRegistry(settings.models_dir, PREVIOUS_MANIFEST_NAME).load()  # bundle_v2.json

`voxa/core/inference/registry.py::MANIFEST_NAME` becomes `bundle_v3.json`, which is the
single switch that makes every interface use the new models.

### What is trained, and on which rows

The `random` split at seed 0 -- deliberately the exact split stages B, C and D measured,
so the shipped bundle's expected performance is a *measured* number rather than a new,
unevaluated fit:

    train   (204,382 rows, 3,206 ransomware)  the models
    val_a   (34,063)                          the calibrators, isotonic vs sigmoid
    val_b   first half (17,032)               the blend weight
    val_b   second half (17,032)              the threshold
    test    (68,127, 1,069 ransomware)        scored once, for the recorded expectation

Training on `train + val_a + val_b` would very likely produce a slightly better model.
It would also have no evaluation at all -- every number in `docs/fix_progress.md` would
describe a different fit than the one shipped. The measured fit is the honest one to ship.

### The architecture decision this script makes, and its caveat

It ships the **weighted** ensemble at the weight tuned on validation, because that is what
the measurement supports and because the registry requires both base models. But stage D
is unambiguous and the manifest records it: across 20 runs the weighted ensemble produced
**no statistically defensible F1 gain** over XGBoost alone at the deployed threshold, and
on the temporal split it was significantly *worse*. The tuned weight came out at 0.95 on
this split -- the ensemble is 95% XGBoost. Anyone reading the bundle should understand it
as "XGBoost, with a small TabNet contribution that is not demonstrably helping", not as a
validated two-model architecture. `--strategy xgboost-only` pins the weight to 1.0 for
anyone who prefers the simpler claim.

Stacking is deliberately not offered: stage D measured its family-split false-positive
rate at 0.0813 +/- 0.0500, which is thousands of false positives on 67,000 benign files.

### Threshold

0.5, not an FPR-tuned value. Stage D measured XGBoost's FPR at 0.5 as 0.00024 -- already
stricter than the 0.1% target -- so every FPR-tuned threshold was *looser* and scored
worse on F1 (0.9532 against 0.9677). The script verifies this on `val_b` rather than
assuming it, and refuses to ship 0.5 if the measured validation FPR exceeds the target.

Run:
    python -m training.research.export_bundle --sample 40000 --dry-run
    python -m training.research.export_bundle
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from training.research import ensembles as ens
from training.research import models as models_module
from training.research.dataset import REPORT_DIR, TABLE_PATH, build, load_table
from training.research.metrics import metric_set, tune_threshold_for_fpr
from voxa.config import settings
from voxa.core.ensemble import EnsembleConfig
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.inference.engine import InferenceEngine
from voxa.core.inference.registry import ModelRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO_ROOT / "voxa" / "core" / "inference" / "golden_vector.json"
GOLDEN_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "pe" / "minimal_exe.exe"

BUNDLE_VERSION = "bundle_v3"
MANIFEST_NAME = "bundle_v3.json"
PREVIOUS_MANIFEST_NAME = "bundle_v2.json"

PREPROCESSOR_NAME = "preprocessor_inference_v3.joblib"
XGBOOST_NAME = "xgboost_v3.json"
TABNET_STEM = "tabnet_v3"  # pytorch-tabnet appends .zip itself
TABNET_NAME = "tabnet_v3.zip"
CALIBRATORS_NAME = "calibrators_v3.joblib"
ENSEMBLE_NAME = "ensemble_v3.json"
SHAP_NAME = "shap_global_v3.joblib"

SCENARIO = "random"
SEED = 0
TARGET_FPR = 0.001
DEFAULT_THRESHOLD = 0.5

#: Rows sampled for the global SHAP summary. The mean absolute contribution is stable
#: well before this; the full test set would cost minutes for no change in the answer.
SHAP_ROWS = 4_000


def _training_data_tag(frame, partition) -> str:
    return (
        f"ember-avclass-ransomware-{SCENARIO}-60-20-20-seed{SEED}"
        f"-rows{len(frame)}-pos{int((frame['label'] == 1).sum())}"
    )


def population_median(frame, index: np.ndarray) -> dict[str, float]:
    """Per-feature median over the **raw, unscaled** training rows.

    The explanation layer phrases a contribution as "higher than typical", and "typical"
    has to mean the population the model was fitted on. Taking it from scaled values
    would make every message relative to a z-score, which is not a sentence anyone can
    read.
    """
    subset = frame.iloc[index][list(FEATURE_NAMES)]
    return {name: float(subset[name].median()) for name in FEATURE_NAMES}


def global_shap(booster, X: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Mean absolute TreeSHAP contribution per feature, from XGBoost itself.

    `pred_contribs=True` rather than the `shap` package: exact, path-dependent, no extra
    dependency, and the same code path `training/research/explain.py` uses, so the
    shipped summary and the research figures cannot disagree about method.
    """
    import xgboost as xgb

    if len(X) > SHAP_ROWS:
        rng = np.random.default_rng(seed + 31_000)
        X = X[np.sort(rng.choice(len(X), size=SHAP_ROWS, replace=False))]
    # The booster has its feature names set by then (the registry validates them), and
    # XGBoost refuses a nameless DMatrix once they are, so the names are attached here
    # rather than relying on call order.
    matrix = xgb.DMatrix(X, feature_names=list(FEATURE_NAMES))
    contributions = np.asarray(booster.predict(matrix, pred_contribs=True), dtype=float)
    mean_abs = np.abs(contributions[:, :-1]).mean(axis=0)  # last column is the base value
    return {name: float(mean_abs[i]) for i, name in enumerate(FEATURE_NAMES)}


def choose_threshold(y: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    """Confirm on validation that 0.5 already meets the FPR target.

    Stage D measured this, but a shipped threshold should not rest on a number recorded
    in a markdown file. If 0.5 ever stops meeting the target, this falls back to the
    tuned value and says so in the manifest rather than shipping a threshold whose
    false-positive rate nobody checked.
    """
    at_default = metric_set(y, proba, DEFAULT_THRESHOLD)
    tuned = tune_threshold_for_fpr(y, proba, TARGET_FPR)
    if at_default["false_positive_rate"] <= TARGET_FPR:
        return {
            "threshold": DEFAULT_THRESHOLD,
            "source": "fixed at 0.5; verified on the val_b threshold half",
            "val_fpr": at_default["false_positive_rate"],
            "val_recall": at_default["recall"],
            "target_fpr": TARGET_FPR,
            "target_met": True,
            "tuned_alternative": tuned,
            "rationale": (
                "0.5 already meets the target, so every FPR-tuned threshold is looser "
                "and scores worse on F1"
            ),
        }
    return {
        "threshold": float(tuned["threshold"]),
        "source": "tuned on the val_b threshold half for the target FPR",
        "val_fpr": tuned["val_fpr"],
        "val_recall": tuned.get("val_tpr"),
        "target_fpr": TARGET_FPR,
        "target_met": bool(tuned["target_met"]),
        "default_rejected": at_default,
        "rationale": "0.5 did not meet the target on validation",
    }


def export(
    table: Path,
    models_dir: Path,
    sample: int | None = None,
    strategy: str = "weighted",
    dry_run: bool = False,
) -> dict[str, Any]:
    frame = load_table(table, sample=sample)
    partition = build(frame, SCENARIO, SEED)
    labels = frame["label"].to_numpy().astype(int)

    print(f"Table: {len(frame):,} rows ({int((labels == 1).sum()):,} ransomware)")
    preprocessor = models_module.fit_preprocessor(frame, partition.train)
    sets = {}
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        sets[name] = (models_module.transform(preprocessor, frame, index), labels[index])

    fitted: dict[str, models_module.Fitted] = {}
    proba: dict[str, dict[str, np.ndarray]] = {"val_b": {}, "test": {}}
    for name in ("xgboost", "tabnet"):
        print(f"  training {name} on {len(sets['train'][0]):,} rows ...", flush=True)
        model = models_module.fit_and_calibrate(
            name,
            sets["train"][0],
            sets["train"][1],
            sets["val_a"][0],
            sets["val_a"][1],
            SEED,
        )
        fitted[name] = model
        proba["val_b"][name] = model.proba(sets["val_b"][0])
        proba["test"][name] = model.proba(sets["test"][0])
        print(f"    {name}: {model.info['fit_seconds']}s, calibration {model.calibration_method}")

    # --- blend weight on the first half of val_b, threshold on the second ---------
    fit_idx, thr_idx = ens.split_tuning_half(len(sets["val_b"][1]), SEED)
    y_fit, y_thr = sets["val_b"][1][fit_idx], sets["val_b"][1][thr_idx]

    if strategy == "xgboost-only":
        weight_result = {
            "weight": 1.0,
            "criterion": "pinned by --strategy xgboost-only",
            "tied_weights": None,
            "rationale": (
                "stage D found no statistically defensible gain from the TabNet "
                "contribution; this pins it out entirely"
            ),
        }
    else:
        weight_result = ens.tune_weight(
            proba["val_b"]["xgboost"][fit_idx], proba["val_b"]["tabnet"][fit_idx], y_fit
        )
    weight = float(weight_result["weight"])

    def blend(xgb_proba: np.ndarray, tabnet_proba: np.ndarray) -> np.ndarray:
        return weight * xgb_proba + (1.0 - weight) * tabnet_proba

    threshold_result = choose_threshold(
        y_thr, blend(proba["val_b"]["xgboost"][thr_idx], proba["val_b"]["tabnet"][thr_idx])
    )
    threshold = float(threshold_result["threshold"])

    # --- the recorded expectation: test, scored once, never used for any choice ----
    test_proba = blend(proba["test"]["xgboost"], proba["test"]["tabnet"])
    expectation = {
        "ensemble": metric_set(sets["test"][1], test_proba, threshold),
        "xgboost_alone": metric_set(sets["test"][1], proba["test"]["xgboost"], threshold),
        "tabnet_alone": metric_set(sets["test"][1], proba["test"]["tabnet"], threshold),
    }

    summary: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scenario": SCENARIO,
        "seed": SEED,
        "sample": sample,
        "strategy": strategy,
        "partition": partition.describe(frame),
        "degenerate_features": list(preprocessor.degenerate_features()),
        "calibration": {n: m.info["calibration"] for n, m in fitted.items()},
        "fit_seconds": {n: m.info["fit_seconds"] for n, m in fitted.items()},
        "weight_selection": weight_result,
        "threshold_selection": threshold_result,
        "test_expectation": expectation,
        "caveat": (
            "stage D measured no statistically defensible F1 gain for any ensemble over "
            "XGBoost alone at the deployed threshold, and a significant loss on the "
            "temporal split; recall on families absent from training was 0.42"
        ),
    }

    if dry_run:
        print("\n--dry-run: nothing written.")
        return summary

    # --- write the artifacts -------------------------------------------------------
    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessor.save(models_dir / PREPROCESSOR_NAME)
    scaler = preprocessor._scaler  # noqa: SLF001 - the manifest records the fit size
    assert scaler is not None, "fit() must leave a fitted scaler"
    fit_samples = int(scaler.n_samples_seen_)

    booster = fitted["xgboost"].model.get_booster()
    # The registry refuses a booster whose embedded names disagree with the frozen
    # order. Training ran on a numpy array, which leaves them unset, so they are set
    # here rather than left to chance.
    booster.feature_names = list(FEATURE_NAMES)
    booster.save_model(str(models_dir / XGBOOST_NAME))
    fitted["tabnet"].model.save_model(str(models_dir / TABNET_STEM))

    joblib.dump(
        {
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "methods": {n: m.calibration_method for n, m in fitted.items()},
            "xgboost": fitted["xgboost"].calibrator,
            "tabnet": fitted["tabnet"].calibrator,
        },
        models_dir / CALIBRATORS_NAME,
    )

    EnsembleConfig(
        strategy="weighted",
        threshold=threshold,
        xgboost_weight=weight,
        stacking_coef=None,
        stacking_intercept=None,
        component_versions={
            "xgboost": "xgboost_v3",
            "tabnet": "tabnet_v3",
            "xgboost_calibration": fitted["xgboost"].calibration_method,
            "tabnet_calibration": fitted["tabnet"].calibration_method,
        },
        feature_spec_version=FEATURE_SPEC_VERSION,
    ).save(models_dir / ENSEMBLE_NAME)

    joblib.dump(
        {
            "mean_abs_shap": global_shap(booster, sets["test"][0], SEED),
            "population_median": population_median(frame, partition.train),
            "feature_spec_version": FEATURE_SPEC_VERSION,
        },
        models_dir / SHAP_NAME,
    )

    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "training_data_tag": _training_data_tag(frame, partition),
        "artifacts": {
            "preprocessor": PREPROCESSOR_NAME,
            "xgboost": XGBOOST_NAME,
            "tabnet": TABNET_NAME,
            "ensemble": ENSEMBLE_NAME,
            "calibrators": CALIBRATORS_NAME,
            "shap_global": SHAP_NAME,
        },
        "preprocessor_fit_samples": fit_samples,
        "created_at": datetime.now(UTC).isoformat(),
        "label_definition": (
            "EMBER 2018 avclass family name matched against RANSOMWARE_FAMILIES; "
            "see docs/ransomware_dataset.md"
        ),
        "supersedes": PREVIOUS_MANIFEST_NAME,
        "evaluation": summary["test_expectation"]["ensemble"],
        "caveat": summary["caveat"],
    }
    (models_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # --- golden vector, then prove the bundle loads and self-tests -----------------
    golden = write_golden_vector(models_dir)
    engine = InferenceEngine(ModelRegistry(models_dir, MANIFEST_NAME).load())
    engine.self_test()

    summary["manifest"] = manifest
    summary["golden"] = {k: v for k, v in golden.items() if k != "features"}
    summary["preprocessor_fit_samples"] = fit_samples
    return summary


def write_golden_vector(models_dir: Path) -> dict:
    """Re-record the committed golden vector against the new bundle.

    Mandatory, not optional: the registry refuses to load when the golden vector's
    recorded `bundle_version` disagrees with the manifest's, which is exactly the check
    that would otherwise let a stale expectation pass unnoticed. It is written *after*
    the manifest because recording it means loading the bundle the manifest describes.
    """
    feature_vector = extract_features(GOLDEN_FIXTURE)
    # `verify_golden=False`: the committed golden vector still names the *previous*
    # bundle version at this moment, so a strict load would refuse and the file could
    # never be regenerated. The registry downgrades the mismatch to "no golden vector"
    # rather than ignoring it, and `export()` re-loads strictly straight afterwards and
    # self-tests against the file written here.
    registry = ModelRegistry(models_dir, MANIFEST_NAME, verify_golden=False)
    engine = InferenceEngine(registry.load())
    prediction = engine.predict(feature_vector.values)
    golden = {
        "bundle_version": BUNDLE_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "source_fixture": GOLDEN_FIXTURE.relative_to(REPO_ROOT).as_posix(),
        "sha256": feature_vector.sha256,
        "features": feature_vector.values,
        "expected": {
            "xgboost_raw": prediction.xgboost_raw,
            "tabnet_raw": prediction.tabnet_raw,
            "xgboost_calibrated": prediction.xgboost_calibrated,
            "tabnet_calibrated": prediction.tabnet_calibrated,
            "ensemble_probability": prediction.ensemble_probability,
            "verdict": prediction.verdict,
        },
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    return golden


def _print(summary: dict[str, Any]) -> None:
    weight = summary["weight_selection"]
    threshold = summary["threshold_selection"]
    print(f"\nweight {weight['weight']:.2f} by {weight['criterion']}")
    if weight.get("tied_weights"):
        print(f"  {weight['tied_weights']} of {len(ens.WEIGHT_GRID)} weights tied")
    print(
        f"threshold {threshold['threshold']:.4f} ({threshold['source']}); "
        f"validation FPR {threshold['val_fpr']:.5f} against target {threshold['target_fpr']:g}"
    )
    print("\nTest set, scored once, never used for any choice:")
    header = f"{'system':<18}{'recall':>9}{'prec':>9}{'F1':>9}{'FPR':>10}{'ROC':>8}{'PR':>8}"
    print(header)
    print("-" * len(header))
    for name, m in summary["test_expectation"].items():
        print(
            f"{name:<18}{m['recall']:>9.4f}{m['precision']:>9.4f}{m['f1']:>9.4f}"
            f"{m['false_positive_rate']:>10.5f}"
            f"{(m['roc_auc'] or float('nan')):>8.4f}{(m['pr_auc'] or float('nan')):>8.4f}"
        )
    if "golden" in summary:
        expected = summary["golden"]["expected"]
        print(
            f"\ngolden vector ({summary['golden']['source_fixture']}): "
            f"ensemble {expected['ensemble_probability']:.6f} -> {expected['verdict']}"
        )
    print(f"\nCAVEAT recorded in the manifest: {summary['caveat']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5 step 2: export bundle_v3.")
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument(
        "--strategy",
        default="weighted",
        choices=("weighted", "xgboost-only"),
        help="'weighted' uses the validation-tuned blend weight; 'xgboost-only' pins it "
        "to 1.0, which stage D's statistics would equally support",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="train and report, write nothing -- use this with --sample first",
    )
    parser.add_argument("--out", type=Path, default=REPORT_DIR / "bundle_v3_export.json")
    args = parser.parse_args(argv)

    summary = export(
        args.table,
        args.models_dir,
        sample=args.sample,
        strategy=args.strategy,
        dry_run=args.dry_run,
    )
    _print(summary)

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out}")
        print(f"Bundle -> {args.models_dir / MANIFEST_NAME}")
        print(f"Previous bundle left in place -> {args.models_dir / PREVIOUS_MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
