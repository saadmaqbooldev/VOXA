"""Phase 4: a 1-2 year temporal test on BODMAS, using only verified vector columns.

Stage D found the opposite of what `docs/limitations.md` section 4 claimed: temporal
degradation was mild (-5.2% PR-AUC across a nine-month gap) while **family** degradation
was severe (-49% on unseen families, -75% on fully family-disjoint splits). That makes an
independent corpus valuable in a specific way -- BODMAS is 2019-2020 malware with its own
21-family ransomware set, so it tests both axes at once and on data EMBER never saw.

**It is a reduced-feature test, and that is a limitation, not a detail.** BODMAS ships
only hashed EMBER v2 vectors, so only the features stored *unhashed* in that layout are
available. `scripts/verify_bodmas_indices.py` confirms which columns those are
empirically; this script refuses to run on any index that script did not confirm, and
refuses entirely if fewer than 8 are confirmed, exactly as the fix plan specifies. A model
trained on 9 or 10 features is **not** the shipped 23-feature model, so the number it
produces bounds the approach, not the product.

Two proxy mismatches are carried through explicitly rather than smoothed over:

  - `resource_count` -- EMBER stores a **boolean** `has_resources`. The EMBER-side column
    is therefore binarised to match, and the feature is reported as binary in the output.
  - `size_of_image` -- EMBER's `vsize` is LIEF's computed virtual size rather than the
    header's `SizeOfImage`. They agree for ordinary binaries and can differ for malformed
    ones, which is precisely the population under test.

Run:
    python -m training.research.bodmas_temporal --sample 40000 --dry-run
    python -m training.research.bodmas_temporal
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.data.inventory import RANSOMWARE_FAMILIES
from training.research import models as models_module
from training.research.dataset import REPORT_DIR, TABLE_PATH, load_table
from training.research.metrics import TARGET_FPRS, metric_set, tune_threshold_for_fpr
from training.research.statistics import bootstrap_metric_difference

REPO_ROOT = Path(__file__).resolve().parents[2]
BODMAS_DIR = REPO_ROOT / "data" / "raw" / "bodmas"
INDEX_PATH = REPORT_DIR / "bodmas_verified_indices.json"
DEFAULT_OUT = REPORT_DIR / "phase4_bodmas.json"

#: The fix plan's own gate: below this many verified features, report the shortfall
#: rather than a result.
MIN_VERIFIED_FEATURES = 8

#: Features whose EMBER-side value must be binarised because BODMAS stores a boolean.
BINARISE = ("resource_count",)

SEED = 0
VAL_FRACTION = 0.25


def load_verified(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist. Run `scripts/verify_bodmas_indices.py` first, in a "
            "separate virtual environment with the `ember` library installed (see that "
            "script's docstring). Phase 4 must not use an unverified column index."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    confirmed = {
        name: entry for name, entry in payload["features"].items() if entry.get("confirmed")
    }
    if len(confirmed) < MIN_VERIFIED_FEATURES:
        raise SystemExit(
            f"Only {len(confirmed)} feature columns were verified, below the fix plan's "
            f"threshold of {MIN_VERIFIED_FEATURES}. The honest outcome is to report that "
            "the BODMAS temporal test could not be run on a defensible feature set."
        )
    return {"payload": payload, "confirmed": confirmed}


def load_bodmas_matrix(confirmed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict]:
    """BODMAS rows restricted to the verified columns, with a ransomware/benign label.

    The label uses the same `RANSOMWARE_FAMILIES` allow-list as EMBER, so the two corpora
    are labelled by one rule. BODMAS's own `y` is binary malware/benign and is used only
    to identify the benign rows; malware rows outside the allow-list are **dropped**, not
    relabelled benign, because calling other malware families "benign" would inflate the
    false-positive rate with rows that genuinely are malicious.
    """
    metadata = pd.read_csv(BODMAS_DIR / "bodmas_metadata.csv").rename(columns={"sha": "sha256"})
    category = pd.read_csv(BODMAS_DIR / "bodmas_malware_category.csv")
    merged = metadata.merge(category, on="sha256", how="left")

    with np.load(BODMAS_DIR / "bodmas.npz") as data:
        X_all = data["X"]
        y_malware = data["y"]

    if len(merged) != len(X_all):
        raise SystemExit(
            f"BODMAS metadata has {len(merged)} rows but the vector file has "
            f"{len(X_all)}. They must align row-for-row; refusing to guess an ordering."
        )

    family = merged["family"].fillna("").astype(str).str.strip().str.lower()
    is_ransomware = family.isin(RANSOMWARE_FAMILIES).to_numpy()
    is_benign = y_malware == 0
    keep = is_ransomware | is_benign

    columns = [entry["index"] for entry in confirmed.values()]
    X = X_all[keep][:, columns].astype(float)
    y = is_ransomware[keep].astype(int)

    timestamps = pd.to_datetime(merged.loc[keep, "timestamp"], errors="coerce", utc=True)
    info = {
        "rows_total": int(len(X_all)),
        "rows_kept": int(keep.sum()),
        "ransomware": int(y.sum()),
        "benign": int((y == 0).sum()),
        "other_malware_dropped": int((~keep).sum()),
        "families_present": sorted(set(family[is_ransomware])),
        "timestamp_min": str(timestamps.min()),
        "timestamp_max": str(timestamps.max()),
    }
    return X, y, info


def ember_matrix(frame: pd.DataFrame, confirmed: dict[str, Any]) -> np.ndarray:
    """The EMBER table restricted to the same features, in the same column order."""
    columns = []
    for name in confirmed:
        values = frame[name].to_numpy(dtype=float)
        if name in BINARISE:
            values = (values > 0).astype(float)
        columns.append(values)
    return np.column_stack(columns)


def run(
    table: Path,
    sample: int | None,
    index_path: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    verified = load_verified(index_path)
    confirmed = verified["confirmed"]
    names = list(confirmed)
    print(f"Verified features ({len(names)}): {', '.join(names)}")
    proxies = {n: e["proxy"] for n, e in confirmed.items() if e.get("proxy")}
    for name, note in proxies.items():
        print(f"  PROXY {name}: {note}")

    frame = load_table(table, sample=sample)
    labels = frame["label"].to_numpy().astype(int)
    X_ember = ember_matrix(frame, confirmed)
    print(
        f"\nEMBER 2018: {len(frame):,} rows ({int(labels.sum()):,} ransomware), "
        f"{X_ember.shape[1]} features"
    )

    X_bodmas, y_bodmas, bodmas_info = load_bodmas_matrix(confirmed)
    print(
        f"BODMAS 2019-2020: {bodmas_info['rows_kept']:,} rows "
        f"({bodmas_info['ransomware']:,} ransomware, {bodmas_info['benign']:,} benign); "
        f"{bodmas_info['other_malware_dropped']:,} other-malware rows dropped"
    )
    print(f"  families: {', '.join(bodmas_info['families_present'])}")
    print(f"  dates: {bodmas_info['timestamp_min']} .. {bodmas_info['timestamp_max']}")

    if dry_run:
        return {
            "dry_run": True,
            "verified_features": names,
            "proxies": proxies,
            "bodmas": bodmas_info,
            "ember_rows": int(len(frame)),
        }

    # All of EMBER is training data here: BODMAS *is* the test set, so the usual four-way
    # split is unnecessary. A validation slice is still carved out of EMBER for
    # calibration and the threshold, because those must not be chosen on BODMAS -- the
    # whole point is that BODMAS is unseen.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(frame))
    cut = int(len(order) * (1.0 - VAL_FRACTION))
    train_idx, val_idx = np.sort(order[:cut]), np.sort(order[cut:])
    half = len(val_idx) // 2
    cal_idx, thr_idx = val_idx[:half], val_idx[half:]

    print(
        f"\nTraining on {len(train_idx):,} EMBER rows "
        f"({int(labels[train_idx].sum()):,} ransomware); calibrating on {len(cal_idx):,}, "
        f"thresholding on {len(thr_idx):,}"
    )
    fitted = models_module.fit_and_calibrate(
        "xgboost",
        X_ember[train_idx],
        labels[train_idx],
        X_ember[cal_idx],
        labels[cal_idx],
        SEED,
    )
    print(f"  fit {fitted.info['fit_seconds']}s, calibration {fitted.calibration_method}")

    proba_thr = fitted.proba(X_ember[thr_idx])
    proba_bodmas = fitted.proba(X_bodmas)

    operating_points: dict[str, Any] = {
        "default": {
            "tuning": {"threshold": 0.5, "source": "fixed at 0.5, not tuned"},
            "bodmas": metric_set(y_bodmas, proba_bodmas, 0.5),
        }
    }
    for target in TARGET_FPRS:
        tuning = tune_threshold_for_fpr(labels[thr_idx], proba_thr, target)
        operating_points[f"fpr_{target:g}"] = {
            "tuning": tuning,
            "bodmas": metric_set(y_bodmas, proba_bodmas, tuning["threshold"]),
        }

    # The held-out EMBER slice, scored by the same model, is the reference the BODMAS
    # number has to be read against. Without it a weak BODMAS result cannot be
    # attributed: it could be the temporal gap, or it could be that 10 features are
    # simply not enough.
    ember_reference = metric_set(labels[thr_idx], proba_thr, 0.5)

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "verified_features": names,
        "verified_source": str(index_path),
        "proxies": proxies,
        "feature_count": len(names),
        "ember": {
            "rows": int(len(frame)),
            "ransomware": int(labels.sum()),
            "train_rows": int(len(train_idx)),
            "calibration_rows": int(len(cal_idx)),
            "threshold_rows": int(len(thr_idx)),
            "reference_at_0.5": ember_reference,
        },
        "bodmas": bodmas_info,
        "model": {k: v for k, v in fitted.info.items() if k != "params"},
        "operating_points": operating_points,
        "bootstrap_vs_nothing": bootstrap_metric_difference(
            y_bodmas, proba_bodmas, np.full_like(proba_bodmas, 0.0), 0.5, 0.5, resamples=500
        ),
    }


def _print(result: dict[str, Any]) -> None:
    if result.get("dry_run"):
        print("\n--dry-run: no model trained.")
        return
    reference = result["ember"]["reference_at_0.5"]
    print(
        f"\nEMBER held-out reference at 0.5 ({result['feature_count']} features): "
        f"recall {reference['recall']:.4f}  precision {reference['precision']:.4f}  "
        f"PR-AUC {(reference['pr_auc'] or float('nan')):.4f}  "
        f"FPR {reference['false_positive_rate']:.5f}"
    )
    header = (
        f"\n{'operating point':<18}{'thr':>8}{'recall':>9}{'prec':>9}{'F1':>9}"
        f"{'FPR':>10}{'ROC':>8}{'PR':>8}"
    )
    print(header)
    print("-" * len(header.strip()))
    for key, block in result["operating_points"].items():
        m = block["bodmas"]
        flag = ""
        if "target_met" in block["tuning"] and not block["tuning"]["target_met"]:
            flag = "  (target NOT met on EMBER)"
        print(
            f"{key:<18}{m['threshold']:>8.4f}{m['recall']:>9.4f}{m['precision']:>9.4f}"
            f"{m['f1']:>9.4f}{m['false_positive_rate']:>10.5f}"
            f"{(m['roc_auc'] or float('nan')):>8.4f}{(m['pr_auc'] or float('nan')):>8.4f}{flag}"
        )
    m = result["operating_points"]["default"]["bodmas"]
    print(f"\nconfusion at 0.5: TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}")
    ember_pr = reference["pr_auc"] or float("nan")
    bodmas_pr = m["pr_auc"] or float("nan")
    print(
        f"\nPR-AUC {ember_pr:.4f} on held-out EMBER 2018 -> {bodmas_pr:.4f} on BODMAS "
        f"2019-2020: a change of {bodmas_pr - ember_pr:+.4f}"
    )
    print(
        "Read this as a bound on the approach, not on the shipped model: it uses "
        f"{result['feature_count']} of the 23 frozen features."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4: BODMAS temporal test.")
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--indices", type=Path, default=INDEX_PATH)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load and report both corpora without training -- checks the indices, the "
        "row alignment and the BODMAS label counts first",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    result = run(args.table, args.sample, args.indices, dry_run=args.dry_run)
    _print(result)

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
