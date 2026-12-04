"""Fix-plan Phase 3, stage B: train and evaluate the two base models on one split.

Deliberately one scenario and one seed. The question this stage answers is the one that
decides whether the rest of Phase 3 is worth running at all: **can these 23 structural
features separate ransomware from benign?** Nothing in this repository has ever measured
that, because no model here has ever seen a ransomware label (`docs/limitations.md` §1).
If ROC-AUC comes back near 0.5, stages C and D are pointless and that is the paper's
headline finding. If it comes back near 0.99, the interesting question becomes whether
it survives the family, temporal and unseen-family splits.

Ensembles, five seeds, statistical tests and SHAP are stages C and D.

Run:
    python -m training.research.stage_b --sample 40000 --no-tabnet
    python -m training.research.stage_b --scenario random --seed 0
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.research import models as models_module
from training.research.dataset import (
    REPORT_DIR,
    SCENARIOS,
    TABLE_PATH,
    build,
    load_table,
)
from training.research.metrics import (
    TARGET_FPRS,
    evaluate_at_operating_points,
    mean_prediction_time_ms,
    metric_set,
)

DEFAULT_OUT = REPORT_DIR / "stage_b.json"


def run_one(
    frame,
    scenario: str,
    seed: int,
    with_tabnet: bool = True,
) -> dict[str, Any]:
    partition = build(frame, scenario, seed)
    labels = frame["label"].to_numpy().astype(int)

    preprocessor = models_module.fit_preprocessor(frame, partition.train)
    sets = {}
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        sets[name] = (models_module.transform(preprocessor, frame, index), labels[index])

    result: dict[str, Any] = {
        "scenario": scenario,
        "seed": seed,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "partition": partition.describe(frame),
        "preprocessor": {
            # ADR 0004: features constant across *this* training split are replaced with
            # the training constant before either model sees the row. On the Phase 1
            # table all four EMBER-unreconstructable features are still constant, so this
            # should list them -- and if it ever lists more, a split has gone wrong.
            "degenerate_features": list(preprocessor.degenerate_features()),
        },
        "models": {},
    }

    names = ["xgboost"] + (["tabnet"] if with_tabnet else [])
    for name in names:
        print(f"  training {name} on {len(sets['train'][0]):,} rows ...", flush=True)
        fitted = models_module.fit_and_calibrate(
            name,
            sets["train"][0],
            sets["train"][1],
            sets["val_a"][0],
            sets["val_a"][1],
            seed,
        )
        proba_val_b = fitted.proba(sets["val_b"][0])
        proba_test = fitted.proba(sets["test"][0])
        raw_test = fitted.raw_proba(sets["test"][0])

        entry: dict[str, Any] = dict(fitted.info)
        entry["name"] = name
        # Both reported: calibration should not move ranking metrics much, and a large
        # gap between them is evidence the calibrator is doing something it should not.
        entry["test_uncalibrated"] = metric_set(sets["test"][1], raw_test)
        entry["operating_points"] = evaluate_at_operating_points(
            sets["val_b"][1], proba_val_b, sets["test"][1], proba_test, TARGET_FPRS
        )
        entry["val_b_calibrated"] = metric_set(sets["val_b"][1], proba_val_b)
        entry["timing"] = mean_prediction_time_ms(fitted.proba, sets["test"][0])
        result["models"][name] = entry
        print(
            f"    {name}: test ROC-AUC "
            f"{entry['operating_points']['default']['test']['roc_auc']:.4f}  "
            f"PR-AUC {entry['operating_points']['default']['test']['pr_auc']:.4f}  "
            f"({entry['fit_seconds']}s, calibration {fitted.calibration_method})",
            flush=True,
        )
    return result


def _print(result: dict[str, Any]) -> None:
    part = result["partition"]
    print(
        f"\n{result['scenario']} / seed {result['seed']}: "
        f"train {part['train']['rows']:,} ({part['train']['ransomware']:,} pos)  "
        f"val_a {part['val_a']['rows']:,}  val_b {part['val_b']['rows']:,}  "
        f"test {part['test']['rows']:,} ({part['test']['ransomware']:,} pos)"
    )
    print(f"Neutralised (constant in train): {result['preprocessor']['degenerate_features']}\n")

    for name, entry in result["models"].items():
        cal = entry["calibration"]
        print(f"--- {name} ---")
        print(
            f"  fit {entry['fit_seconds']}s on {entry['fit_rows']:,} rows"
            f"   class handling: {entry['class_handling']}"
        )
        print(
            f"  calibration: {cal['method']} ({cal['selection']})"
            + (f"  cv_brier={cal['cv_brier']}" if cal["cv_brier"] else "")
        )
        print(f"  prediction: {entry['timing']['per_vector_ms']:.4f} ms per vector")
        header = (
            f"  {'operating point':<22}{'thr':>9}{'recall':>9}{'prec':>9}"
            f"{'F1':>9}{'FPR':>10}{'FNR':>9}{'ROC':>8}{'PR':>8}"
        )
        print(header)
        for key, block in entry["operating_points"].items():
            m = block["test"]
            thr = block["tuning"]["threshold"] if "tuning" in block else m["threshold"]
            met = ""
            if "tuning" in block and not block["tuning"]["target_met"]:
                met = "  (target NOT met)"
            print(
                f"  {key:<22}{thr:>9.4f}{m['recall']:>9.4f}{m['precision']:>9.4f}"
                f"{m['f1']:>9.4f}{m['false_positive_rate']:>10.5f}"
                f"{m['false_negative_rate']:>9.4f}"
                f"{(m['roc_auc'] or float('nan')):>8.4f}{(m['pr_auc'] or float('nan')):>8.4f}{met}"
            )
            if "tuning" in block:
                print(
                    f"      tuned on val_b: FPR {block['tuning']['val_fpr']:.5f} "
                    f"TPR {block['tuning']['val_tpr']:.4f}"
                )
        m = entry["operating_points"]["default"]["test"]
        print(f"  confusion at 0.5: TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}")
        print(
            f"  uncalibrated test ROC-AUC {entry['test_uncalibrated']['roc_auc']:.4f} "
            f"vs calibrated {m['roc_auc']:.4f}\n"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 stage B: base models on one split.")
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--scenario", default="random", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument(
        "--no-tabnet",
        action="store_true",
        help="XGBoost only -- the fast first look, since TabNet dominates the runtime",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    frame = load_table(args.table, sample=args.sample)
    print(
        f"Table: {len(frame):,} rows "
        f"({int((frame['label'] == 0).sum()):,} benign / "
        f"{int((frame['label'] == 1).sum()):,} ransomware)"
    )
    result = run_one(frame, args.scenario, args.seed, with_tabnet=not args.no_tabnet)
    _print(result)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
