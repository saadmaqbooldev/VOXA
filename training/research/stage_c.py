"""Fix-plan Phase 3, stage C: the three ensembles on one split.

Extends stage B rather than replacing it: the same two base models, the same four-way
split, now combined three ways and thresholded at three operating points.

The question this stage answers is narrower than stage B's but matters for the paper's
claim. Stage B measured XGBoost at test PR-AUC 0.9764 and TabNet at 0.9197 on the random
split, so an ensemble has to justify its existence against a single model that is already
strong. A plain average of a strong and a weak ranker is usually *worse* than the strong
one alone, and reporting that is the point of including it as a baseline.

Run:
    python -m training.research.stage_c --sample 40000
    python -m training.research.stage_c
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from training.research import ensembles as ens
from training.research import models as models_module
from training.research.dataset import REPORT_DIR, SCENARIOS, TABLE_PATH, build, load_table
from training.research.metrics import TARGET_FPRS, evaluate_at_operating_points

DEFAULT_OUT = REPORT_DIR / "stage_c.json"


def run_one(frame, scenario: str, seed: int) -> dict[str, Any]:
    partition = build(frame, scenario, seed)
    labels = frame["label"].to_numpy().astype(int)
    preprocessor = models_module.fit_preprocessor(frame, partition.train)

    sets = {}
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        sets[name] = (models_module.transform(preprocessor, frame, index), labels[index])

    fitted: dict[str, models_module.Fitted] = {}
    singles: dict[str, Any] = {}
    proba = {"val_b": {}, "test": {}}
    for name in ("xgboost", "tabnet"):
        print(f"  training {name} on {len(sets['train'][0]):,} rows ...", flush=True)
        model = models_module.fit_and_calibrate(
            name,
            sets["train"][0],
            sets["train"][1],
            sets["val_a"][0],
            sets["val_a"][1],
            seed,
        )
        fitted[name] = model
        proba["val_b"][name] = model.proba(sets["val_b"][0])
        proba["test"][name] = model.proba(sets["test"][0])
        entry = dict(model.info)
        entry["operating_points"] = evaluate_at_operating_points(
            sets["val_b"][1],
            proba["val_b"][name],
            sets["test"][1],
            proba["test"][name],
            TARGET_FPRS,
        )
        singles[name] = entry
        print(
            f"    {name}: test PR-AUC "
            f"{entry['operating_points']['default']['test']['pr_auc']:.4f} "
            f"({entry['fit_seconds']}s)",
            flush=True,
        )

    built = ens.build_all(
        proba["val_b"]["xgboost"], proba["val_b"]["tabnet"], sets["val_b"][1], seed, TARGET_FPRS
    )
    scored = ens.score_test(
        built, proba["test"]["xgboost"], proba["test"]["tabnet"], sets["test"][1]
    )

    # Test probabilities are kept out of the JSON (68,000 floats x 5 series) but saved
    # alongside it, because stage D's McNemar test and bootstrap CI must operate on the
    # exact same numbers rather than recomputing them and risking a different answer.
    arrays = {f"ensemble_{k}": v["test_proba"] for k, v in scored.items()}
    arrays["xgboost"] = proba["test"]["xgboost"]
    arrays["tabnet"] = proba["test"]["tabnet"]
    arrays["y_test"] = sets["test"][1]

    return {
        "scenario": scenario,
        "seed": seed,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "partition": partition.describe(frame),
        "degenerate_features": list(preprocessor.degenerate_features()),
        "single_models": singles,
        "validation_use": built["validation_use"],
        "ensembles": {
            name: {k: v for k, v in entry.items() if k != "test_proba"}
            for name, entry in scored.items()
        },
        "_arrays": arrays,
    }


def _print(result: dict[str, Any]) -> None:
    use = result["validation_use"]
    print(
        f"\n{result['scenario']} / seed {result['seed']}  |  "
        f"ensemble fitting {use['ensemble_fitting_rows']:,} rows "
        f"({use['ensemble_fitting_positives']} pos), "
        f"threshold tuning {use['threshold_tuning_rows']:,} rows "
        f"({use['threshold_tuning_positives']} pos)\n"
    )
    header = (
        f"{'model / ensemble':<26}{'point':<12}{'thr':>8}{'recall':>9}{'prec':>9}"
        f"{'F1':>9}{'FPR':>10}{'ROC':>8}{'PR':>8}"
    )
    print(header)
    print("-" * len(header))

    def row(label: str, key: str, block: dict) -> None:
        m = block["test"]
        thr = m["threshold"]
        flag = ""
        if "tuning" in block and not block["tuning"].get("target_met", True):
            flag = "  (target NOT met)"
        print(
            f"{label:<26}{key:<12}{thr:>8.4f}{m['recall']:>9.4f}{m['precision']:>9.4f}"
            f"{m['f1']:>9.4f}{m['false_positive_rate']:>10.5f}"
            f"{(m['roc_auc'] or float('nan')):>8.4f}{(m['pr_auc'] or float('nan')):>8.4f}{flag}"
        )

    for name, entry in result["single_models"].items():
        for key, block in entry["operating_points"].items():
            row(name, key, block)
    for name, entry in result["ensembles"].items():
        label = name + (f" (w={entry['weight']:.2f})" if entry["weight"] is not None else "")
        for key, block in entry["operating_points"].items():
            row(label, key, block)

    weighted = result["ensembles"]["weighted"]["info"].get("weight_selection", {})
    if weighted:
        print(
            f"\nweight selection: {weighted['weight']:.2f} by {weighted['criterion']}; "
            f"{weighted['tied_weights']} of {len(ens.WEIGHT_GRID)} weights tied "
            f"({weighted['tie_break']})"
        )
    meta = result["ensembles"]["stacking"]["info"].get("meta_model", {})
    if meta:
        c = meta["coefficients"]
        print(
            f"stacking meta-model: xgboost {c['xgboost']:+.3f}, tabnet {c['tabnet']:+.3f}, "
            f"intercept {c['intercept']:+.3f}; fitted on {meta['rows']:,} rows "
            f"({meta['positives']} pos)"
        )

    best_single = max(
        result["single_models"],
        key=lambda n: result["single_models"][n]["operating_points"]["default"]["test"]["pr_auc"],
    )
    best_single_pr = result["single_models"][best_single]["operating_points"]["default"]["test"][
        "pr_auc"
    ]
    print(f"\nbest single model by test PR-AUC: {best_single} ({best_single_pr:.4f})")
    for name, entry in result["ensembles"].items():
        pr = entry["operating_points"]["default"]["test"]["pr_auc"]
        verdict = "beats" if pr > best_single_pr else "does NOT beat"
        print(f"  {name:<10} PR-AUC {pr:.4f}  {verdict} the best single model")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 stage C: ensembles on one split.")
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--scenario", default="random", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    frame = load_table(args.table, sample=args.sample)
    print(f"Table: {len(frame):,} rows " f"({int((frame['label'] == 1).sum()):,} ransomware)")
    result = run_one(frame, args.scenario, args.seed)
    _print(result)

    arrays = result.pop("_arrays")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    npz_path = args.out.with_suffix(".npz")
    np.savez_compressed(npz_path, **arrays)
    print(f"\nWrote {args.out}")
    print(f"Wrote {npz_path} (test probabilities, for stage D's statistics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
