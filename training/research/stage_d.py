"""Fix-plan Phase 3, stage D: five seeds, four scenarios, statistics and attribution.

This is the stage that produces the numbers a paper can print. Stages B and C measured
one split each; a single split cannot distinguish a real effect from a lucky partition,
which is exactly the criticism `docs/limitations.md` section 10 records against the
existing evaluation.

What this runner does per (scenario, seed):

  1. builds the four-way partition and fits the shipped preprocessor on train only;
  2. trains and calibrates XGBoost and TabNet;
  3. fits the three ensembles on the first half of `val_b`, thresholds on the second;
  4. scores test exactly once at three operating points;
  5. computes TreeSHAP for XGBoost and attention masks for TabNet on a shared row sample.

Then, per scenario, across seeds:

  - mean +/- sample SD for every headline metric;
  - an exact McNemar test and a paired bootstrap CI for the F1 difference between the
    best ensemble and the best single model;
  - Spearman rank stability of the SHAP ranking.

**The best single model and the best ensemble are chosen on validation, never on test.**
Stage C's printout ranked them by test PR-AUC, which is fine as reporting but would be a
test-informed choice if a statistical test were then built on it. Here the pair that
McNemar and the bootstrap compare is selected by PR-AUC on the threshold-tuning half of
`val_b` -- out-of-sample for the base models, the calibrators, the blend weight and the
meta-model alike. Both selections are recorded so a reader can see whether they agree.

Cost. TabNet dominates: stage C measured 176.66 s for one fit on 204,382 rows. Twenty
fits is roughly an hour. `--no-tabnet` gives a ten-minute pass that exercises every code
path except TabNet itself, and the JSON is rewritten after every run so a crash at run
18 does not lose runs 1-17.

Run:
    python -m training.research.stage_d --sample 40000 --seeds 0 1 --no-tabnet
    python -m training.research.stage_d --scenarios random family temporal unseen_family
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from training.research import ensembles as ens
from training.research import explain as expl
from training.research import models as models_module
from training.research import statistics as stats
from training.research.dataset import (
    REPORT_DIR,
    SCENARIOS,
    SEEDS,
    TABLE_PATH,
    SplitNotPossible,
    build,
    load_table,
)
from training.research.metrics import (
    TARGET_FPRS,
    evaluate_at_operating_points,
    mean_prediction_time_ms,
    metric_set,
    summarise_across_seeds,
)
from voxa.core.features.spec import FEATURE_NAMES

DEFAULT_OUT = REPORT_DIR / "stage_d.json"

#: Metrics aggregated across seeds. Chosen before any run: PR-AUC because of the 1.57%
#: positive rate, FPR because it is the deployment constraint, and F1 because it is what
#: the statistical tests compare.
HEADLINE = ("roc_auc", "pr_auc", "recall", "precision", "f1", "false_positive_rate")


def ablate(matrix: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Remove a feature's signal without touching the frozen 23-feature contract.

    Setting a *scaled* column to 0.0 substitutes that feature's training mean for every
    row -- exactly the mechanism ADR 0004 documents, since `StandardScaler` stores the
    mean in `mean_`. The model still receives 23 columns in the frozen order, so nothing
    in `spec.py` moves and no bundle becomes incompatible; the column simply carries no
    information. Dropping the column instead would change the contract and would need
    the operator's agreement under ADR A-1.

    This exists for one reason: `timedatestamp` landed in the top 5 SHAP features of
    every scenario, and a PE compile timestamp is dataset provenance rather than
    ransomware behaviour. How much performance depends on it is a measurable quantity,
    not a matter of opinion.
    """
    unknown = [name for name in feature_names if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"not features in the frozen contract: {unknown}")
    out = matrix.copy()
    for name in feature_names:
        out[:, list(FEATURE_NAMES).index(name)] = 0.0
    return out


def _systems(singles: dict[str, Any], ensembles: dict[str, Any]) -> dict[str, Any]:
    out = {name: entry for name, entry in singles.items()}
    out.update({f"ensemble_{name}": entry for name, entry in ensembles.items()})
    return out


def run_one(
    frame,
    scenario: str,
    seed: int,
    with_tabnet: bool = True,
    explain: bool = True,
    ablated: tuple[str, ...] = (),
) -> dict[str, Any]:
    partition = build(frame, scenario, seed)
    labels = frame["label"].to_numpy().astype(int)
    preprocessor = models_module.fit_preprocessor(frame, partition.train)

    sets = {}
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        matrix = models_module.transform(preprocessor, frame, index)
        if ablated:
            matrix = ablate(matrix, list(ablated))
        sets[name] = (matrix, labels[index])

    names = ["xgboost"] + (["tabnet"] if with_tabnet else [])
    fitted: dict[str, models_module.Fitted] = {}
    singles: dict[str, Any] = {}
    proba: dict[str, dict[str, np.ndarray]] = {"val_b": {}, "test": {}}
    attribution: dict[str, Any] = {}

    explain_index = expl.sample_rows(len(sets["test"][0]), seed=seed)
    for name in names:
        print(f"    training {name} on {len(sets['train'][0]):,} rows ...", flush=True)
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
        entry["val_b"] = metric_set(sets["val_b"][1], proba["val_b"][name])
        entry["timing"] = mean_prediction_time_ms(model.proba, sets["test"][0])
        singles[name] = entry

        if explain:
            try:
                found = expl.explain_fitted(name, model.model, sets["test"][0][explain_index])
                attribution[name] = {
                    key: (value.tolist() if isinstance(value, np.ndarray) else value)
                    for key, value in found.items()
                }
                attribution[name]["top"] = expl.top_features(found["mean_abs"], list(FEATURE_NAMES))
            except Exception as error:  # pragma: no cover - reported, never fatal
                attribution[name] = {"error": f"{type(error).__name__}: {error}"}

    result: dict[str, Any] = {
        "scenario": scenario,
        "seed": seed,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "partition": partition.describe(frame),
        "degenerate_features": list(preprocessor.degenerate_features()),
        "ablated_features": list(ablated),
        "single_models": singles,
        "attribution": attribution,
        "explain_rows": int(len(explain_index)),
    }

    if not with_tabnet:
        result["ensembles"] = {}
        result["note"] = "--no-tabnet: there is only one base model, so no ensemble exists"
        result["_probabilities"] = {
            "y_test": sets["test"][1],
            **{f"test_{k}": v for k, v in proba["test"].items()},
        }
        return result

    built = ens.build_all(
        proba["val_b"]["xgboost"], proba["val_b"]["tabnet"], sets["val_b"][1], seed, TARGET_FPRS
    )
    scored = ens.score_test(
        built, proba["test"]["xgboost"], proba["test"]["tabnet"], sets["test"][1]
    )

    # The same deterministic halving build_all used, recomputed so the validation-only
    # selection below is measured on rows that are out-of-sample for every ensemble.
    _fit_idx, thr_idx = ens.split_tuning_half(len(sets["val_b"][1]), seed)
    y_thr = sets["val_b"][1][thr_idx]
    for name, entry in scored.items():
        combined = built["ensembles"][name]["_object"].combine(
            proba["val_b"]["xgboost"][thr_idx], proba["val_b"]["tabnet"][thr_idx]
        )
        entry["val_b_tuning_half"] = metric_set(y_thr, combined)

    result["validation_use"] = built["validation_use"]
    result["ensembles"] = {
        name: {k: v for k, v in entry.items() if k != "test_proba"}
        for name, entry in scored.items()
    }
    result["_probabilities"] = {
        "y_test": sets["test"][1],
        **{f"test_{k}": v for k, v in proba["test"].items()},
        **{f"test_ensemble_{k}": v["test_proba"] for k, v in scored.items()},
    }
    result["selection"] = _select(singles, scored)
    result["comparison"] = _compare(
        sets["test"][1], result["_probabilities"], result["selection"], singles, scored
    )
    return result


def _select(singles: dict[str, Any], scored: dict[str, Any]) -> dict[str, Any]:
    """Pick the pair the statistical tests compare, on validation only."""

    def val_pr(entry: dict, key: str) -> float:
        value = entry[key]["pr_auc"]
        return float("-inf") if value is None else float(value)

    best_single = max(singles, key=lambda n: val_pr(singles[n], "val_b"))
    best_ensemble = max(scored, key=lambda n: val_pr(scored[n], "val_b_tuning_half"))

    def test_pr(entry: dict) -> float:
        value = entry["operating_points"]["default"]["test"]["pr_auc"]
        return float("-inf") if value is None else float(value)

    return {
        "criterion": "PR-AUC on validation (val_b for single models, its threshold-tuning "
        "half for ensembles); test is never consulted for this choice",
        "best_single": best_single,
        "best_single_val_pr_auc": val_pr(singles[best_single], "val_b"),
        "best_ensemble": best_ensemble,
        "best_ensemble_val_pr_auc": val_pr(scored[best_ensemble], "val_b_tuning_half"),
        "would_have_been_chosen_on_test": {
            "best_single": max(singles, key=lambda n: test_pr(singles[n])),
            "best_ensemble": max(scored, key=lambda n: test_pr(scored[n])),
        },
    }


def _compare(
    y_test: np.ndarray,
    probabilities: dict[str, np.ndarray],
    selection: dict[str, Any],
    singles: dict[str, Any],
    scored: dict[str, Any],
) -> dict[str, Any]:
    """Exact McNemar plus a paired bootstrap CI, at each operating point."""
    single = selection["best_single"]
    ensemble = selection["best_ensemble"]
    proba_single = probabilities[f"test_{single}"]
    proba_ensemble = probabilities[f"test_ensemble_{ensemble}"]

    out: dict[str, Any] = {
        "a": f"ensemble_{ensemble}",
        "b": single,
        "points": {},
    }
    for key in singles[single]["operating_points"]:
        thr_a = scored[ensemble]["operating_points"][key]["test"]["threshold"]
        thr_b = singles[single]["operating_points"][key]["test"]["threshold"]
        out["points"][key] = {
            "thresholds": {"a": thr_a, "b": thr_b},
            "mcnemar": stats.mcnemar_exact(
                y_test,
                (proba_ensemble >= thr_a).astype(int),
                (proba_single >= thr_b).astype(int),
            ),
            "bootstrap_f1": stats.bootstrap_metric_difference(
                y_test, proba_ensemble, proba_single, thr_a, thr_b, metric="f1"
            ),
        }
    return out


# ------------------------------------------------------------------ aggregation


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean +/- SD per scenario per system, and SHAP rank stability across seeds."""
    summary: dict[str, Any] = {}
    scenarios = sorted({run["scenario"] for run in runs})
    for scenario in scenarios:
        subset = [r for r in runs if r["scenario"] == scenario]
        systems = _systems(subset[0]["single_models"], subset[0].get("ensembles", {}))
        block: dict[str, Any] = {
            "seeds": [r["seed"] for r in subset],
            "test_rows": [r["partition"]["test"]["rows"] for r in subset],
            "test_positives": [r["partition"]["test"]["ransomware"] for r in subset],
            "systems": {},
        }
        for system in systems:
            per_point: dict[str, Any] = {}
            for point in ("default", *(f"fpr_{t:g}" for t in TARGET_FPRS)):
                values: dict[str, Any] = {}
                for metric in HEADLINE:
                    series = []
                    for run in subset:
                        entry = run["single_models"].get(system) or run.get("ensembles", {}).get(
                            system.removeprefix("ensemble_")
                        )
                        if not entry:
                            continue
                        series.append(entry["operating_points"][point]["test"][metric])
                    values[metric] = summarise_across_seeds(series)
                per_point[point] = values
            block["systems"][system] = per_point
        block["shap_rank_stability"] = _stability(subset)
        block["comparisons"] = [
            {"seed": r["seed"], **r["comparison"]} for r in subset if "comparison" in r
        ]
        summary[scenario] = block
    return summary


def _stability(subset: list[dict[str, Any]]) -> dict[str, Any]:
    importances = {
        run["seed"]: run["attribution"]["xgboost"]["mean_abs"]
        for run in subset
        if "xgboost" in run.get("attribution", {}) and "mean_abs" in run["attribution"]["xgboost"]
    }
    if len(importances) < 2:
        return {"note": "needs at least two seeds with attribution"}
    return stats.rank_stability(importances, list(FEATURE_NAMES))


# --------------------------------------------------------------------- printing


def _print_run(run: dict[str, Any]) -> None:
    part = run["partition"]
    print(
        f"  {run['scenario']} / seed {run['seed']}: train {part['train']['rows']:,} "
        f"({part['train']['ransomware']} pos)  test {part['test']['rows']:,} "
        f"({part['test']['ransomware']} pos)"
    )
    for system, entry in _systems(run["single_models"], run.get("ensembles", {})).items():
        m = entry["operating_points"]["default"]["test"]
        print(
            f"    {system:<20} PR {(m['pr_auc'] or float('nan')):.4f}  "
            f"F1 {m['f1']:.4f}  recall {m['recall']:.4f}  FPR {m['false_positive_rate']:.5f}"
        )
    if "comparison" in run:
        point = run["comparison"]["points"]["default"]
        mc, bs = point["mcnemar"], point["bootstrap_f1"]
        print(
            f"    {run['comparison']['a']} vs {run['comparison']['b']} at 0.5: "
            f"McNemar p={mc['p_value']:.4g} ({mc['discordant']} discordant), "
            f"F1 diff {bs['observed_difference']:+.4f} "
            f"95% CI [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]"
            f"{'' if bs['ci_excludes_zero'] else '  (CI contains 0)'}"
        )


def _print_summary(summary: dict[str, Any]) -> None:
    for scenario, block in summary.items():
        print(f"\n=== {scenario}: {len(block['seeds'])} seed(s) {block['seeds']} ===")
        header = f"{'system':<22}{'PR-AUC':>22}{'F1':>22}{'FPR':>24}"
        print(header)
        print("-" * len(header))
        for system, points in block["systems"].items():
            values = points["default"]

            def cell(metric: str, width: int = 22, values: dict = values) -> str:
                summarised = values[metric]
                if summarised["mean"] is None:
                    return "n/a".rjust(width)
                if summarised["sd"] is None:
                    return f"{summarised['mean']:.4f} (1 seed)".rjust(width)
                return f"{summarised['mean']:.4f} +/- {summarised['sd']:.4f}".rjust(width)

            print(f"{system:<22}{cell('pr_auc')}{cell('f1')}{cell('false_positive_rate', 24)}")

        stability = block["shap_rank_stability"]
        if "mean_spearman" in stability and stability["mean_spearman"] is not None:
            print(
                f"\nSHAP rank stability: mean Spearman {stability['mean_spearman']:.4f} "
                f"(min {stability['min_spearman']:.4f}); top-{stability['top_k']} in every "
                f"seed: {', '.join(stability['top_k_in_every_seed']) or 'none'}; "
                f"top-{stability['top_k']} stability "
                f"{(stability['top_k_stability'] or 0):.2f}"
            )
        else:
            print(f"\nSHAP rank stability: {stability.get('note')}")


def _serialisable(run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in run.items() if k != "_probabilities"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3 stage D: five seeds, statistics and attribution."
    )
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--no-tabnet", action="store_true", help="XGBoost only; the fast pass")
    parser.add_argument("--no-explain", action="store_true", help="skip SHAP and masks")
    parser.add_argument(
        "--ablate",
        nargs="+",
        default=[],
        metavar="FEATURE",
        help="neutralise these features (substitute their training mean) to measure how "
        "much performance depends on them; the frozen 23-column contract is unchanged",
    )
    parser.add_argument(
        "--save-arrays",
        action="store_true",
        help="also write every run's test probabilities (large; statistics are computed "
        "in-process either way)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    frame = load_table(args.table, sample=args.sample)
    print(
        f"Table: {len(frame):,} rows "
        f"({int((frame['label'] == 1).sum()):,} ransomware)\n"
        f"Plan: {len(args.scenarios)} scenario(s) x {len(args.seeds)} seed(s) = "
        f"{len(args.scenarios) * len(args.seeds)} run(s)"
        + ("  [XGBoost only]" if args.no_tabnet else "")
    )
    if args.ablate:
        print(f"Ablated (training mean substituted): {', '.join(args.ablate)}")

    runs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    arrays: dict[str, np.ndarray] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for scenario in args.scenarios:
        for seed in args.seeds:
            print(f"\n[{len(runs) + len(skipped) + 1}] {scenario} seed {seed}", flush=True)
            try:
                run = run_one(
                    frame,
                    scenario,
                    seed,
                    with_tabnet=not args.no_tabnet,
                    explain=not args.no_explain,
                    ablated=tuple(args.ablate),
                )
            except SplitNotPossible as error:
                # A refused split is a result, not a crash: it says this corpus cannot
                # support that scenario, which belongs in the paper.
                print(f"    SKIPPED: {error}")
                skipped.append({"scenario": scenario, "seed": seed, "reason": str(error)})
                continue
            _print_run(run)
            if args.save_arrays:
                for key, value in run["_probabilities"].items():
                    arrays[f"{scenario}_{seed}_{key}"] = value
            runs.append(run)
            # Rewritten after every run so an interrupted hour is not a lost hour.
            args.out.write_text(
                json.dumps(
                    {
                        "status": "partial",
                        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "runs": [_serialisable(r) for r in runs],
                        "skipped": skipped,
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

    if not runs:
        print("\nNo run completed; nothing to aggregate.")
        return 1

    summary = aggregate(runs)
    _print_summary(summary)

    args.out.write_text(
        json.dumps(
            {
                "status": "complete",
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "table_rows": int(len(frame)),
                "table_positives": int((frame["label"] == 1).sum()),
                "sample": args.sample,
                "scenarios": args.scenarios,
                "seeds": args.seeds,
                "with_tabnet": not args.no_tabnet,
                "ablated_features": args.ablate,
                "summary": summary,
                "runs": [_serialisable(r) for r in runs],
                "skipped": skipped,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {args.out}")
    if args.save_arrays and arrays:
        npz_path = args.out.with_suffix(".npz")
        np.savez_compressed(npz_path, **arrays)
        print(f"Wrote {npz_path}")
    if skipped:
        print(f"{len(skipped)} run(s) skipped as impossible; recorded in the JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
