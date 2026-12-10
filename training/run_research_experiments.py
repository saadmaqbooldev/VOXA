"""Phase 5 step 1: run the whole research pipeline end to end with fixed seeds.

The fix plan asks for **one** script that reproduces Phases 1-3 and leaves every metric
on disk as CSV and JSON, so the numbers in a paper can be traced to a command rather than
to a terminal scrollback. That is what this is.

It does not reimplement anything. Each stage already has a tested entry point, and this
module calls those `main()` functions in order with explicit arguments, so there is
exactly one definition of how the dataset is built and how a model is fitted. A second
implementation here would be a second thing to keep in sync, which is the defect
Decision 5 was created to fix.

Stages, in dependency order:

1. `training.data.ember_ransomware --stage build`   -- stream EMBER, write the raw table
2. `training.data.ember_ransomware --stage curate`  -- dedup, holdout, write the doc
3. `training.research.dataset`                      -- the four split scenarios
4. `training.research.stage_c`                      -- ensembles on one split
5. `training.research.stage_d`                      -- 4 scenarios x 5 seeds + statistics
6. `training.research.stage_d --ablate timedatestamp` -- the attribution ablation

Stage 1 is the expensive one (~35 min: a single streaming pass over a 1 GB bz2 archive)
and stage 5 the longest (~65 min: 20 model fits, of which 20 are TabNet). `--skip-build`
reuses the parquet already on disk, which is the normal way to re-run the analysis without
paying for the extraction again. `--smoke` runs the whole chain on a sample in a few
minutes and writes to separate paths, so the real artifacts are never overwritten by a
test run.

Every stage writes its own JSON (the stages already did this). What this script adds:

- `reports/research/experiments_manifest.json` -- what ran, in what order, how long each
  stage took, with the git commit and the exact argv for every stage.
- `reports/research/*.csv` -- the flat tables the fix plan asks for, extracted from the
  stage JSON so a paper can read them without parsing nested structures.

Run:
    python -m training.run_research_experiments --smoke
    python -m training.run_research_experiments --skip-build
    python -m training.run_research_experiments
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "reports" / "research"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

MANIFEST_PATH = REPORT_DIR / "experiments_manifest.json"

#: Fixed so a re-run reproduces the paper. `training.research.dataset.SEEDS` is the
#: single source for the seed list; it is imported rather than restated.
from training.research.dataset import SEEDS  # noqa: E402


def _git_commit() -> str:
    """The commit every number in this run should be attributed to.

    Reported with a `-dirty` suffix rather than silently, because a number produced from
    uncommitted code cannot be reproduced from the commit alone and a paper should say so.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):  # pragma: no cover - no git present
        return "unknown"
    return f"{head}-dirty" if dirty else head


def _run_stage(name: str, entry: Any, argv: list[str]) -> dict[str, Any]:
    """Call one stage's `main()` and time it.

    A non-zero return is raised rather than collected: the stages depend on each other,
    so continuing after a failure would produce a manifest describing results that were
    never computed.
    """
    print(f"\n=== {name} ===", flush=True)
    print(f"    argv: {argv}", flush=True)
    started = time.monotonic()
    code = entry(argv)
    elapsed = time.monotonic() - started
    if code != 0:
        raise SystemExit(f"stage {name!r} failed with exit code {code}")
    print(f"    {name}: {elapsed:.1f}s", flush=True)
    return {"stage": name, "argv": argv, "seconds": round(elapsed, 2), "exit_code": code}


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    """Deliberately hand-rolled rather than `csv` or `pandas`: these tables are small,
    numeric and quote-free, and a dependency-free writer keeps this script importable
    even when the heavier stages cannot load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    lines += [",".join("" if v is None else str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # `relative_to` raises when the path is relative or outside the repo, which any
    # caller passing --out-dir can easily produce. A progress line must never be the
    # thing that kills a two-hour run, so fall back to the path as given.
    try:
        shown: Path | str = path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = path
    print(f"    wrote {shown} ({len(rows)} rows)")


def export_csv_tables(stage_d_path: Path, out_dir: Path, suffix: str = "") -> list[str]:
    """Flatten the stage D JSON into the CSVs the fix plan asks for.

    Written against the real schema rather than an assumed one: stage D nests as
    `summary[scenario]["systems"][system][operating_point][metric] -> {mean, sd, n,
    min, max}`, and reports three operating points (`default`, `fpr_0.001`, `fpr_0.01`)
    per system. All three are emitted with the operating point as a column, because
    selecting one here would silently hide the fact that a system's ranking changes
    with the threshold -- which is exactly the finding stage D produced.
    """
    if not stage_d_path.exists():
        print(f"    (no {stage_d_path.name}; skipping CSV export)")
        return []

    data = json.loads(stage_d_path.read_text(encoding="utf-8"))
    written: list[str] = []
    metrics = ("roc_auc", "pr_auc", "recall", "precision", "f1", "false_positive_rate")

    rows: list[list[Any]] = []
    for scenario, block in sorted((data.get("summary") or {}).items()):
        seeds = block.get("seeds") or []
        for system, points in sorted((block.get("systems") or {}).items()):
            for point, stats in sorted(points.items()):
                row: list[Any] = [scenario, system, point, len(seeds)]
                for metric in metrics:
                    entry = stats.get(metric) or {}
                    row += [entry.get("mean"), entry.get("sd")]
                rows.append(row)
    if rows:
        header = ["scenario", "system", "operating_point", "seeds"]
        for metric in metrics:
            header += [f"{metric}_mean", f"{metric}_sd"]
        path = out_dir / f"stage_d_summary{suffix}.csv"
        _write_csv(path, header, rows)
        written.append(path.name)

    # One row per individual fit. A reviewer who doubts a standard deviation wants the
    # five numbers it came from, not the summary of them.
    run_rows: list[list[Any]] = []
    for run in data.get("runs") or []:
        scenario, seed = run.get("scenario"), run.get("seed")
        systems: dict[str, Any] = {}
        for name, block in (run.get("single_models") or {}).items():
            systems[name] = block.get("operating_points") or {}
        for name, block in (run.get("ensembles") or {}).items():
            systems[f"ensemble_{name}"] = block.get("operating_points") or {}
        for system, points in sorted(systems.items()):
            for point, stats in sorted(points.items()):
                if not isinstance(stats, dict):
                    continue
                run_rows.append(
                    [scenario, seed, system, point] + [stats.get(metric) for metric in metrics]
                )
    if run_rows:
        header = ["scenario", "seed", "system", "operating_point", *metrics]
        path = out_dir / f"stage_d_runs{suffix}.csv"
        _write_csv(path, header, run_rows)
        written.append(path.name)

    # SHAP rank stability per scenario. `mean_spearman` and `min_spearman` are taken
    # from the stage's own summary rather than recomputed from `pairwise_spearman`:
    # one definition of a published number, not two that can drift apart.
    shap_rows: list[list[Any]] = []
    rank_rows: list[list[Any]] = []
    for scenario, block in sorted((data.get("summary") or {}).items()):
        shap = block.get("shap_rank_stability") or {}
        shap_rows.append(
            [
                scenario,
                shap.get("mean_spearman"),
                shap.get("min_spearman"),
                shap.get("top_k"),
                "|".join(shap.get("top_k_in_every_seed") or []),
                shap.get("top_k_stability"),
            ]
        )
        for entry in shap.get("features_by_mean_rank") or []:
            rank_rows.append(
                [
                    scenario,
                    entry.get("feature"),
                    entry.get("mean_rank"),
                    entry.get("rank_sd"),
                    entry.get("mean_importance"),
                ]
            )
    if shap_rows:
        path = out_dir / f"shap_stability{suffix}.csv"
        _write_csv(
            path,
            [
                "scenario",
                "mean_spearman",
                "min_spearman",
                "top_k",
                "top_k_in_every_seed",
                "top_k_stability",
            ],
            shap_rows,
        )
        written.append(path.name)
    if rank_rows:
        # The full 23-feature ranking per scenario: what a paper's attribution table
        # prints, and the only place the features that rank *low* are visible.
        path = out_dir / f"feature_ranking{suffix}.csv"
        _write_csv(
            path,
            ["scenario", "feature", "mean_rank", "rank_sd", "mean_importance"],
            rank_rows,
        )
        written.append(path.name)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="reuse the raw parquet already on disk (skips the ~35 min EMBER pass)",
    )
    parser.add_argument(
        "--skip-curate",
        action="store_true",
        help="reuse the curated parquet already on disk",
    )
    parser.add_argument(
        "--no-tabnet",
        action="store_true",
        help="XGBoost only in stage D; roughly 10x faster and the ablation's default",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run every stage on a small sample, writing to _smoke_* paths",
    )
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)

    # Imported here, not at module import: these pull in torch, xgboost and shap, which
    # take seconds to load and are not needed to print --help or to export CSVs.
    from training.data import ember_ransomware
    from training.research import dataset, stage_c, stage_d

    suffix = "_smoke" if args.smoke else ""
    sample = args.sample if args.sample is not None else (5000 if args.smoke else None)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = PROCESSED_DIR / "_smoke_raw.parquet" if args.smoke else None
    final_path = PROCESSED_DIR / "_smoke_final.parquet" if args.smoke else None

    stages: list[dict[str, Any]] = []
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    overall = time.monotonic()

    if not args.skip_build:
        build_argv = ["--stage", "build"]
        if sample is not None:
            build_argv += ["--sample", str(sample)]
        if raw_path is not None:
            build_argv += ["--raw-out", str(raw_path)]
        stages.append(_run_stage("ember_ransomware:build", ember_ransomware.main, build_argv))
    else:
        print("=== ember_ransomware:build SKIPPED (--skip-build) ===")

    if not args.skip_curate:
        curate_argv = ["--stage", "curate"]
        if raw_path is not None:
            curate_argv += ["--raw-out", str(raw_path), "--out", str(final_path)]
            curate_argv += ["--doc", str(REPO_ROOT / "docs" / "_smoke_ransomware_dataset.md")]
        stages.append(_run_stage("ember_ransomware:curate", ember_ransomware.main, curate_argv))
    else:
        print("=== ember_ransomware:curate SKIPPED (--skip-curate) ===")

    stages.append(_run_stage("dataset", dataset.main, []))
    stages.append(_run_stage("stage_c", stage_c.main, []))

    stage_d_out = out_dir / f"stage_d{suffix}.json"
    stage_d_argv = ["--out", str(stage_d_out)]
    if args.no_tabnet:
        stage_d_argv.append("--no-tabnet")
    stages.append(_run_stage("stage_d", stage_d.main, stage_d_argv))

    ablation_out = out_dir / f"stage_d_ablation{suffix}.json"
    stages.append(
        _run_stage(
            "stage_d:ablation",
            stage_d.main,
            ["--ablate", "timedatestamp", "--no-tabnet", "--out", str(ablation_out)],
        )
    )

    print("\n=== exporting CSV tables ===")
    csvs = export_csv_tables(stage_d_out, out_dir, suffix)
    csvs += export_csv_tables(ablation_out, out_dir, f"_ablation{suffix}")

    manifest = {
        "started_at": started_at,
        "total_seconds": round(time.monotonic() - overall, 2),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "seeds": list(SEEDS),
        "sample": sample,
        "smoke": args.smoke,
        "stages": stages,
        "csv_tables": csvs,
        "note": (
            "Every number in docs/research_results.md should be reproducible by running "
            "this script at the recorded git_commit. A '-dirty' suffix on git_commit "
            "means the working tree had uncommitted changes and the run is NOT "
            "reproducible from that commit alone."
        ),
    }
    manifest_path = out_dir / f"experiments_manifest{suffix}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nTotal: {manifest['total_seconds']:.1f}s over {len(stages)} stage(s)")
    print(f"Manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
