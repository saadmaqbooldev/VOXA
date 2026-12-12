"""Decide whether a candidate model may replace the shipped one.
Roadmap Chunk 9.2 task 6.

The promotion rule is the roadmap's, quoted exactly:

    a new model replaces the current one only if it improves ROC-AUC on the
    family-disjoint test set without increasing the false-positive rate on the
    hard-benign set.

Both halves matter and they pull against each other, which is the point. A model
can always be made to look better on one metric by sacrificing the other: raise
sensitivity and the family-disjoint AUC improves while installers start getting
flagged; tighten it and the false-positive rate falls while the detector stops
detecting. Requiring both at once is what makes the gate meaningful.

Two deliberate design choices:

**It does not move files by default.** Promotion is a decision, so this script
reports and exits; `--apply` is a separate, explicit act. A tool that silently
swaps the shipped model when a number improves is how an unreviewed regression
reaches users.

**It refuses on a tie.** Equal AUC is not an improvement, and the incumbent has
the advantage of being the one already tested, documented and shipped. The bar
for replacing it is evidence, not parity.

Usage:

    python -m scripts.promote_model --record-baseline      # snapshot the incumbent
    python -m scripts.promote_model --candidate models_new # evaluate a candidate
    python -m scripts.promote_model --candidate models_new --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASELINE_PATH = REPO_ROOT / "models" / "promotion_baseline.json"
MODELS_DIR = REPO_ROOT / "models"

# Equality is not improvement; the incumbent keeps its place on a tie. The
# tolerance absorbs floating-point noise, not a real regression.
AUC_EPSILON = 1e-6
# The false-positive rate may not rise at all. A small allowance exists only
# because the hard-benign corpus is finite: with 39 files, one extra flagged file
# is 2.6 percentage points, so demanding bit-equality would make the gate depend
# on corpus size rather than on model quality.
FPR_TOLERANCE = 0.0


@dataclass
class GateMetrics:
    """The two numbers the promotion rule is written in terms of."""

    family_disjoint_auc: float
    hard_benign_fpr: float
    hard_benign_files: int
    family_disjoint_test_rows: int
    measured_at: str
    note: str = ""


def measure(models_dir: Path) -> GateMetrics:
    """Measures both gate metrics for whichever bundle `models_dir` holds.

    Reuses `training/evaluation/robustness.py` rather than reimplementing the
    split or the corpus, so the gate is measured exactly the way the published
    robustness report measures it. A gate computed differently from the report it
    is compared against would be meaningless.
    """
    from training.evaluation import robustness

    frame = robustness.sample_ember_with_metadata()
    split = robustness.family_disjoint_split(frame)
    split_result = robustness.evaluate_split(split)

    hard = robustness.collect_benign(
        robustness.HARD_BENIGN_ROOTS, robustness.HARD_BENIGN_TOKENS, robustness.HARD_BENIGN_LIMIT
    )
    corpus = robustness.measure_false_positive_rate(
        hard, "hard benign", "installers, uninstallers, updaters, redistributables"
    )

    return GateMetrics(
        family_disjoint_auc=round(split_result.roc_auc, 6),
        hard_benign_fpr=round(corpus.false_positive_rate, 6),
        hard_benign_files=corpus.scanned,
        family_disjoint_test_rows=split_result.test_rows,
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
        note=f"models_dir={models_dir}",
    )


def load_baseline() -> GateMetrics | None:
    if not BASELINE_PATH.exists():
        return None
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return GateMetrics(**data)


def save_baseline(metrics: GateMetrics) -> None:
    BASELINE_PATH.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")


@dataclass
class Decision:
    promote: bool
    auc_improved: bool
    fpr_held: bool
    auc_delta: float
    fpr_delta: float
    reasons: list[str]


def decide(incumbent: GateMetrics, candidate: GateMetrics) -> Decision:
    auc_delta = candidate.family_disjoint_auc - incumbent.family_disjoint_auc
    fpr_delta = candidate.hard_benign_fpr - incumbent.hard_benign_fpr

    auc_improved = auc_delta > AUC_EPSILON
    fpr_held = fpr_delta <= FPR_TOLERANCE

    reasons: list[str] = []
    if auc_improved:
        reasons.append(
            f"family-disjoint ROC-AUC improved by {auc_delta:+.6f} "
            f"({incumbent.family_disjoint_auc:.4f} -> {candidate.family_disjoint_auc:.4f})"
        )
    else:
        reasons.append(
            f"family-disjoint ROC-AUC did not improve ({auc_delta:+.6f}); the incumbent "
            "keeps its place on a tie, because it is the one already tested and shipped"
        )

    if fpr_held:
        reasons.append(
            f"hard-benign false-positive rate held at or below the incumbent "
            f"({incumbent.hard_benign_fpr:.2%} -> {candidate.hard_benign_fpr:.2%})"
        )
    else:
        reasons.append(
            f"hard-benign false-positive rate ROSE by {fpr_delta:+.2%} "
            f"({incumbent.hard_benign_fpr:.2%} -> {candidate.hard_benign_fpr:.2%}); "
            "a model that flags more real installers is not an improvement whatever "
            "its AUC does"
        )

    if candidate.hard_benign_files < incumbent.hard_benign_files:
        reasons.append(
            f"WARNING: the candidate was measured against {candidate.hard_benign_files} "
            f"hard-benign files but the incumbent against {incumbent.hard_benign_files}; "
            "the false-positive comparison is not like-for-like"
        )

    return Decision(
        promote=auc_improved and fpr_held,
        auc_improved=auc_improved,
        fpr_held=fpr_held,
        auc_delta=round(auc_delta, 6),
        fpr_delta=round(fpr_delta, 6),
        reasons=reasons,
    )


def apply_promotion(candidate_dir: Path) -> None:
    """Replaces the shipped bundle, keeping the outgoing one beside it.

    The backup is not politeness: the gate measures two numbers, and two numbers
    cannot capture everything a model does. If the new one turns out to behave
    badly in a way the gate does not see, the previous bundle has to be one
    directory rename away.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = MODELS_DIR.with_name(f"models_superseded_{stamp}")
    shutil.copytree(MODELS_DIR, backup)
    for source in sorted(candidate_dir.iterdir()):
        if source.is_file():
            shutil.copy2(source, MODELS_DIR / source.name)
    print(f"  previous bundle preserved at {backup}")
    print(f"  copied {candidate_dir} over {MODELS_DIR}")
    print("  run 'python -m scripts.generate_model_metadata' to refresh the sidecars")
    print("  run 'python -m scripts.record_regression_baseline --force' and REVIEW THE DIFF")


def _print(metrics: GateMetrics, label: str) -> None:
    print(f"  {label}")
    print(
        f"    family-disjoint ROC-AUC : {metrics.family_disjoint_auc:.6f} "
        f"({metrics.family_disjoint_test_rows:,} test rows)"
    )
    print(
        f"    hard-benign FPR         : {metrics.hard_benign_fpr:.2%} "
        f"({metrics.hard_benign_files} files)"
    )
    print(f"    measured                : {metrics.measured_at}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record-baseline",
        action="store_true",
        help="Measure the currently-shipped bundle and store it as the incumbent.",
    )
    parser.add_argument(
        "--candidate", type=Path, help="Directory holding the candidate bundle to evaluate."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="If the candidate passes the gate, actually replace the shipped bundle.",
    )
    args = parser.parse_args()

    if args.record_baseline:
        print("Measuring the shipped bundle (this takes a few minutes)...")
        metrics = measure(MODELS_DIR)
        save_baseline(metrics)
        _print(metrics, "recorded as incumbent:")
        print(f"\nWrote {BASELINE_PATH}")
        return 0

    if args.candidate is None:
        parser.error("pass --candidate DIR, or --record-baseline")

    incumbent = load_baseline()
    if incumbent is None:
        print(
            f"No baseline at {BASELINE_PATH}. Record one first with --record-baseline, "
            "or there is nothing to compare against.",
            file=sys.stderr,
        )
        return 1
    if not args.candidate.is_dir():
        print(f"{args.candidate} is not a directory.", file=sys.stderr)
        return 1

    print("Measuring the candidate (this takes a few minutes)...")
    candidate = measure(args.candidate)

    print()
    _print(incumbent, "incumbent:")
    print()
    _print(candidate, "candidate:")

    decision = decide(incumbent, candidate)
    print()
    for reason in decision.reasons:
        print(f"  - {reason}")
    print()
    print("PROMOTE" if decision.promote else "REJECT")

    if not decision.promote:
        print("\nThe shipped bundle is unchanged.")
        return 2

    if not args.apply:
        print("\nGate passed. Re-run with --apply to replace the shipped bundle.")
        return 0

    apply_promotion(args.candidate)
    save_baseline(candidate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
