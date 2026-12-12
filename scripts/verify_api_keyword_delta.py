"""Measure what Decision 5 actually did to `suspicious_api_import_count`.

Decision 5 deleted the 11-entry `SUSPICIOUS_API_KEYWORDS` mirrors in
`training/data/ember_feature_proxy.py` and `training/data/parity_audit.py` and made
`voxa/core/features/api_groups.is_suspicious` the single source of truth. The stated
justification for folding it into the expensive Phase 1 rebuild was that it changes
`suspicious_api_import_count` on **every row**.

The Block 1 rebuild did not demonstrate that, and could not: `curate` reports dedup
counts and family counts, but never the distribution of this feature. The rebuilt
benign count came out at 335,293 -- identical to the digit against the pre-decision
run -- which is *consistent* with the feature changing (duplicate feature vectors in
EMBER are near-identical binaries that share an import table, so any deterministic
function of `imports` preserves the equivalence classes dedup keys on), but is equally
consistent with the change having been inert. Neither reading can be taken on faith.

This script settles it by measurement, in two parts:

1. `--stage after` reads the curated parquet and prints the distribution of
   `suspicious_api_import_count` by class. This is the "after" figure Phase 5 owes
   `docs/ransomware_dataset.md`, and it needs no EMBER pass.
2. `--stage delta` streams a sample of EMBER's raw JSONL and computes **both** rules
   on the same rows, so old-vs-new is a paired comparison on identical input rather
   than two runs compared across a rebuild.

The old rule is reproduced verbatim below from `git show HEAD:training/data/
ember_feature_proxy.py` rather than imported, because Decision 5 deleted it. It is
frozen evidence, not a mirror to keep in sync -- nothing imports it.

Run:
    python -m scripts.verify_api_keyword_delta --stage after
    python -m scripts.verify_api_keyword_delta --stage delta --sample 5000
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from training.data.ember_ransomware import (
    EMBER_TAR,
    FINAL_PARQUET,
    classify_record,
    iter_ember_lines,
)
from voxa.core.features.api_groups import is_suspicious

#: The pre-Decision-5 training-side mirror, exactly as it stood at commit 6b1e3d7.
#: Reproduced, not imported: the real copy is deleted and must stay deleted.
OLD_MIRROR_KEYWORDS = (
    "crypt",
    "findfirstfile",
    "findnextfile",
    "deletefile",
    "movefile",
    "createfile",
    "writefile",
    "removedirectory",
    "shellexecute",
    "regsetvalue",
    "regcreatekey",
)


def old_is_suspicious(name: str) -> bool:
    """The old mirror's matching rule: case-insensitive substring over 11 keywords."""
    lowered = name.lower()
    return any(keyword in lowered for keyword in OLD_MIRROR_KEYWORDS)


def _describe(series: pd.Series) -> dict[str, Any]:
    """Enough of a distribution to compare two rules without dumping the raw column."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {"rows": 0}
    return {
        "rows": int(numeric.size),
        "mean": round(float(numeric.mean()), 4),
        "median": float(numeric.median()),
        "std": round(float(numeric.std()), 4),
        "min": int(numeric.min()),
        "max": int(numeric.max()),
        "zero_rows": int((numeric == 0).sum()),
        "zero_share": round(float((numeric == 0).mean()), 4),
        "p90": float(numeric.quantile(0.90)),
        "p99": float(numeric.quantile(0.99)),
    }


def stage_after(parquet_path: Path) -> dict[str, Any]:
    """Distribution of the shipped feature in the curated table, overall and by class."""
    # The curated table carries `label` (int8: 1 ransomware, 0 benign), not `outcome`
    # -- `outcome` is the build stage's internal three-way tag and is not persisted.
    frame = pd.read_parquet(parquet_path, columns=["suspicious_api_import_count", "label"])
    column = frame["suspicious_api_import_count"]
    class_names = {0: "benign", 1: "ransomware"}
    summary: dict[str, Any] = {
        "parquet": str(parquet_path),
        "rule": "voxa.core.features.api_groups.is_suspicious (post-decision-5)",
        "overall": _describe(column),
        "by_class": {
            class_names.get(int(label), str(label)): _describe(group["suspicious_api_import_count"])
            for label, group in frame.groupby("label", dropna=False)
        },
    }
    return summary


def stage_delta(tar_path: Path, sample: int | None) -> dict[str, Any]:
    """Compute both rules on the same EMBER rows and report the paired difference.

    Paired deliberately: the question is not "what is the mean under each rule" but
    "how many rows did this decision move, and in which direction", which only a
    row-by-row comparison on identical input can answer.
    """
    rows: list[dict[str, Any]] = []
    changed_examples: Counter[str] = Counter()

    for _member, line in iter_ember_lines(tar_path, sample=sample):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        outcome = classify_record(record.get("label"), record.get("avclass"))
        if outcome not in {"benign", "ransomware"}:
            continue

        imports = record.get("imports", {}) or {}
        names = [fn for fns in imports.values() for fn in fns]
        new_count = sum(1 for fn in names if is_suspicious(fn))
        old_count = sum(1 for fn in names if old_is_suspicious(fn))

        rows.append(
            {
                "outcome": outcome,
                "old": old_count,
                "new": new_count,
                "delta": new_count - old_count,
            }
        )

        # Which function names the two rules disagree on, so the direction of the
        # skew is attributable to specific APIs rather than asserted.
        for fn in names:
            new_hit = is_suspicious(fn)
            old_hit = old_is_suspicious(fn)
            if new_hit != old_hit:
                tag = "new_only" if new_hit else "old_only"
                changed_examples[f"{tag}:{fn.lower()}"] += 1

    if not rows:
        return {"rows_compared": 0, "note": "no labelled rows in this sample"}

    frame = pd.DataFrame(rows)
    moved = frame["delta"] != 0
    up = frame["delta"] > 0
    down = frame["delta"] < 0

    summary: dict[str, Any] = {
        "tar": str(tar_path),
        "sample_per_member": sample,
        "rows_compared": int(len(frame)),
        "rows_changed": int(moved.sum()),
        "rows_changed_share": round(float(moved.mean()), 4),
        "rows_increased": int(up.sum()),
        "rows_decreased": int(down.sum()),
        "mean_old": round(float(frame["old"].mean()), 4),
        "mean_new": round(float(frame["new"].mean()), 4),
        "mean_delta": round(float(frame["delta"].mean()), 4),
        "verdict": (
            "DECISION 5 CHANGED THE DATA"
            if bool(moved.any())
            else "DECISION 5 WAS INERT ON THIS SAMPLE -- the train/scan skew is NOT closed"
        ),
    }

    for outcome, group in frame.groupby("outcome"):
        summary[f"by_class_{outcome}"] = {
            "rows": int(len(group)),
            "mean_old": round(float(group["old"].mean()), 4),
            "mean_new": round(float(group["new"].mean()), 4),
            "mean_delta": round(float(group["delta"].mean()), 4),
            "rows_changed_share": round(float((group["delta"] != 0).mean()), 4),
        }

    summary["top_disagreements"] = dict(changed_examples.most_common(25))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("after", "delta", "both"), default="both")
    parser.add_argument("--parquet", type=Path, default=FINAL_PARQUET)
    parser.add_argument("--tar", type=Path, default=EMBER_TAR)
    parser.add_argument(
        "--sample",
        type=int,
        default=5000,
        help="rows read per JSONL member for --stage delta; omit for the full pass",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    result: dict[str, Any] = {}
    if args.stage in {"after", "both"}:
        print("Stage: after (curated parquet)")
        result["after"] = stage_after(args.parquet)
        print(json.dumps(result["after"], indent=2))
    if args.stage in {"delta", "both"}:
        print(f"Stage: delta (paired old-vs-new over EMBER, sample={args.sample})")
        result["delta"] = stage_delta(args.tar, args.sample)
        print(json.dumps(result["delta"], indent=2))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
