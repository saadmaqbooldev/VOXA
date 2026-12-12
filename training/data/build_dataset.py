"""Batch extraction pipeline. Roadmap Chunk 2.3.

Turns a labelled manifest of PE files into a versioned Parquet feature table,
extracting in parallel, skipping and recording failures rather than aborting, and
resumable from a checkpoint so a long run can restart without redoing completed
files. This is the one place training data and voxa/core/features/ actually meet --
every row here comes from the exact same extract_features() the runtime inference
path calls, per the roadmap's training/serving-skew guarantee (roadmap §2).

Manifest format (CSV): path,label,family,source_dataset
  - path: absolute or repo-relative path to a .exe/.dll file
  - label: the target class for this row (e.g. "benign", "ransomware",
    "other_malware") -- caller-defined, not interpreted here
  - family: optional malware family name, blank for benign rows
  - source_dataset: which corpus this row came from (e.g. "bodmas", "system32_demo")

Checkpoint format (JSONL, one line per attempted file, append-only): lets a rerun
skip paths already recorded, whether they succeeded or failed, and lets the final
table/report be rebuilt from the checkpoint alone without touching the files again.

Run: python -m training.data.build_dataset <manifest.csv> [--workers N] [--tag NAME]
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from voxa.core.exceptions import VoxaFileError
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
EXTRACTOR_VERSION = FEATURE_SPEC_VERSION  # one extractor implements one spec version


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: str
    family: str
    source_dataset: str


def read_manifest(manifest_path: Path) -> list[ManifestRow]:
    rows = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                ManifestRow(
                    path=row["path"],
                    label=row["label"],
                    family=row.get("family") or "",
                    source_dataset=row.get("source_dataset") or "",
                )
            )
    return rows


def _process_one(row: ManifestRow) -> dict:
    """Runs in a worker process. Never raises -- every outcome, success or
    failure, is captured in the returned dict so the parent can checkpoint it."""
    timestamp = datetime.now(UTC).isoformat()
    try:
        fv = extract_features(Path(row.path))
    except VoxaFileError as exc:
        return {
            "path": row.path,
            "label": row.label,
            "family": row.family,
            "source_dataset": row.source_dataset,
            "status": "failed",
            "exception_type": type(exc).__name__,
            "error_message": str(exc.detail or exc.user_message),
            "extraction_timestamp": timestamp,
        }
    except Exception as exc:  # noqa: BLE001 -- must never abort the batch run
        return {
            "path": row.path,
            "label": row.label,
            "family": row.family,
            "source_dataset": row.source_dataset,
            "status": "failed",
            "exception_type": type(exc).__name__,
            "error_message": f"{exc}\n{traceback.format_exc(limit=3)}",
            "extraction_timestamp": timestamp,
        }

    result: dict = {
        "path": row.path,
        "label": row.label,
        "family": row.family,
        "source_dataset": row.source_dataset,
        "status": "success",
        "sha256": fv.sha256,
        "extraction_timestamp": timestamp,
        "extractor_version": EXTRACTOR_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
    }
    result.update(fv.values)
    return result


def _load_checkpoint(checkpoint_path: Path) -> list[dict]:
    if not checkpoint_path.exists():
        return []
    rows = []
    with open(checkpoint_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run(
    manifest_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    n_workers: int = 4,
) -> dict:
    manifest = read_manifest(manifest_path)
    already_done = _load_checkpoint(checkpoint_path)
    done_paths = {r["path"] for r in already_done}
    pending = [row for row in manifest if row.path not in done_paths]

    results = list(already_done)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "a", encoding="utf-8") as ckpt_file:
        if pending:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_process_one, row): row for row in pending}
                for future in as_completed(futures):
                    outcome = future.result()
                    ckpt_file.write(json.dumps(outcome) + "\n")
                    ckpt_file.flush()
                    results.append(outcome)

    successes = [r for r in results if r["status"] == "success"]
    failures = [r for r in results if r["status"] == "failed"]

    if successes:
        columns = [
            "path",
            "sha256",
            "label",
            "family",
            "source_dataset",
            "extraction_timestamp",
            "extractor_version",
            "feature_spec_version",
            *FEATURE_NAMES,
        ]
        df = pd.DataFrame(successes)[columns]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)

    failure_counts = Counter(r["exception_type"] for r in failures)

    return {
        "manifest_count": len(manifest),
        "already_done_count": len(already_done),
        "processed_this_run": len(pending),
        "success_count": len(successes),
        "failure_count": len(failures),
        "failure_counts_by_type": dict(failure_counts),
        "output_path": str(output_path),
        "checkpoint_path": str(checkpoint_path),
    }


def write_extraction_report(summary: dict, report_path: Path, tag: str) -> None:
    lines = [
        "# Extraction report",
        "",
        f"Per roadmap Chunk 2.3. Run tag: `{tag}`. Generated by"
        " `python -m training.data.build_dataset`.",
        "",
        f"- Manifest rows: {summary['manifest_count']}",
        f"- Already checkpointed before this run: {summary['already_done_count']}",
        f"- Processed this run: {summary['processed_this_run']}",
        f"- Successful extractions: {summary['success_count']}",
        f"- Failed extractions: {summary['failure_count']}",
        f"- Row count + failure count == manifest count: "
        f"{summary['success_count'] + summary['failure_count'] == summary['manifest_count']}",
        "",
        "## Failures by exception type",
        "",
        "| Exception type | Count |",
        "| --- | --- |",
    ]
    for exc_type, count in sorted(summary["failure_counts_by_type"].items()):
        lines.append(f"| `{exc_type}` | {count} |")
    if not summary["failure_counts_by_type"]:
        lines.append("| _(none)_ | 0 |")

    def _rel(p: str) -> str:
        try:
            return str(Path(p).relative_to(REPO_ROOT))
        except ValueError:
            return p

    lines += [
        "",
        f"Output table: `{_rel(summary['output_path'])}`",
        f"Checkpoint: `{_rel(summary['checkpoint_path'])}`",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-extract a manifest of PE files.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", type=str, default="default")
    args = parser.parse_args()

    output_path = PROCESSED_DIR / f"features_{args.tag}.parquet"
    checkpoint_path = PROCESSED_DIR / f"checkpoint_{args.tag}.jsonl"
    report_path = REPO_ROOT / "docs" / f"extraction_report_{args.tag}.md"

    summary = run(args.manifest, output_path, checkpoint_path, n_workers=args.workers)
    write_extraction_report(summary, report_path, args.tag)

    print(json.dumps(summary, indent=2))
    print(f"Report: {report_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
