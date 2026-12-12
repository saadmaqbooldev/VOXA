"""Builds the manifest for the Chunk 2.3 batch-extraction demonstration run
(docs/extraction_report_system32_demo.md). Not a dataset acquisition step -- this
references live files already present on a Windows machine under
C:\\Windows\\System32, it does not copy or ship them. Exists so the demo run in the
extraction report is reproducible from a documented command rather than an
undocumented one-off manifest.

Run: python scripts/build_system32_demo_manifest.py [output.csv] [--limit N]
Then: python -m training.data.build_dataset <output.csv> --tag system32_demo
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

DEFAULT_SOURCE_DIR = Path(r"C:\Windows\System32")
DEFAULT_LIMIT = 300


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=Path("system32_demo_manifest.csv"))
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args()

    candidates = sorted(args.source_dir.glob("*.exe")) + sorted(args.source_dir.glob("*.dll"))
    sample = candidates[: args.limit]

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "family", "source_dataset"])
        for path in sample:
            writer.writerow([str(path), "benign", "", "system32_demo"])

    print(f"Wrote {len(sample)} rows to {args.output}")


if __name__ == "__main__":
    main()
