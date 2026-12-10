"""Phase 4 task 1: confirm, empirically, which BODMAS vector columns hold which feature.

BODMAS ships only hashed EMBER v2 vectors (2,381 dims). Some of VOXA's 23 features are
stored *unhashed* in those vectors, so a reduced-feature model can be trained on EMBER
2018 and tested on BODMAS -- a 1-2 year temporal test on an independent corpus.

The fix plan's instruction is precise: **verify every column index with the `ember`
library, and use only the indices it confirms.** This script does that empirically rather
than by reading EMBER's source layout:

  1. stream N raw records from the EMBER 2018 archive (JSONL, never extracted);
  2. vectorize each one with `ember.PEFeatureExtractor().feature_vector(record)`;
  3. compute each candidate feature's value **directly from the JSON**, independently;
  4. keep the columns that equal that value in **every** sampled record.

A candidate is confirmed only if exactly one column survives. Agreement across hundreds
of records on a single column is far stronger evidence than a constant read out of a
version of EMBER's code that may not be the version BODMAS was built with -- and this
script would *catch* that mismatch instead of silently inheriting it.

### Why this script runs in a separate virtual environment

The `ember` package pins old numpy and scikit-learn and is not on PyPI. Installing it into
`.venv` risks downgrading the environment that just produced `bundle_v2`. So it is
deliberately **self-contained**: no `voxa` import, no `training` import, no pandas. Its
only dependencies are `ember`, `numpy` and the standard library, and its output is a small
JSON file that the main environment reads.

    py -3.11 -m venv .venv-ember
    .venv-ember\\Scripts\\python -m pip install -q numpy lightgbm
    .venv-ember\\Scripts\\python -m pip install -q "git+https://github.com/elastic/ember.git"
    .venv-ember\\Scripts\\python scripts/verify_bodmas_indices.py --records 500

Writes `reports/research/bodmas_verified_indices.json`.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBER_ARCHIVE = REPO_ROOT / "data" / "raw" / "ember" / "ember_dataset_2018_2.tar.bz2"
OUT_PATH = REPO_ROOT / "reports" / "research" / "bodmas_verified_indices.json"

#: Relative tolerance for the comparison. EMBER's vector is float32, so a value like a
#: 32-bit timestamp cannot be compared exactly against the Python int from the JSON.
RELATIVE_TOLERANCE = 1e-5

#: Each candidate maps a frozen-spec feature name to the value computed straight from the
#: raw record. Where the frozen feature and EMBER's stored field are not the same
#: quantity, the entry is marked as a proxy and the difference is spelled out -- a proxy
#: that is quietly treated as exact would make the temporal result unreadable.
CANDIDATES: dict[str, dict[str, Any]] = {
    "number_of_sections": {
        "getter": lambda r: len(r.get("section", {}).get("sections", [])),
        "proxy": None,
    },
    "timedatestamp": {
        "getter": lambda r: r["header"]["coff"]["timestamp"],
        "proxy": None,
    },
    "major_linker_version": {
        "getter": lambda r: r["header"]["optional"]["major_linker_version"],
        "proxy": None,
    },
    "size_of_code": {
        "getter": lambda r: r["header"]["optional"]["sizeof_code"],
        "proxy": None,
    },
    "size_of_headers": {
        "getter": lambda r: r["header"]["optional"]["sizeof_headers"],
        "proxy": None,
    },
    "imported_function_count": {
        "getter": lambda r: sum(len(v) for v in r.get("imports", {}).values()),
        "proxy": None,
    },
    "exported_function_count": {
        "getter": lambda r: len(r.get("exports", []) or []),
        "proxy": None,
    },
    "signature_present": {
        "getter": lambda r: int(bool(r["general"]["has_signature"])),
        "proxy": None,
    },
    "size_of_image": {
        "getter": lambda r: r["general"]["vsize"],
        "proxy": (
            "EMBER stores `vsize` (virtual size), which is the same quantity the PE "
            "header calls SizeOfImage for ordinary binaries but is computed by LIEF "
            "rather than read from the header"
        ),
    },
    "resource_count": {
        "getter": lambda r: int(bool(r["general"]["has_resources"])),
        "proxy": (
            "EMBER stores a **boolean** `has_resources`, not a count. Any model using "
            "this column must binarise the EMBER-side `resource_count` to match, or the "
            "two corpora disagree on the feature's meaning"
        ),
    },
    "imported_dll_count": {
        "getter": lambda r: len(r.get("imports", {}) or {}),
        "proxy": (
            "not named in the fix plan's list; included as a candidate because it is "
            "cheap to test and would be useful if it happens to be stored unhashed"
        ),
    },
}


def iter_records(archive: Path, limit: int) -> list[dict]:
    """Stream the first `limit` labelled records out of the archive without extracting it.

    `r|bz2` is a streaming read: the 1.7 GB file is never expanded to its ~10 GB on disk,
    which `docs/datasets.md` and `docs/safe_handling.md` both require.
    """
    records: list[dict] = []
    with tarfile.open(archive, "r|bz2") as tar:
        for member in tar:
            if not member.name.endswith(".jsonl"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            for line in handle:
                record = json.loads(line)
                # Unlabelled rows are fine for index verification -- the label is never
                # used here -- but skipping them keeps the sample comparable to training.
                if record.get("label", -1) == -1:
                    continue
                records.append(record)
                if len(records) >= limit:
                    return records
    return records


def close_enough(actual: float, expected: float) -> bool:
    if expected == 0:
        return abs(actual) <= RELATIVE_TOLERANCE
    return abs(actual - expected) <= RELATIVE_TOLERANCE * max(1.0, abs(expected))


def verify(records: list[dict]) -> dict[str, Any]:
    import numpy as np
    from ember import PEFeatureExtractor

    extractor = PEFeatureExtractor()
    vectors = np.vstack([extractor.process_raw_features(r) for r in records]).astype(float)
    n_columns = vectors.shape[1]

    results: dict[str, Any] = {}
    for name, spec in CANDIDATES.items():
        getter: Callable[[dict], Any] = spec["getter"]
        try:
            expected = [float(getter(record)) for record in records]
        except (KeyError, TypeError) as error:
            results[name] = {
                "confirmed": False,
                "reason": f"could not compute from the raw record: {error!r}",
            }
            continue

        # Start with every column, then eliminate. A column that disagrees on even one
        # record is out, which is why the sample size matters more than cleverness.
        surviving = set(range(n_columns))
        for row, want in zip(vectors, expected, strict=True):
            surviving = {j for j in surviving if close_enough(row[j], want)}
            if not surviving:
                break

        if len(surviving) == 1:
            index = surviving.pop()
            results[name] = {
                "confirmed": True,
                "index": int(index),
                "records_agreeing": len(records),
                "distinct_values_seen": len(set(expected)),
                "proxy": spec["proxy"],
            }
        else:
            results[name] = {
                "confirmed": False,
                "candidate_columns": sorted(surviving)[:20],
                "candidate_count": len(surviving),
                "distinct_values_seen": len(set(expected)),
                "reason": (
                    "no column matched every record"
                    if not surviving
                    else "ambiguous: more than one column matches, so the feature is "
                    "probably near-constant in this sample -- re-run with more records"
                ),
            }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 task 1: verify BODMAS indices.")
    parser.add_argument("--archive", type=Path, default=EMBER_ARCHIVE)
    parser.add_argument(
        "--records",
        type=int,
        default=500,
        help="how many raw records to agree across; more records eliminate more "
        "coincidental column matches",
    )
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    try:
        import ember  # noqa: F401
    except ImportError:
        print(
            "The `ember` library is not importable. This script is meant to run in a\n"
            "separate virtual environment; see the module docstring. Refusing to guess\n"
            "indices without it, because the fix plan requires them verified."
        )
        return 2

    print(f"Streaming {args.records} labelled records from {args.archive.name} ...", flush=True)
    records = iter_records(args.archive, args.records)
    print(f"  got {len(records)}")
    if len(records) < 50:
        print("Too few records to eliminate coincidental matches. Refusing to report.")
        return 2

    results = verify(records)
    confirmed = {k: v for k, v in results.items() if v.get("confirmed")}

    width = max(len(k) for k in results)
    for name, entry in results.items():
        if entry.get("confirmed"):
            proxy = "  [PROXY]" if entry["proxy"] else ""
            print(f"  {name:<{width}}  column {entry['index']:>5}  OK{proxy}")
        else:
            print(f"  {name:<{width}}  NOT CONFIRMED  ({entry.get('reason')})")

    payload = {
        "records_used": len(records),
        "relative_tolerance": RELATIVE_TOLERANCE,
        "ember_version": getattr(__import__("ember"), "__version__", "unknown"),
        "confirmed_count": len(confirmed),
        "features": results,
        "note": (
            "indices are positions in the 2,381-dim EMBER v2 feature vector, which is "
            "the layout BODMAS ships; a feature marked PROXY is not the same quantity as "
            "the frozen-spec feature of that name and its caveat must be carried forward"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n{len(confirmed)} of {len(results)} candidates confirmed.")
    print(f"Wrote {args.out}")
    if len(confirmed) < 8:
        print(
            "\nFewer than 8 features confirmed. Per the fix plan, the BODMAS temporal "
            "test should NOT proceed on this basis -- report the shortfall instead."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
