"""Derive a ransomware-vs-benign feature table from EMBER 2018's raw JSONL.

Fix-plan Phase 1. This module exists because `docs/limitations.md` §1 records the
project's single most important caveat: no model here has ever been trained on a
ransomware label. That limitation was written on the premise that EMBER carries only
a malicious/benign `label` and no family information. The premise is half true --
EMBER's `label` field is binary -- but every malicious EMBER 2018 record also carries
an **`avclass`** family name, which `training/data/ember_feature_proxy.py::reconstruct`
already reads and discards. The same allow-list (22 families, `virlock` included since
2026-12-05) that
`training/data/inventory.py::RANSOMWARE_FAMILIES` applies to BODMAS can be applied to
those names, which turns EMBER's raw, *named* JSONL into a real ransomware label over
real (if proxy-reconstructed) features.

Scope of the label produced here:

  - benign     -> EMBER `label == 0`
  - ransomware -> EMBER `label == 1` AND lower-cased `avclass` in the allow-list
  - dropped    -> `label == -1` (EMBER's unlabeled Kaggle holdout rows) and every
                  other malicious row.

Other malware is **dropped, never relabelled benign**: a "ransomware vs everything
else" model and a "ransomware vs benign" model answer different questions, and silently
pooling 395k non-ransomware malware rows into the negative class would make the
negative class mean "benign or any malware", which is not what the charter claims.
That choice costs recall against non-ransomware malware and is recorded as such in
`docs/ransomware_dataset.md`.

Two stages, because the expensive part must not be repeated for a curation decision:

  1. ``--stage build`` streams the EMBER tarball **once** (it is never extracted; see
     `docs/datasets.md`), reconstructs the 23 frozen features for every kept row, and
     writes an uncurated parquet plus a full `avclass` tally. This is the slow pass.
  2. ``--stage curate`` reads that parquet, applies deduplication, label-conflict
     removal and any operator-approved family exclusions, assigns the unseen-family
     holdout, writes the final parquet and regenerates `docs/ransomware_dataset.md`.
     Seconds, and re-runnable with different decisions.

``--stage all`` runs both. Every stage accepts ``--sample N`` (first N records of each
JSONL member) for a fast end-to-end check before committing to the full run.

Run:
    python -m training.data.ember_ransomware --stage build --sample 20000
    python -m training.data.ember_ransomware --stage curate
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from training.data.ember_feature_proxy import MISSING_FIELDS, reconstruct
from training.data.inventory import RANSOMWARE_FAMILIES
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
EMBER_TAR = REPO_ROOT / "data" / "raw" / "ember" / "ember_dataset_2018_2.tar.bz2"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DOCS_DIR = REPO_ROOT / "docs"

RAW_PARQUET = PROCESSED_DIR / f"ember_ransomware_raw_v{FEATURE_SPEC_VERSION}.parquet"
FINAL_PARQUET = PROCESSED_DIR / f"ember_ransomware_v{FEATURE_SPEC_VERSION}.parquet"
AVCLASS_COUNTS_CSV = PROCESSED_DIR / "ember_avclass_counts.csv"
DOC_PATH = DOCS_DIR / "ransomware_dataset.md"

#: Non-feature columns carried alongside the 23 frozen features. `appeared` is EMBER's
#: own month stamp ("2018-01") and is what the Phase 3 temporal split needs; `avclass`
#: is both the label source and the family-disjoint split key.
METADATA_COLUMNS = (
    "sha256",
    "label",
    "avclass",
    "appeared",
    "source_member",
    "feature_spec_version",
)

#: Substrings that make an `avclass` name *worth a human look* as a possible ransomware
#: family. Used only to build the candidate table in `docs/ransomware_dataset.md` --
#: nothing is ever added to the allow-list automatically (fix-plan Phase 1 task 3).
NEAR_RANSOMWARE_KEYWORDS = (
    "ransom",
    "crypt",
    "coder",
    "lock",
    "cry",
    "wanna",
    "petya",
    "cerber",
    "tesla",
    "djvu",
    "extortion",
    "payment",
    "hidden",
)

#: Allow-list members whose *name* is a generic detection label rather than a single
#: documented family, so an EMBER row carrying it may not be ransomware at all. Reported
#: with counts for an explicit operator decision (fix-plan Phase 1 task 4); never
#: excluded automatically. Exclusions go through ``--exclude-families``.
GENERIC_NAME_WATCHLIST = frozenset(
    {"filecoder", "stop", "wanna", "crypt", "ransom", "locker", "blocker", "razy"}
)

#: Target share of ransomware rows held out as unseen families (fix-plan Phase 1 task 5).
HOLDOUT_MIN_SHARE = 0.05
HOLDOUT_MAX_SHARE = 0.10
HOLDOUT_MIN_FAMILIES = 3

# Cheap pre-filters over the raw line bytes. A full `json.loads` of an EMBER record is
# the dominant cost of the build pass, and ~80% of records are thrown away (200k
# unlabeled + ~395k non-ransomware malware), so the label and family are read off the
# bytes first and the full parse is skipped for rows that cannot be kept. Both patterns
# fall back to a full parse when they do not match, so a format surprise degrades to
# "slower", never to "silently wrong".
_LABEL_RE = re.compile(rb'"label"\s*:\s*(-?\d+)')
_AVCLASS_RE = re.compile(rb'"avclass"\s*:\s*"([^"]*)"')

CHUNK_ROWS = 25_000


def _pyarrow() -> tuple[Any, Any]:
    """Import pyarrow on demand, not at module import.

    Deliberate: on this project's Windows host, Smart App Control / WDAC performs a
    reputation check the first time a native extension is loaded and can return
    "An Application Control policy has blocked this file" for `pyarrow._fs` on one
    attempt and succeed on the next. A module-level import would make that flake take
    down every test in `tests/unit/test_ember_ransomware.py`, including the ~30 that
    never touch parquet. Deferring it localises the failure to the two functions that
    genuinely need Arrow, and gives a message that names the real cause.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - host policy dependent
        raise ImportError(
            "pyarrow is required to write the EMBER ransomware table. If the message "
            "below mentions an Application Control policy, the import is being blocked "
            "by Smart App Control / WDAC rather than being absent -- retrying the "
            f"command usually succeeds. Original error: {exc}"
        ) from exc
    return pa, pq


# --------------------------------------------------------------------------- build


def ember_jsonl_members(tar_path: Path = EMBER_TAR) -> list[str]:
    """Names of the `.jsonl` members in the EMBER tarball, in archive order.

    Uses the *streaming* reader: `tarfile.open(..., "r:bz2")` would have to scan (and
    therefore decompress) the whole 1.7 GB archive just to build its member index,
    doubling the cost of the one pass this module is built around.
    """
    names: list[str] = []
    with tarfile.open(tar_path, "r|bz2") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".jsonl"):
                names.append(member.name)
    return names


def classify_record(label: Any, avclass: str | None) -> str:
    """Map one EMBER record's `label`/`avclass` onto this module's three-way outcome:
    ``"benign"``, ``"ransomware"`` or ``"drop"``.
    """
    if label == 0:
        return "benign"
    if label == 1:
        family = (avclass or "").strip().lower()
        if family in RANSOMWARE_FAMILIES:
            return "ransomware"
    return "drop"


def _row_from_record(record: dict[str, Any], member: str, outcome: str) -> dict[str, Any]:
    values = reconstruct(record)
    row = {name: values.get(name) for name in FEATURE_NAMES}
    row["sha256"] = record.get("sha256")
    row["label"] = 1 if outcome == "ransomware" else 0
    row["avclass"] = (record.get("avclass") or "").strip().lower() or None
    row["appeared"] = record.get("appeared")
    row["source_member"] = member
    row["feature_spec_version"] = FEATURE_SPEC_VERSION
    return row


def _arrow_schema() -> Any:
    pa, _ = _pyarrow()
    fields = [pa.field(name, pa.float64()) for name in FEATURE_NAMES]
    fields += [
        pa.field("sha256", pa.string()),
        pa.field("label", pa.int8()),
        pa.field("avclass", pa.string()),
        pa.field("appeared", pa.string()),
        pa.field("source_member", pa.string()),
        pa.field("feature_spec_version", pa.string()),
    ]
    return pa.schema(fields)


def _to_table(rows: list[dict[str, Any]]) -> Any:
    pa, _ = _pyarrow()
    frame = pd.DataFrame(rows, columns=[*FEATURE_NAMES, *METADATA_COLUMNS])
    for name in FEATURE_NAMES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
    frame["label"] = frame["label"].astype("int8")
    for name in ("sha256", "avclass", "appeared", "source_member", "feature_spec_version"):
        frame[name] = frame[name].astype("object")
    return pa.Table.from_pandas(frame, schema=_arrow_schema(), preserve_index=False)


def iter_ember_lines(
    tar_path: Path = EMBER_TAR,
    sample: int | None = None,
    members: tuple[str, ...] | None = None,
) -> Iterator[tuple[str, bytes]]:
    """Yield ``(member_name, raw_line_bytes)`` for every row of every `.jsonl` member.

    `sample` caps the number of rows read **per member**, deliberately rather than
    globally: EMBER's `train_features_0` prefix is entirely benign (and dated 2006-2010,
    see `docs/limitations.md` §4), so a global prefix cap would return a sample with
    zero ransomware in it and prove nothing.
    """
    with tarfile.open(tar_path, "r|bz2") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            if members is not None and member.name not in members:
                continue
            handle = tf.extractfile(member)
            if handle is None:
                continue
            for index, line in enumerate(handle):
                if sample is not None and index >= sample:
                    break
                if line.strip():
                    yield member.name, line


def build(
    tar_path: Path = EMBER_TAR,
    out_path: Path = RAW_PARQUET,
    avclass_csv: Path = AVCLASS_COUNTS_CSV,
    sample: int | None = None,
    members: tuple[str, ...] | None = None,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    """Stage 1: one streaming pass over EMBER, writing the uncurated parquet.

    Returns a summary dict; also writes a full `avclass` tally over *every* malicious
    row seen (not just the kept ones), which is what feeds the "near-ransomware names
    not in the allow-list" table the fix plan asks for.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    avclass_counts: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    per_member: Counter[str] = Counter()
    prefilter_skipped = 0
    fallback_parses = 0
    rows: list[dict[str, Any]] = []
    seen = 0
    _, pq = _pyarrow()
    writer: Any = None
    schema = _arrow_schema()

    try:
        for member, line in iter_ember_lines(tar_path, sample=sample, members=members):
            seen += 1
            if progress_every and seen % progress_every == 0:
                print(
                    f"  ... {seen:,} records read, "
                    f"{outcomes['benign']:,} benign / {outcomes['ransomware']:,} ransomware kept",
                    flush=True,
                )

            label_match = _LABEL_RE.search(line)
            if label_match is None:
                record = json.loads(line)
                fallback_parses += 1
                label = record.get("label")
                avclass = record.get("avclass")
            else:
                record = None
                label = int(label_match.group(1))
                avclass_match = _AVCLASS_RE.search(line)
                avclass = (
                    avclass_match.group(1).decode("utf-8", "replace") if avclass_match else None
                )

            if label == 1:
                avclass_counts[(avclass or "").strip().lower() or "<missing>"] += 1

            outcome = classify_record(label, avclass)
            if outcome == "drop":
                outcomes["dropped_unlabeled" if label == -1 else "dropped_other_malware"] += 1
                prefilter_skipped += 1 if record is None else 0
                continue

            if record is None:
                record = json.loads(line)
            outcomes[outcome] += 1
            per_member[member] += 1
            rows.append(_row_from_record(record, member, outcome))

            if len(rows) >= CHUNK_ROWS:
                table = _to_table(rows)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, schema)
                writer.write_table(table)
                rows.clear()

        if rows or writer is None:
            table = _to_table(rows)
            if writer is None:
                writer = pq.ParquetWriter(out_path, schema)
            writer.write_table(table)
            rows.clear()
    finally:
        if writer is not None:
            writer.close()

    avclass_frame = pd.DataFrame(
        sorted(avclass_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        columns=["avclass", "rows"],
    )
    avclass_frame["in_allow_list"] = avclass_frame["avclass"].isin(RANSOMWARE_FAMILIES)
    avclass_csv.parent.mkdir(parents=True, exist_ok=True)
    avclass_frame.to_csv(avclass_csv, index=False)

    return {
        "records_read": seen,
        "benign_rows": outcomes["benign"],
        "ransomware_rows": outcomes["ransomware"],
        "dropped_unlabeled": outcomes["dropped_unlabeled"],
        "dropped_other_malware": outcomes["dropped_other_malware"],
        "json_parses_skipped_by_prefilter": prefilter_skipped,
        "prefilter_fallback_parses": fallback_parses,
        "distinct_avclass_names_seen": len(avclass_counts),
        "rows_per_member": dict(per_member),
        "sample": sample,
        "output_path": str(out_path),
        "avclass_counts_path": str(avclass_csv),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# -------------------------------------------------------------------------- curate


def dedup_columns(frame: pd.DataFrame) -> list[str]:
    """Feature columns usable as a duplicate key.

    The four `MISSING_FIELDS` are `None` for every EMBER row by construction
    (`docs/limitations.md` §2), so they carry no information and an all-NaN column would
    make every key unequal to itself under pandas' NaN semantics. Columns are therefore
    dropped from the key only when they are *entirely* null in this table, which keeps
    the function correct if a future data source does populate them.
    """
    usable = [name for name in FEATURE_NAMES if not frame[name].isna().all()]
    return usable or [name for name in FEATURE_NAMES if name not in MISSING_FIELDS]


#: Stand-in for NaN in the duplicate key. NaN != NaN, so an unfilled null column would
#: make every row unequal to itself and no duplicate would ever be found.
NAN_SENTINEL = -999_999_999.0


def _feature_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """A 64-bit row hash over `columns`, used as the duplicate/conflict key.

    Hashing rather than tupling: `.apply(tuple, axis=1)` is a Python call per row and
    this runs over ~400k rows. For 400k rows the birthday bound on a 64-bit hash puts
    the chance of a collision (which would drop one genuinely distinct row) near 4e-9,
    which is accepted and recorded here rather than paid for in minutes of runtime.
    """
    filled = frame[columns].astype("float64").fillna(NAN_SENTINEL)
    return pd.util.hash_pandas_object(filled, index=False)


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove, in order and counting each step: duplicate SHA-256 rows, feature vectors
    carrying **both** labels, and exact duplicate feature vectors.

    Label-conflicting vectors are removed **entirely** (every row of the group), not
    resolved by majority vote: the same 19 reconstructable features appearing as both
    benign and ransomware is evidence that those features cannot separate that point,
    and keeping either copy would put an unlearnable row in the training set and a
    guaranteed error in the test set.
    """

    def by_class(f: pd.DataFrame) -> dict[str, int]:
        return {
            "benign": int((f["label"] == 0).sum()),
            "ransomware": int((f["label"] == 1).sum()),
        }

    stats: dict[str, Any] = {"rows_in": len(frame), "rows_in_by_class": by_class(frame)}

    before = len(frame)
    frame = frame.drop_duplicates(subset="sha256", keep="first")
    stats["duplicate_sha256_removed"] = before - len(frame)

    columns = dedup_columns(frame)
    stats["dedup_feature_columns"] = columns
    key = _feature_key(frame, columns)

    label_spread = frame.assign(_key=key).groupby("_key")["label"].nunique()
    conflicting = set(label_spread[label_spread > 1].index)
    conflict_mask = key.isin(conflicting)
    stats["label_conflicting_vectors"] = len(conflicting)
    stats["label_conflicting_rows_removed"] = int(conflict_mask.sum())
    frame = frame[~conflict_mask]
    key = key[~conflict_mask]

    # Measured before the duplicates are dropped, because dropping them is exactly what
    # destroys the evidence. An identical feature vector shared by two *different*
    # ransomware families is kept once, under whichever family happened to come first in
    # file order -- so every such group silently moves one family's vector into another
    # family's name. A family-disjoint split is only meaningful to the extent this
    # number is small: vectors shared across families are in the training split under a
    # different label no matter how the families are partitioned, which means the
    # "unseen family" was partly seen. Reported rather than fixed, because the fix would
    # be to drop the whole group, and at this scale that is a Phase 3 decision about the
    # split, not a data-cleaning step here.
    positives = frame["label"] == 1
    if positives.any():
        ransom_keys = key[positives]
        family_spread = (
            frame.loc[positives, ["avclass"]]
            .assign(_key=ransom_keys)
            .groupby("_key")["avclass"]
            .nunique()
        )
        shared = set(family_spread[family_spread > 1].index)
        stats["cross_family_duplicate_groups"] = len(shared)
        stats["cross_family_duplicate_rows"] = int(ransom_keys.isin(shared).sum())
    else:
        stats["cross_family_duplicate_groups"] = 0
        stats["cross_family_duplicate_rows"] = 0

    before = len(frame)
    frame = frame[~key.duplicated(keep="first")]
    stats["duplicate_feature_vectors_removed"] = before - len(frame)

    stats["rows_out"] = len(frame)
    stats["rows_out_by_class"] = by_class(frame)
    # Reported per class because the two classes do not lose rows at the same rate:
    # ransomware families are polymorphic variants that frequently collapse onto one
    # identical 19-feature vector, so a much larger share of the positive class is
    # removed. That is a measurement of how much these 23 features can resolve, and it
    # belongs in the dataset description rather than being hidden in an aggregate.
    stats["removed_by_class"] = {
        cls: stats["rows_in_by_class"][cls] - stats["rows_out_by_class"][cls]
        for cls in ("benign", "ransomware")
    }
    stats["removed_share_by_class"] = {
        cls: (
            (stats["removed_by_class"][cls] / stats["rows_in_by_class"][cls])
            if stats["rows_in_by_class"][cls]
            else 0.0
        )
        for cls in ("benign", "ransomware")
    }
    return frame.reset_index(drop=True), stats


def near_ransomware_candidates(
    avclass_counts: pd.DataFrame, limit: int | None = 60
) -> pd.DataFrame:
    """`avclass` names that look ransomware-adjacent but are **not** in the allow-list.

    Presented for an operator decision. Nothing here is ever added automatically: a
    family name is evidence of a detection vendor's string, not of file-encrypting
    behaviour (`docs/family_mapping.md` makes the same argument for BODMAS).
    """
    if avclass_counts.empty:
        return avclass_counts.head(0)
    outside = avclass_counts[~avclass_counts["avclass"].isin(RANSOMWARE_FAMILIES)].copy()
    outside = outside[outside["avclass"] != "<missing>"]
    outside["avclass"] = outside["avclass"].astype(str)
    matched = outside[
        outside["avclass"].str.contains("|".join(NEAR_RANSOMWARE_KEYWORDS), regex=True, na=False)
    ]
    ordered = matched.sort_values(["rows", "avclass"], ascending=[False, True])
    return ordered if limit is None else ordered.head(limit)


def generic_name_report(family_counts: pd.Series) -> pd.DataFrame:
    """Allow-list families present in this table whose name is a generic detection
    label. Operator decides; `--exclude-families` is the only way one leaves the set.
    """
    rows = [
        {"avclass": family, "rows": int(count), "generic_name_watchlist": True}
        for family, count in family_counts.items()
        if family in GENERIC_NAME_WATCHLIST
    ]
    return pd.DataFrame(rows, columns=["avclass", "rows", "generic_name_watchlist"])


def select_holdout_families(
    family_counts: pd.Series,
    min_share: float = HOLDOUT_MIN_SHARE,
    max_share: float = HOLDOUT_MAX_SHARE,
    min_families: int = HOLDOUT_MIN_FAMILIES,
) -> tuple[list[str], dict[str, Any]]:
    """Pick the unseen-family holdout deterministically from the family counts.

    The rule, recorded so the choice is reproducible and seed-independent:

      1. The single largest family is never eligible -- the training split needs it.
      2. Remaining families are considered in **ascending** row count, ties broken
         alphabetically.
      3. A family is accepted if it keeps the cumulative holdout at or under
         `max_share` of all ransomware rows; one that does not fit is skipped, and the
         walk continues.

    Ascending rather than descending: both respect the cap, but taking the small
    families first maximises how *many* distinct families the unseen-family test spans,
    which is the thing that test is supposed to measure. Descending order fills the cap
    with two or three large families and answers a much narrower question.

    `min_share` / `min_families` are reported as targets, not enforced -- a corpus whose
    non-largest families are all bigger than the cap genuinely has no valid holdout, and
    `targets_met` says so instead of the function quietly breaking its own cap.

    No randomness, and no reference to any model, metric or partition, so this cannot
    leak the test partition into a modelling decision.
    """
    total = int(family_counts.sum())
    # sort_index() first, then a *stable* sort by count: ties come out alphabetical and
    # the result is independent of the input row order.
    ordered = family_counts.sort_index().sort_values(ascending=False, kind="mergesort")
    eligible = ordered.iloc[1:] if len(ordered) > 1 else ordered.iloc[0:0]
    eligible = eligible.sort_index().sort_values(ascending=True, kind="mergesort")

    chosen: list[str] = []
    held = 0
    for family, count in eligible.items():
        if total and (held + int(count)) / total > max_share:
            continue
        chosen.append(str(family))
        held += int(count)

    share = (held / total) if total else 0.0
    return chosen, {
        "ransomware_rows_total": total,
        "holdout_families": chosen,
        "holdout_rows": held,
        "holdout_share": share,
        "largest_family_excluded_from_eligibility": (
            str(ordered.index[0]) if len(ordered) else None
        ),
        "target_share_range": [min_share, max_share],
        "min_families": min_families,
        "targets_met": share >= min_share and len(chosen) >= min_families,
    }


def curate(
    raw_path: Path = RAW_PARQUET,
    out_path: Path = FINAL_PARQUET,
    avclass_csv: Path = AVCLASS_COUNTS_CSV,
    doc_path: Path = DOC_PATH,
    exclude_families: tuple[str, ...] = (),
    holdout_families: tuple[str, ...] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Stage 2: dedup, operator-approved exclusions, holdout assignment, final parquet
    and `docs/ransomware_dataset.md`."""
    frame = pd.read_parquet(raw_path)
    summary: dict[str, Any] = {
        "raw_path": str(raw_path),
        "raw_rows": len(frame),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "curated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    excluded = {f.strip().lower() for f in exclude_families if f.strip()}
    if excluded:
        mask = frame["avclass"].isin(excluded) & (frame["label"] == 1)
        summary["excluded_families"] = sorted(excluded)
        summary["excluded_family_rows_removed"] = int(mask.sum())
        frame = frame[~mask]
    else:
        summary["excluded_families"] = []
        summary["excluded_family_rows_removed"] = 0

    frame, dedup_stats = deduplicate(frame)
    summary["dedup"] = dedup_stats

    ransomware = frame[frame["label"] == 1]
    family_counts = ransomware["avclass"].value_counts()
    summary["rows_per_class"] = {
        "benign": int((frame["label"] == 0).sum()),
        "ransomware": int(len(ransomware)),
    }
    summary["rows_per_family"] = {str(k): int(v) for k, v in family_counts.items()}
    summary["allow_list_size"] = len(RANSOMWARE_FAMILIES)
    summary["allow_list_families_present"] = sorted(str(f) for f in family_counts.index)
    summary["allow_list_families_absent"] = sorted(
        RANSOMWARE_FAMILIES - set(summary["allow_list_families_present"])
    )

    avclass_counts = (
        pd.read_csv(avclass_csv)
        if avclass_csv.exists()
        else pd.DataFrame(columns=["avclass", "rows", "in_allow_list"])
    )
    all_candidates = near_ransomware_candidates(avclass_counts, limit=None)
    candidates = all_candidates.head(60)
    summary["near_ransomware_candidates"] = candidates.to_dict(orient="records")
    summary["near_ransomware_candidates_matched_total"] = len(all_candidates)
    summary["generic_name_watchlist_hits"] = generic_name_report(family_counts).to_dict(
        orient="records"
    )

    if holdout_families is None:
        chosen, holdout_stats = select_holdout_families(family_counts)
        holdout_stats["source"] = "auto (deterministic rule in select_holdout_families)"
    else:
        chosen = [f.strip().lower() for f in holdout_families if f.strip()]
        held = int(family_counts.reindex(chosen).fillna(0).sum())
        total = int(family_counts.sum())
        holdout_stats = {
            "ransomware_rows_total": total,
            "holdout_families": chosen,
            "holdout_rows": held,
            "holdout_share": (held / total) if total else 0.0,
            "source": "operator (--holdout-families)",
        }
    summary["holdout"] = holdout_stats

    frame = frame.copy()
    frame["holdout_family"] = (frame["label"] == 1) & frame["avclass"].isin(chosen)
    frame["partition_role"] = frame["holdout_family"].map(
        {True: "unseen_family_test", False: "pool"}
    )
    summary["partition_roles"] = {
        str(k): int(v) for k, v in frame["partition_role"].value_counts().items()
    }
    summary["appeared_months"] = int(frame["appeared"].nunique(dropna=True))
    summary["final_rows"] = len(frame)

    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out_path, index=False)
        summary["output_path"] = str(out_path)
        write_dataset_doc(summary, doc_path)
        summary["doc_path"] = str(doc_path)

    return summary


# ----------------------------------------------------------------------- reporting


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def write_dataset_doc(summary: dict[str, Any], doc_path: Path) -> None:
    """Render `docs/ransomware_dataset.md` from a `curate()` summary. Every number here
    comes from that summary, i.e. from a run; nothing is written by hand."""
    classes = summary["rows_per_class"]
    total = classes["benign"] + classes["ransomware"]
    dedup = summary["dedup"]
    holdout = summary["holdout"]
    families = summary["rows_per_family"]

    lines: list[str] = [
        "# EMBER-derived ransomware dataset",
        "",
        "Generated by `python -m training.data.ember_ransomware --stage curate`.",
        f"Feature spec version `{summary['feature_spec_version']}`. "
        f"Curated at {summary['curated_at']}.",
        "",
        "This table is the first ransomware-labelled training data in the project. It",
        "exists because every malicious EMBER 2018 record carries an `avclass` family",
        f"name, and the {summary['allow_list_size']}-family allow-list in "
        "`training/data/inventory.py` applies to",
        "those names exactly as `docs/family_mapping.md` applies it to BODMAS. It",
        'supersedes the premise of `docs/limitations.md` §1 ("no ransomware label"),',
        "which was true of EMBER's `label` field and not of its `avclass` field.",
        "",
        "## Label rule",
        "",
        "- **benign** = EMBER `label == 0`.",
        "- **ransomware** = EMBER `label == 1` and lower-cased `avclass` in the allow-list.",
        "- **dropped** = `label == -1` (EMBER's unlabeled holdout) and every other",
        "  malicious row. Non-ransomware malware is *never* relabelled benign; the",
        '  negative class here means benign, not "benign or other malware".',
        "",
        "## Rows per class",
        "",
    ]
    lines += _table(
        ["Class", "Rows", "Share"],
        [
            [
                "benign",
                f"{classes['benign']:,}",
                f"{classes['benign'] / total:.4%}" if total else "n/a",
            ],
            [
                "ransomware",
                f"{classes['ransomware']:,}",
                f"{classes['ransomware'] / total:.4%}" if total else "n/a",
            ],
            ["**total**", f"**{total:,}**", "100%"],
        ],
    )
    if classes["ransomware"]:
        imbalance = (
            f"Class imbalance: **{classes['benign'] / classes['ransomware']:.1f} benign rows"
            " per ransomware row.** Phase 3 handles this with `scale_pos_weight` /"
            " class weighting fitted on the training split only, never by resampling"
            " any evaluation split."
        )
    else:
        imbalance = "Class imbalance: **no ransomware rows in this table.**"
    lines += [
        "",
        imbalance,
        "",
        "## Rows per ransomware family",
        "",
    ]
    lines += _table(
        ["Family", "Rows", "In unseen-family holdout"],
        [
            [family, f"{count:,}", "yes" if family in holdout["holdout_families"] else "no"]
            for family, count in sorted(families.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    )
    lines += [
        "",
        f"Allow-list size: **{summary['allow_list_size']}** families. Families that",
        f"actually occur in EMBER 2018: **{len(summary['allow_list_families_present'])}**.",
        "",
        "Absent from EMBER entirely (allow-list families with zero rows): "
        + (", ".join(f"`{f}`" for f in summary["allow_list_families_absent"]) or "none")
        + ".",
        "",
        "## Allow-list families with generic detection names",
        "",
        "These are in the allow-list *and* present in EMBER, but their name is a generic",
        "detection label rather than one documented family, so some rows carrying them",
        "may not be file-encrypting ransomware. **No row was excluded on this basis.**",
        "Exclusion requires an explicit `--exclude-families` decision.",
        "",
    ]
    hits = summary["generic_name_watchlist_hits"]
    lines += (
        _table(["Family", "Rows"], [[h["avclass"], f"{h['rows']:,}"] for h in hits])
        if hits
        else ["None of the generic-name watchlist entries occur in this table."]
    )
    lines += [
        "",
        "## `avclass` names close to ransomware that are **not** in the allow-list",
        "",
        "Candidates only, for an operator decision. Matched by substring against",
        "`NEAR_RANSOMWARE_KEYWORDS`; a name matching a keyword is not evidence of",
        "file-encrypting behaviour. Nothing below was added to the allow-list.",
        "",
        f"**{summary.get('near_ransomware_candidates_matched_total', 0):,}** non-allow-list",
        f"names matched; the {len(summary['near_ransomware_candidates']):,} largest are",
        "listed. The complete tally of every `avclass` name EMBER emits, with counts, is",
        "`data/processed/ember_avclass_counts.csv` (not committed -- `data/` is",
        "gitignored; regenerate with `--stage build`).",
        "",
    ]
    candidates = summary["near_ransomware_candidates"]
    lines += (
        _table(
            ["avclass", "Malicious rows in EMBER"],
            [[c["avclass"], f"{int(c['rows']):,}"] for c in candidates],
        )
        if candidates
        else ["No non-allow-list name matched the keyword list."]
    )
    lines += [
        "",
        "## Deduplication and conflict removal",
        "",
    ]
    lines += _table(
        ["Step", "Rows removed"],
        [
            ["Duplicate SHA-256", f"{dedup['duplicate_sha256_removed']:,}"],
            [
                "Feature vectors carrying both labels "
                f"({dedup['label_conflicting_vectors']:,} distinct vectors)",
                f"{dedup['label_conflicting_rows_removed']:,}",
            ],
            ["Exact duplicate feature vectors", f"{dedup['duplicate_feature_vectors_removed']:,}"],
            [
                "Operator-excluded families "
                f"({', '.join(summary['excluded_families']) or 'none'})",
                f"{summary['excluded_family_rows_removed']:,}",
            ],
        ],
    )
    lines += [
        "",
        f"Rows in: {dedup['rows_in']:,}. Rows out: {dedup['rows_out']:,}.",
        "",
        "### Removal is not even across the classes",
        "",
    ]
    lines += _table(
        ["Class", "Rows in", "Rows out", "Removed", "Share removed"],
        [
            [
                cls,
                f"{dedup['rows_in_by_class'][cls]:,}",
                f"{dedup['rows_out_by_class'][cls]:,}",
                f"{dedup['removed_by_class'][cls]:,}",
                f"{dedup['removed_share_by_class'][cls]:.2%}",
            ]
            for cls in ("benign", "ransomware")
        ],
    )
    lines += [
        "",
        f"Feature vectors shared by **two or more different ransomware families**:"
        f" **{dedup['cross_family_duplicate_groups']:,}** distinct vectors spanning"
        f" {dedup['cross_family_duplicate_rows']:,} rows. This is the number that bounds"
        " how meaningful a family-disjoint split can be: such a vector survives dedup"
        " under whichever family came first in file order, so it sits in the training"
        " split no matter how the families are partitioned, and the held-out family was"
        " to that extent not unseen. It is reported here, not repaired -- repairing it"
        " means dropping the whole group, which is a Phase 3 decision about the split.",
        "",
        "This gap is a measurement, not a cleaning artifact: ransomware families are",
        "polymorphic variants that repeatedly collapse onto one identical feature",
        "vector, so the positive class loses a far larger share of its rows than the",
        "negative class does. It bounds what these 23 features can resolve -- two",
        "distinct ransomware binaries that differ only in packed payload bytes are, to",
        "this contract, the same point -- and it should be read alongside",
        "`docs/limitations.md` §6 (the feature set is blind to appended data).",
        "",
        "Duplicate and conflict detection use these feature columns:",
        "",
        "```",
        ", ".join(dedup["dedup_feature_columns"]),
        "```",
        "",
        "The four features `address_of_entry_point`, `image_base`,",
        "`size_of_initialized_data` and `size_of_uninitialized_data` have no",
        "reconstruction path from EMBER's raw JSONL (`docs/limitations.md` §2), are null",
        "for every row here, and are therefore excluded from the duplicate key rather",
        "than being treated as equal-by-NaN. Fix-plan Phase 2 addresses what the models",
        "do with them.",
        "",
        "Label-conflicting vectors are dropped **entirely**, not majority-voted: an",
        "identical feature vector appearing as both classes is a point these features",
        "cannot separate, so keeping either copy would plant an unlearnable training row",
        "or a guaranteed test error.",
        "",
        "## Unseen-family holdout",
        "",
        f"- Source of the choice: {holdout['source']}",
        "- Families: " + (", ".join(f"`{f}`" for f in holdout["holdout_families"]) or "none"),
        f"- Rows held out: {holdout['holdout_rows']:,} of"
        f" {holdout['ransomware_rows_total']:,} ransomware rows"
        f" ({holdout['holdout_share']:.2%})",
        "",
        "Selection rule (deterministic, seed-independent, defined in",
        "`select_holdout_families`): the largest family is never eligible because the",
        "training split needs it; the rest are taken in **ascending** row count, ties",
        "alphabetical, while the cumulative share stays at or below 10% of ransomware",
        "rows. Ascending order maximises how many distinct families the unseen-family",
        "test spans, which is what that test exists to measure -- descending order fills",
        "the cap with two or three large families and answers a narrower question. The",
        "5% / 3-family figures are reported targets, not enforced overrides of the cap;",
        f"targets met on this run: **{holdout.get('targets_met', 'n/a')}**. The rule",
        "references no model, metric or partition, so it cannot leak the test set into a",
        "modelling decision.",
        "",
        "Rows are tagged in the parquet, not removed: `holdout_family` (bool) and",
        "`partition_role` (`unseen_family_test` / `pool`).",
        "",
    ]
    lines += _table(
        ["partition_role", "Rows"],
        [[role, f"{count:,}"] for role, count in sorted(summary["partition_roles"].items())],
    )
    lines += [
        "",
        "## Output",
        "",
        f"- Parquet: `{summary.get('output_path', '(not written)')}`"
        f" -- {summary['final_rows']:,} rows,"
        f" {len(FEATURE_NAMES)} feature columns + metadata.",
        f"- Uncurated input: `{summary['raw_path']}` ({summary['raw_rows']:,} rows).",
        f"- Distinct `appeared` months present: {summary['appeared_months']}.",
        f"- Every row stamped `feature_spec_version = {summary['feature_spec_version']}`.",
        "",
        "## What this table does not fix",
        "",
        "- The features are EMBER *proxy* reconstructions, not `voxa.core.features`",
        "  output from raw bytes. 3 features are approximations and 4 are missing",
        "  entirely (`training/data/ember_feature_proxy.py`).",
        "- The negative class is benign only. Nothing here measures ransomware against",
        "  other malware.",
        "- EMBER 2018 is a 2018 snapshot, so a temporal test inside it spans months, not",
        "  years. Fix-plan Phase 4 (BODMAS, 2019-2020) is the longer-horizon test.",
        "",
    ]
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "\n".join(line for line in lines if line is not None) + "\n", encoding="utf-8"
    )


# ------------------------------------------------------------------------------ cli


def _csv_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Derive a ransomware-vs-benign feature table from EMBER 2018 raw JSONL."
    )
    parser.add_argument(
        "--stage", choices=("build", "curate", "all"), default="all", help="which stage to run"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="build stage only: read at most N records from each JSONL member",
    )
    parser.add_argument(
        "--members",
        type=_csv_list,
        default=None,
        help="build stage only: comma-separated JSONL member names to restrict to",
    )
    parser.add_argument("--raw-out", type=Path, default=RAW_PARQUET)
    parser.add_argument("--out", type=Path, default=FINAL_PARQUET)
    parser.add_argument("--doc", type=Path, default=DOC_PATH)
    parser.add_argument(
        "--exclude-families",
        type=_csv_list,
        default=(),
        help="curate stage: allow-list families to drop (operator decision)",
    )
    parser.add_argument(
        "--holdout-families",
        type=_csv_list,
        default=None,
        help="curate stage: override the deterministic unseen-family holdout",
    )
    parser.add_argument(
        "--list-members",
        action="store_true",
        help="print the tarball's JSONL member names and exit (one full streaming pass)",
    )
    args = parser.parse_args(argv)

    if args.list_members:
        for name in ember_jsonl_members():
            print(name)
        return 0

    if args.stage in ("build", "all"):
        if not EMBER_TAR.exists():
            parser.error(f"EMBER tarball not found at {EMBER_TAR}")
        print(f"Stage 1/2: streaming {EMBER_TAR.name} (sample={args.sample})", flush=True)
        build_summary = build(out_path=args.raw_out, sample=args.sample, members=args.members)
        print(json.dumps(build_summary, indent=2, default=str))

    if args.stage in ("curate", "all"):
        print("Stage 2/2: curating", flush=True)
        curate_summary = curate(
            raw_path=args.raw_out,
            out_path=args.out,
            doc_path=args.doc,
            exclude_families=args.exclude_families,
            holdout_families=args.holdout_families,
        )
        print(json.dumps(curate_summary, indent=2, default=str))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
