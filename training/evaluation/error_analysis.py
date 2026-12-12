"""Groups every false negative and false positive on the test set, and runs
one improvement iteration against whichever grouping shows the worst error
concentration. Roadmap Chunk 4.3, tasks 4-6.

**Scope, stated plainly**: "family" here is EMBER's own `avclass` generic-
malware family label (VirusTotal-consensus-derived), not a BODMAS ransomware
family -- this proxy dataset carries no ransomware family information at all
(see `docs/family_mapping.md` for the real 21-family ransomware allow-list
this will eventually use). "Packing indicators" uses `max_section_entropy` as
a proxy threshold, since the frozen 23-feature contract
(`docs/feature_spec.md`) has no dedicated packer-detection feature. Both
caveats carry into every generated table, not hidden.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SIZE_BUCKET_EDGES = (-1, 50_000, 200_000, 1_000_000, np.inf)
SIZE_BUCKET_LABELS = ("<50KB", "50-200KB", "200KB-1MB", ">1MB")
HIGH_ENTROPY_THRESHOLD = 7.0


def build_error_meta(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """Grouping columns pulled straight from
    `training.data.ember_feature_proxy.reconstruct()` output, row-aligned
    with `raw_frame`'s index -- callers must slice this the same way they
    sliced `raw_frame` into train/val/test so indices line up."""
    return raw_frame[
        ["avclass", "number_of_sections", "size_of_code", "max_section_entropy"]
    ].copy()


def label_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    out = np.full(len(y_true), "correct", dtype=object)
    out[(y_true == 1) & (y_pred == 0)] = "false_negative"
    out[(y_true == 0) & (y_pred == 1)] = "false_positive"
    return out


def size_bucket(series: pd.Series) -> pd.Series:
    return pd.cut(series.fillna(0), bins=SIZE_BUCKET_EDGES, labels=SIZE_BUCKET_LABELS).astype(str)


def entropy_bucket(series: pd.Series) -> pd.Series:
    return np.where(
        series.fillna(-1) >= HIGH_ENTROPY_THRESHOLD,
        f"high_entropy(>={HIGH_ENTROPY_THRESHOLD})",
        f"low_entropy(<{HIGH_ENTROPY_THRESHOLD})",
    )


_GROUPINGS: dict[str, tuple[str, Any]] = {
    "avclass": ("avclass", None),
    "file_size": ("size_of_code", size_bucket),
    "packing_proxy": ("max_section_entropy", entropy_bucket),
    "section_count": ("number_of_sections", None),
}


def error_rate_by_group(
    meta: pd.DataFrame, error_type: np.ndarray, dimension: str, min_group_size: int = 10
) -> pd.DataFrame:
    col, bucketer = _GROUPINGS[dimension]
    frame = meta.copy()
    frame["error_type"] = error_type
    key = col if bucketer is None else f"{col}_bucket"
    if bucketer is not None:
        frame[key] = bucketer(frame[col])

    grouped = frame.groupby(key, observed=True).agg(
        n=("error_type", "size"),
        n_errors=("error_type", lambda s: (s != "correct").sum()),
    )
    grouped = grouped[grouped["n"] >= min_group_size]
    grouped["error_rate"] = grouped["n_errors"] / grouped["n"]
    return grouped.sort_values("error_rate", ascending=False)


def find_weakest_segment(
    meta: pd.DataFrame, error_type: np.ndarray, min_group_size: int = 10
) -> dict | None:
    """Tasks 4-5: scans all four groupings and returns the (dimension,
    value) with the highest error rate among groups large enough to be
    meaningful -- this becomes the concrete action for task 6's second
    iteration."""
    candidates = []
    for dimension in _GROUPINGS:
        table = error_rate_by_group(meta, error_type, dimension, min_group_size)
        if not table.empty:
            top_row = table.iloc[0]
            candidates.append(
                {
                    "dimension": dimension,
                    "value": table.index[0],
                    "error_rate": float(top_row["error_rate"]),
                    "n": int(top_row["n"]),
                    "n_errors": int(top_row["n_errors"]),
                    "table": table,
                }
            )
    if not candidates:
        return None
    return max(candidates, key=lambda c: c["error_rate"])


def segment_mask(meta: pd.DataFrame, dimension: str, value: object) -> np.ndarray:
    """The same grouping definition find_weakest_segment used, applied to
    (typically) a different split -- e.g. the weakest test-set segment,
    reproduced on the training split to build sample weights for task 6."""
    col, bucketer = _GROUPINGS[dimension]
    series = meta[col] if bucketer is None else pd.Series(bucketer(meta[col]), index=meta.index)
    return (series == value).to_numpy()
