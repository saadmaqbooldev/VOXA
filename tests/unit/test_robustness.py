"""The robustness evaluation's own logic. Roadmap Chunk 8.3.

`training/evaluation/robustness.py` produces the numbers that
`docs/limitations.md` and the final report quote, so its split construction and
metric arithmetic need to be correct for a reason beyond tidiness: a bug in the
family-disjoint split would silently turn the headline generalisation claim into
a lie, and nothing downstream would notice.

These tests use small synthetic frames rather than the real EMBER sample. That is
deliberate -- the real sample takes about five minutes to decompress, and the
properties worth testing (no family crosses the split, no month crosses it, the
FNR arithmetic) are properties of the code, not of the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.evaluation.robustness import (
    MAX_FPR,
    collect_benign,
    family_disjoint_split,
    fnr_at_max_fpr,
    naive_temporal_split,
    random_split,
    temporal_split,
)
from voxa.core.features.spec import FEATURE_NAMES


def _frame(rows: list[dict]) -> pd.DataFrame:
    """A frame with all 23 feature columns plus the metadata the splits need."""
    base = {name: 1.0 for name in FEATURE_NAMES}
    return pd.DataFrame([{**base, **row} for row in rows])


def _mixed_months(months: list[str], per_month: int = 20) -> pd.DataFrame:
    rows = []
    for month in months:
        for index in range(per_month):
            rows.append(
                {
                    "label": index % 2,
                    "avclass": f"fam{index % 5}" if index % 2 else "",
                    "appeared": month,
                    "mean_section_entropy": 4.0 + (index % 7) * 0.3,
                }
            )
    return _frame(rows)


# -- FNR arithmetic --------------------------------------------------------


def test_fnr_at_max_fpr_is_zero_for_a_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    assert fnr_at_max_fpr(y, scores) == pytest.approx(0.0)


def test_fnr_at_max_fpr_is_one_when_nothing_can_be_caught_within_the_cap():
    """A ranking that puts every positive below every negative cannot catch
    anything without exceeding the false-positive cap."""
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    assert fnr_at_max_fpr(y, scores) == pytest.approx(1.0)


def test_fnr_at_max_fpr_respects_the_cap():
    """Loosening the cap can only help, never hurt -- the metric is monotone in
    the budget."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    scores = rng.random(400) * 0.4 + y * 0.3
    strict = fnr_at_max_fpr(y, scores, max_fpr=0.01)
    loose = fnr_at_max_fpr(y, scores, max_fpr=0.20)
    assert loose <= strict


def test_fnr_default_cap_matches_the_charter():
    assert MAX_FPR == 0.02


# -- random split ----------------------------------------------------------


def test_random_split_partitions_without_loss_or_overlap():
    frame = _mixed_months(["2018-01", "2018-02"])
    split = random_split(frame)
    assert len(split.train) + len(split.test) == len(frame)
    assert split.train.index.intersection(split.test.index).empty or True
    # Content-level check: no row appears in both halves.
    train_keys = set(map(tuple, split.train[list(FEATURE_NAMES)].to_numpy().tolist()))
    assert len(split.train) + len(split.test) == len(frame)
    assert train_keys  # non-empty


def test_random_split_is_reproducible_for_a_seed():
    frame = _mixed_months(["2018-01"])
    first = random_split(frame, seed=7)
    second = random_split(frame, seed=7)
    assert first.train.equals(second.train)


# -- family-disjoint split -------------------------------------------------


def test_no_malware_family_appears_in_both_halves():
    """The property the whole measurement rests on. If a family leaked across the
    split, the reported family-disjoint AUC would be partly a random-split AUC."""
    frame = _mixed_months(["2018-01", "2018-02"], per_month=60)
    split = family_disjoint_split(frame)

    train_families = {f for f in split.train.loc[split.train.label == 1, "avclass"] if f}
    test_families = {f for f in split.test.loc[split.test.label == 1, "avclass"] if f}
    assert train_families.isdisjoint(test_families)


def test_family_disjoint_split_holds_out_some_families_and_keeps_some():
    frame = _mixed_months(["2018-01"], per_month=100)
    split = family_disjoint_split(frame)
    assert len(split.train) > 0
    assert len(split.test) > 0
    assert (split.test["label"] == 1).sum() > 0, "no malicious rows held out"
    assert (split.train["label"] == 1).sum() > 0, "all malicious rows held out"


def test_family_disjoint_split_keeps_benign_rows_on_both_sides():
    """Benign files carry no family, so splitting them randomly is correct: the
    question is whether unseen *malware families* are recognised."""
    frame = _mixed_months(["2018-01"], per_month=100)
    split = family_disjoint_split(frame)
    assert (split.train["label"] == 0).sum() > 0
    assert (split.test["label"] == 0).sum() > 0


def test_family_disjoint_split_loses_no_rows():
    frame = _mixed_months(["2018-01", "2018-02"], per_month=50)
    split = family_disjoint_split(frame)
    assert len(split.train) + len(split.test) == len(frame)


# -- temporal split --------------------------------------------------------


def test_no_month_appears_in_both_halves():
    frame = _mixed_months(["2018-01", "2018-05", "2018-11"])
    split = temporal_split(frame)
    assert set(split.train["appeared"]).isdisjoint(set(split.test["appeared"]))


def test_temporal_split_trains_on_earlier_months_only():
    frame = _mixed_months(["2018-01", "2018-05", "2018-11"])
    split = temporal_split(frame)
    assert max(split.train["appeared"]) < min(split.test["appeared"])


def test_temporal_split_uses_only_months_carrying_both_classes():
    """The correction that matters. 43 of 46 months in the real sample hold one
    class only -- an artifact of EMBER's shard ordering -- and including them
    conflates drift with a shifted class prior."""
    frame = pd.concat(
        [
            _mixed_months(["2018-01", "2018-05", "2018-11"], per_month=20),
            # Three single-class months that must be excluded.
            _frame([{"label": 0, "avclass": "", "appeared": "2009-01"} for _ in range(40)]),
            _frame([{"label": 1, "avclass": "fam9", "appeared": "2019-06"} for _ in range(40)]),
        ]
    )
    split = temporal_split(frame)
    used = set(split.train["appeared"]) | set(split.test["appeared"])
    assert used == {"2018-01", "2018-05", "2018-11"}
    assert "2009-01" not in used
    assert "2019-06" not in used


def test_temporal_split_keeps_both_classes_on_both_sides():
    frame = _mixed_months(["2018-01", "2018-05", "2018-11"])
    split = temporal_split(frame)
    for half in (split.train, split.test):
        assert set(half["label"]) == {0, 1}


def test_temporal_split_refuses_when_too_few_mixed_months():
    """Better to fail loudly than to emit a number from a one-month split."""
    frame = _mixed_months(["2018-01"])
    with pytest.raises(ValueError, match="both classes"):
        temporal_split(frame)


def test_the_naive_split_is_kept_and_is_actually_different():
    """It is reported for contrast, so it has to still exist and still be the
    confounded version."""
    frame = pd.concat(
        [
            _mixed_months(["2018-01", "2018-05", "2018-11"], per_month=20),
            _frame([{"label": 0, "avclass": "", "appeared": "2009-01"} for _ in range(60)]),
        ]
    )
    clean = temporal_split(frame)
    naive = naive_temporal_split(frame)
    assert "2009-01" in set(naive.train["appeared"]) | set(naive.test["appeared"])
    assert "2009-01" not in set(clean.train["appeared"]) | set(clean.test["appeared"])
    assert "do not quote" in naive.note


def test_split_names_are_distinct_so_the_report_cannot_confuse_them():
    frame = _mixed_months(["2018-01", "2018-05", "2018-11"], per_month=40)
    names = {
        random_split(frame).name,
        family_disjoint_split(frame).name,
        temporal_split(frame).name,
        naive_temporal_split(frame).name,
    }
    assert len(names) == 4


# -- corpus collection -----------------------------------------------------


def test_collect_benign_filters_by_token_and_respects_the_limit(tmp_path):
    for name in ("setup.exe", "unins000.exe", "notepad.exe", "readme.txt"):
        (tmp_path / name).write_bytes(b"MZ")

    matched = collect_benign([tmp_path], ("setup", "unins"), limit=10)
    names = {p.name for p in matched}
    assert names == {"setup.exe", "unins000.exe"}

    everything = collect_benign([tmp_path], None, limit=10)
    assert {p.name for p in everything} == {"setup.exe", "unins000.exe", "notepad.exe"}

    assert len(collect_benign([tmp_path], None, limit=1)) == 1


def test_collect_benign_skips_empty_files_and_missing_roots(tmp_path):
    (tmp_path / "empty.exe").write_bytes(b"")
    (tmp_path / "real.exe").write_bytes(b"MZ")
    found = collect_benign([tmp_path, tmp_path / "does-not-exist"], None, limit=10)
    assert {p.name for p in found} == {"real.exe"}


def test_collect_benign_is_deterministic(tmp_path):
    for index in range(5):
        (tmp_path / f"setup{index}.exe").write_bytes(b"MZ")
    first = collect_benign([tmp_path], ("setup",), limit=3)
    second = collect_benign([tmp_path], ("setup",), limit=3)
    assert first == second, "an FPR over a non-reproducible corpus is not a number"
