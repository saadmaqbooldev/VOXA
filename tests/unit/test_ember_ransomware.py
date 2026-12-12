"""Unit tests for training/data/ember_ransomware.py (fix-plan Phase 1).

Every test runs on synthetic records or synthetic frames -- none of them touches the
1.7 GB EMBER tarball, so the whole file runs in CI where `data/raw/` does not exist.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from training.data import ember_ransomware as mod
from training.data.inventory import RANSOMWARE_FAMILIES
from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION


def _record(
    label: int, avclass: str | None = None, *, sha: str = "a" * 64, appeared: str = "2018-01"
):
    record = {
        "sha256": sha,
        "label": label,
        "appeared": appeared,
        "general": {"vsize": 4096, "has_signature": 0, "has_resources": 1},
        "header": {
            "coff": {
                "timestamp": 1500000000,
                "machine": "I386",
                "characteristics": ["EXECUTABLE_IMAGE"],
            },
            "optional": {
                "magic": "PE32",
                "major_linker_version": 9,
                "sizeof_code": 1024,
                "sizeof_headers": 512,
                "subsystem": "WINDOWS_GUI",
                "dll_characteristics": ["NX_COMPAT"],
            },
        },
        "section": {"sections": [{"entropy": 6.5}, {"entropy": 7.5}]},
        "imports": {"kernel32.dll": ["CreateFileA", "WriteFile"]},
        "exports": [],
    }
    if avclass is not None:
        record["avclass"] = avclass
    return record


# ------------------------------------------------------------------ label rule


@pytest.mark.parametrize(
    ("label", "avclass", "expected"),
    [
        (0, None, "benign"),
        (0, "locky", "benign"),  # label wins; a benign row has no family
        (1, "locky", "ransomware"),
        (1, "LOCKY", "ransomware"),  # case-folded
        (1, "  locky  ", "ransomware"),  # whitespace-tolerant
        (1, "emotet", "drop"),
        (1, None, "drop"),
        (1, "", "drop"),
        (-1, None, "drop"),
        (-1, "locky", "drop"),  # unlabeled stays dropped even with a ransomware family
    ],
)
def test_classify_record_applies_the_allow_list(label, avclass, expected):
    assert mod.classify_record(label, avclass) == expected


def test_other_malware_is_never_relabelled_benign():
    for family in ("emotet", "zbot", "razy", "installmonster"):
        assert mod.classify_record(1, family) == "drop"


def test_every_allow_list_family_classifies_as_ransomware():
    for family in RANSOMWARE_FAMILIES:
        assert mod.classify_record(1, family) == "ransomware"


# ------------------------------------------------------------------- row shape


def test_row_from_record_has_exactly_the_frozen_columns_plus_metadata():
    row = mod._row_from_record(_record(1, "locky"), "ember2018/test_features.jsonl", "ransomware")
    assert set(row) == set(FEATURE_NAMES) | set(mod.METADATA_COLUMNS)
    assert row["label"] == 1
    assert row["avclass"] == "locky"
    assert row["appeared"] == "2018-01"
    assert row["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert row["number_of_sections"] == 2
    assert row["max_section_entropy"] == 7.5


def test_row_from_record_keeps_the_four_unreconstructable_features_null():
    row = mod._row_from_record(_record(0), "m", "benign")
    for name in mod.MISSING_FIELDS:
        assert row[name] is None


def test_benign_row_gets_label_zero_and_no_family():
    row = mod._row_from_record(_record(0), "m", "benign")
    assert row["label"] == 0
    assert row["avclass"] is None


# -------------------------------------------------------------- byte prefilter


def test_prefilter_regexes_agree_with_a_full_json_parse():
    for label, avclass in ((0, None), (1, "locky"), (-1, None), (1, "emotet")):
        line = json.dumps(_record(label, avclass)).encode()
        parsed = json.loads(line)
        assert int(mod._LABEL_RE.search(line).group(1)) == parsed["label"]
        match = mod._AVCLASS_RE.search(line)
        found = match.group(1).decode() if match else None
        assert found == parsed.get("avclass")


def test_prefilter_label_regex_tolerates_whitespace_variants():
    assert int(mod._LABEL_RE.search(b'{"label":1}').group(1)) == 1
    assert int(mod._LABEL_RE.search(b'{"label" :  -1}').group(1)) == -1


# ------------------------------------------------------- dedup / conflict rules


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = {name: 0.0 for name in FEATURE_NAMES}
    for name in mod.MISSING_FIELDS:
        base[name] = None
    records = []
    for index, row in enumerate(rows):
        record = dict(base)
        record.update(
            {
                "sha256": row.get("sha256", f"{index:064d}"),
                "label": row["label"],
                "avclass": row.get("avclass"),
                "appeared": row.get("appeared", "2018-01"),
                "source_member": "m",
                "feature_spec_version": FEATURE_SPEC_VERSION,
            }
        )
        record["size_of_code"] = float(row.get("size_of_code", 1.0))
        records.append(record)
    return pd.DataFrame(records, columns=[*FEATURE_NAMES, *mod.METADATA_COLUMNS])


def test_dedup_columns_drops_the_all_null_features():
    frame = _frame([{"label": 0}, {"label": 1, "avclass": "locky"}])
    columns = mod.dedup_columns(frame)
    for name in mod.MISSING_FIELDS:
        assert name not in columns
    assert "size_of_code" in columns
    assert len(columns) == len(FEATURE_NAMES) - len(mod.MISSING_FIELDS)


def test_dedup_columns_keeps_a_missing_field_once_it_has_values():
    frame = _frame([{"label": 0}, {"label": 1, "avclass": "locky"}])
    frame["image_base"] = [4194304.0, 4194304.0]
    assert "image_base" in mod.dedup_columns(frame)


def test_duplicate_sha256_rows_are_removed_first():
    frame = _frame(
        [
            {"label": 0, "sha256": "dup", "size_of_code": 1},
            {"label": 0, "sha256": "dup", "size_of_code": 2},
            {"label": 0, "sha256": "other", "size_of_code": 3},
        ]
    )
    out, stats = mod.deduplicate(frame)
    assert stats["duplicate_sha256_removed"] == 1
    assert len(out) == 2


def test_exact_duplicate_feature_vectors_are_removed():
    frame = _frame(
        [
            {"label": 0, "size_of_code": 7},
            {"label": 0, "size_of_code": 7},
            {"label": 0, "size_of_code": 8},
        ]
    )
    out, stats = mod.deduplicate(frame)
    assert stats["duplicate_feature_vectors_removed"] == 1
    assert len(out) == 2


def test_label_conflicting_vectors_are_removed_entirely_not_majority_voted():
    frame = _frame(
        [
            {"label": 0, "size_of_code": 5},
            {"label": 0, "size_of_code": 5},
            {"label": 1, "avclass": "locky", "size_of_code": 5},
            {"label": 1, "avclass": "locky", "size_of_code": 9},
        ]
    )
    out, stats = mod.deduplicate(frame)
    assert stats["label_conflicting_vectors"] == 1
    assert stats["label_conflicting_rows_removed"] == 3
    assert len(out) == 1
    assert out.iloc[0]["size_of_code"] == 9


def test_deduplicate_reports_removal_per_class():
    frame = _frame(
        [
            {"label": 0, "size_of_code": 1},
            {"label": 0, "size_of_code": 1},  # benign duplicate
            {"label": 0, "size_of_code": 2},
            {"label": 0, "size_of_code": 3},
            {"label": 1, "avclass": "locky", "size_of_code": 9},
            {"label": 1, "avclass": "locky", "size_of_code": 9},  # ransomware duplicate
        ]
    )
    _, stats = mod.deduplicate(frame)
    assert stats["rows_in_by_class"] == {"benign": 4, "ransomware": 2}
    assert stats["rows_out_by_class"] == {"benign": 3, "ransomware": 1}
    assert stats["removed_by_class"] == {"benign": 1, "ransomware": 1}
    assert stats["removed_share_by_class"]["benign"] == pytest.approx(0.25)
    assert stats["removed_share_by_class"]["ransomware"] == pytest.approx(0.5)


def test_deduplicate_per_class_counts_handle_an_empty_class():
    frame = _frame([{"label": 0, "size_of_code": 1}])
    _, stats = mod.deduplicate(frame)
    assert stats["rows_in_by_class"]["ransomware"] == 0
    assert stats["removed_share_by_class"]["ransomware"] == 0.0


def test_cross_family_duplicate_vectors_are_counted_before_removal():
    frame = _frame(
        [
            # one vector shared by two families -> 1 group, 2 rows
            {"label": 1, "avclass": "locky", "size_of_code": 5},
            {"label": 1, "avclass": "cerber", "size_of_code": 5},
            # one vector duplicated inside a single family -> not cross-family
            {"label": 1, "avclass": "locky", "size_of_code": 6},
            {"label": 1, "avclass": "locky", "size_of_code": 6},
            {"label": 0, "size_of_code": 7},
        ]
    )
    _, stats = mod.deduplicate(frame)
    assert stats["cross_family_duplicate_groups"] == 1
    assert stats["cross_family_duplicate_rows"] == 2


def test_cross_family_count_is_zero_without_positives():
    _, stats = mod.deduplicate(_frame([{"label": 0, "size_of_code": 1}]))
    assert stats["cross_family_duplicate_groups"] == 0
    assert stats["cross_family_duplicate_rows"] == 0


def test_candidate_limit_none_returns_every_match():
    counts = pd.DataFrame(
        {"avclass": [f"crypt{i}" for i in range(70)], "rows": list(range(70, 0, -1))}
    )
    counts["in_allow_list"] = False
    assert len(mod.near_ransomware_candidates(counts, limit=None)) == 70
    assert len(mod.near_ransomware_candidates(counts)) == 60


def test_curate_reports_the_total_number_of_candidates_matched(tmp_path, raw_parquet):
    counts_csv = tmp_path / "avclass.csv"
    names = [f"crypt{i}" for i in range(70)] + ["emotet"]
    pd.DataFrame({"avclass": names, "rows": [1] * len(names), "in_allow_list": False}).to_csv(
        counts_csv, index=False
    )
    summary = mod.curate(
        raw_path=raw_parquet,
        out_path=tmp_path / "f.parquet",
        avclass_csv=counts_csv,
        doc_path=tmp_path / "d.md",
    )
    assert summary["near_ransomware_candidates_matched_total"] == 70
    assert len(summary["near_ransomware_candidates"]) == 60


def test_deduplicate_counts_are_internally_consistent():
    frame = _frame(
        [
            {"label": 0, "sha256": "d", "size_of_code": 1},
            {"label": 0, "sha256": "d", "size_of_code": 1},
            {"label": 0, "size_of_code": 2},
            {"label": 0, "size_of_code": 2},
            {"label": 1, "avclass": "locky", "size_of_code": 3},
        ]
    )
    out, stats = mod.deduplicate(frame)
    removed = (
        stats["duplicate_sha256_removed"]
        + stats["label_conflicting_rows_removed"]
        + stats["duplicate_feature_vectors_removed"]
    )
    assert stats["rows_in"] - removed == stats["rows_out"] == len(out)


# ----------------------------------------------------------- candidate surfacing


def test_near_ransomware_candidates_excludes_allow_list_and_missing():
    counts = pd.DataFrame(
        {
            "avclass": ["locky", "cryptowall", "emotet", "<missing>", "teslacrypt"],
            "rows": [100, 50, 999, 7, 20],
        }
    )
    counts["in_allow_list"] = counts["avclass"].isin(RANSOMWARE_FAMILIES)
    out = mod.near_ransomware_candidates(counts)
    names = list(out["avclass"])
    assert "cryptowall" in names and "teslacrypt" in names
    assert "locky" not in names  # already in the allow-list
    assert "emotet" not in names  # no ransomware-ish substring
    assert "<missing>" not in names
    assert list(out["rows"]) == sorted(out["rows"], reverse=True)


def test_near_ransomware_candidates_never_mutates_the_allow_list():
    counts = pd.DataFrame({"avclass": ["cryptowall"], "rows": [5], "in_allow_list": [False]})
    before = set(RANSOMWARE_FAMILIES)
    mod.near_ransomware_candidates(counts)
    assert set(RANSOMWARE_FAMILIES) == before


def test_generic_name_report_flags_only_watchlist_families():
    counts = pd.Series({"locky": 500, "filecoder": 120, "stop": 40, "cerber": 60})
    out = mod.generic_name_report(counts)
    assert set(out["avclass"]) == {"filecoder", "stop"}
    assert int(out.loc[out["avclass"] == "filecoder", "rows"].iloc[0]) == 120


# -------------------------------------------------------------- holdout choice


def test_holdout_selection_is_within_the_target_share_and_spans_families():
    counts = pd.Series({"big": 5000, "a": 300, "b": 250, "c": 200, "d": 150, "e": 100})
    chosen, stats = mod.select_holdout_families(counts)
    assert len(chosen) >= mod.HOLDOUT_MIN_FAMILIES
    assert mod.HOLDOUT_MIN_SHARE <= stats["holdout_share"] <= mod.HOLDOUT_MAX_SHARE
    assert "big" not in chosen
    assert stats["largest_family_excluded_from_eligibility"] == "big"
    assert stats["targets_met"] is True


def test_holdout_selection_takes_small_families_first_to_span_more_of_them():
    # total 6000, cap 600. Ascending fits e+d+c = 450 (3 families); descending would
    # have fitted only a+b = 550 (2 families).
    counts = pd.Series({"big": 5000, "a": 300, "b": 250, "c": 200, "d": 150, "e": 100})
    chosen, stats = mod.select_holdout_families(counts)
    assert chosen == ["e", "d", "c"]
    assert stats["holdout_rows"] == 450


def test_holdout_selection_is_deterministic():
    counts = pd.Series({"big": 5000, "a": 300, "b": 250, "c": 200, "d": 150, "e": 100})
    first, _ = mod.select_holdout_families(counts)
    shuffled = counts.sample(frac=1.0, random_state=7)
    second, _ = mod.select_holdout_families(shuffled)
    assert first == second


def test_holdout_selection_never_exceeds_the_cap():
    counts = pd.Series({"big": 1000, "a": 400, "b": 400})
    chosen, stats = mod.select_holdout_families(counts)
    assert stats["holdout_share"] <= mod.HOLDOUT_MAX_SHARE
    assert "a" not in chosen and "b" not in chosen  # either alone blows the 10% cap
    assert chosen == []
    assert stats["targets_met"] is False


def test_holdout_selection_handles_a_single_family():
    chosen, stats = mod.select_holdout_families(pd.Series({"only": 100}))
    assert chosen == []
    assert stats["holdout_rows"] == 0


# ------------------------------------------------------------------- curate e2e


@pytest.fixture()
def raw_parquet(tmp_path):
    rows = [{"label": 0, "size_of_code": float(i)} for i in range(200)]
    rows += [{"label": 1, "avclass": "locky", "size_of_code": 1000.0 + i} for i in range(60)]
    rows += [{"label": 1, "avclass": "cerber", "size_of_code": 2000.0 + i} for i in range(6)]
    rows += [{"label": 1, "avclass": "jigsaw", "size_of_code": 3000.0 + i} for i in range(5)]
    rows += [{"label": 1, "avclass": "xorist", "size_of_code": 4000.0 + i} for i in range(4)]
    rows += [{"label": 1, "avclass": "filecoder", "size_of_code": 5000.0 + i} for i in range(3)]
    path = tmp_path / "raw.parquet"
    _frame(rows).to_parquet(path, index=False)
    return path


def test_curate_writes_parquet_and_doc_with_consistent_counts(tmp_path, raw_parquet):
    out = tmp_path / "final.parquet"
    doc = tmp_path / "ransomware_dataset.md"
    counts_csv = tmp_path / "avclass.csv"
    pd.DataFrame(
        {"avclass": ["locky", "cryptowall"], "rows": [60, 11], "in_allow_list": [True, False]}
    ).to_csv(counts_csv, index=False)

    summary = mod.curate(raw_path=raw_parquet, out_path=out, avclass_csv=counts_csv, doc_path=doc)
    frame = pd.read_parquet(out)

    assert summary["final_rows"] == len(frame)
    assert summary["rows_per_class"]["benign"] == int((frame["label"] == 0).sum())
    assert summary["rows_per_class"]["ransomware"] == int((frame["label"] == 1).sum())
    assert sum(summary["rows_per_family"].values()) == summary["rows_per_class"]["ransomware"]
    assert set(FEATURE_NAMES).issubset(frame.columns)
    assert {"holdout_family", "partition_role", "appeared", "avclass"}.issubset(frame.columns)
    assert (frame["feature_spec_version"] == FEATURE_SPEC_VERSION).all()

    text = doc.read_text(encoding="utf-8")
    assert "# EMBER-derived ransomware dataset" in text
    assert "cryptowall" in text  # candidate surfaced, not silently added
    assert f"{summary['rows_per_class']['benign']:,}" in text


def test_curate_tags_holdout_rows_without_removing_them(tmp_path, raw_parquet):
    summary = mod.curate(
        raw_path=raw_parquet,
        out_path=tmp_path / "f.parquet",
        avclass_csv=tmp_path / "missing.csv",
        doc_path=tmp_path / "d.md",
        holdout_families=("cerber", "jigsaw"),
    )
    frame = pd.read_parquet(tmp_path / "f.parquet")
    assert summary["holdout"]["holdout_families"] == ["cerber", "jigsaw"]
    assert summary["holdout"]["holdout_rows"] == 11
    assert int(frame["holdout_family"].sum()) == 11
    assert set(frame.loc[frame["holdout_family"], "avclass"]) == {"cerber", "jigsaw"}
    assert set(frame["partition_role"]) == {"pool", "unseen_family_test"}
    # no benign row is ever tagged as an unseen-family test row
    assert not frame.loc[frame["label"] == 0, "holdout_family"].any()


def test_curate_excludes_only_the_requested_families(tmp_path, raw_parquet):
    summary = mod.curate(
        raw_path=raw_parquet,
        out_path=tmp_path / "f.parquet",
        avclass_csv=tmp_path / "missing.csv",
        doc_path=tmp_path / "d.md",
        exclude_families=("filecoder",),
    )
    assert summary["excluded_family_rows_removed"] == 3
    assert "filecoder" not in summary["rows_per_family"]
    assert "locky" in summary["rows_per_family"]


def test_curate_reports_absent_allow_list_families(tmp_path, raw_parquet):
    summary = mod.curate(
        raw_path=raw_parquet,
        out_path=tmp_path / "f.parquet",
        avclass_csv=tmp_path / "missing.csv",
        doc_path=tmp_path / "d.md",
    )
    present = set(summary["allow_list_families_present"])
    absent = set(summary["allow_list_families_absent"])
    assert present | absent == set(RANSOMWARE_FAMILIES)
    assert present & absent == set()
    assert "ryuk" in absent


def test_curate_dry_run_writes_nothing(tmp_path, raw_parquet):
    out = tmp_path / "nope.parquet"
    doc = tmp_path / "nope.md"
    summary = mod.curate(
        raw_path=raw_parquet,
        out_path=out,
        avclass_csv=tmp_path / "missing.csv",
        doc_path=doc,
        write=False,
    )
    assert not out.exists() and not doc.exists()
    assert "output_path" not in summary


# --------------------------------------------------------------- build pass e2e


def test_build_keeps_only_benign_and_allow_list_ransomware(tmp_path, monkeypatch):
    records = [
        _record(0, sha="b" * 64),
        _record(1, "locky", sha="c" * 64),
        _record(1, "emotet", sha="d" * 64),
        _record(-1, sha="e" * 64),
        _record(1, "cerber", sha="f" * 64),
    ]
    lines = [("ember2018/fake.jsonl", json.dumps(r).encode()) for r in records]
    monkeypatch.setattr(mod, "iter_ember_lines", lambda *a, **k: iter(lines))

    out = tmp_path / "raw.parquet"
    summary = mod.build(out_path=out, avclass_csv=tmp_path / "avclass.csv", progress_every=0)

    assert summary["records_read"] == 5
    assert summary["benign_rows"] == 1
    assert summary["ransomware_rows"] == 2
    assert summary["dropped_unlabeled"] == 1
    assert summary["dropped_other_malware"] == 1

    frame = pd.read_parquet(out)
    assert len(frame) == 3
    assert sorted(frame["label"]) == [0, 1, 1]
    assert set(frame.loc[frame["label"] == 1, "avclass"]) == {"locky", "cerber"}
    assert list(frame.columns) == [*FEATURE_NAMES, *mod.METADATA_COLUMNS]

    counts = pd.read_csv(tmp_path / "avclass.csv")
    assert int(counts.loc[counts["avclass"] == "emotet", "rows"].iloc[0]) == 1
    assert bool(counts.loc[counts["avclass"] == "locky", "in_allow_list"].iloc[0]) is True


def test_build_writes_an_empty_table_rather_than_no_file(tmp_path, monkeypatch):
    lines = [("m", json.dumps(_record(-1)).encode())]
    monkeypatch.setattr(mod, "iter_ember_lines", lambda *a, **k: iter(lines))
    out = tmp_path / "raw.parquet"
    summary = mod.build(out_path=out, avclass_csv=tmp_path / "a.csv", progress_every=0)
    assert summary["benign_rows"] == 0
    assert out.exists()
    assert len(pd.read_parquet(out)) == 0


def test_build_chunks_without_losing_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "CHUNK_ROWS", 3)
    lines = [("m", json.dumps(_record(0, sha=f"{i:064d}")).encode()) for i in range(10)]
    monkeypatch.setattr(mod, "iter_ember_lines", lambda *a, **k: iter(lines))
    out = tmp_path / "raw.parquet"
    mod.build(out_path=out, avclass_csv=tmp_path / "a.csv", progress_every=0)
    assert len(pd.read_parquet(out)) == 10
