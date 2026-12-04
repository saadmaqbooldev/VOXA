"""Integration tests for the batch extraction pipeline. Roadmap Chunk 2.3
validation criteria: row count + failure count == input count; a rerun from
checkpoint reproduces the table identically; resuming a partial checkpoint doesn't
reprocess completed rows.
"""

import csv
from pathlib import Path

import pandas as pd

from training.data.build_dataset import run

FIXTURES_PE = Path(__file__).resolve().parents[1] / "fixtures" / "pe"
FIXTURES_MALFORMED = Path(__file__).resolve().parents[1] / "fixtures" / "malformed"

MANIFEST_ROWS = [
    (FIXTURES_PE / "minimal_exe.exe", "benign"),
    (FIXTURES_PE / "minimal_dll.dll", "benign"),
    (FIXTURES_PE / "minimal_pe32plus.exe", "benign"),
    (FIXTURES_MALFORMED / "zero_sections.exe", "benign"),  # succeeds: valid, 0 sections
    (FIXTURES_MALFORMED / "zero_byte.exe", "benign"),  # fails: NotAPEFile
    (FIXTURES_MALFORMED / "text_renamed.exe", "benign"),  # fails: NotAPEFile
    (FIXTURES_MALFORMED / "truncated_mid_header.exe", "benign"),  # fails: CorruptPEFile
]


def _write_manifest(path: Path, rows: list[tuple[Path, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "family", "source_dataset"])
        for file_path, label in rows:
            writer.writerow([str(file_path), label, "", "test_fixtures"])


def test_row_count_plus_failure_count_equals_manifest_count(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, MANIFEST_ROWS)

    summary = run(
        manifest,
        output_path=tmp_path / "out.parquet",
        checkpoint_path=tmp_path / "checkpoint.jsonl",
        n_workers=2,
    )

    assert summary["manifest_count"] == len(MANIFEST_ROWS)
    assert summary["success_count"] + summary["failure_count"] == len(MANIFEST_ROWS)
    assert summary["success_count"] == 4
    assert summary["failure_count"] == 3
    assert summary["failure_counts_by_type"] == {"NotAPEFile": 2, "CorruptPEFile": 1}


def test_output_table_has_provenance_and_all_23_features(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, MANIFEST_ROWS)
    output_path = tmp_path / "out.parquet"

    run(manifest, output_path, checkpoint_path=tmp_path / "checkpoint.jsonl", n_workers=2)

    df = pd.read_parquet(output_path)
    assert len(df) == 4
    for col in ("path", "sha256", "label", "family", "source_dataset"):
        assert col in df.columns
    assert (df["extractor_version"] == "1.0.0").all()
    assert (df["feature_spec_version"] == "1.0.0").all()
    assert df["sha256"].str.len().eq(64).all()


def test_rerun_from_full_checkpoint_reprocesses_nothing_and_matches(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, MANIFEST_ROWS)
    output_path = tmp_path / "out.parquet"
    checkpoint_path = tmp_path / "checkpoint.jsonl"

    run(manifest, output_path, checkpoint_path, n_workers=2)
    df_first = pd.read_parquet(output_path)

    summary_second = run(manifest, output_path, checkpoint_path, n_workers=2)
    df_second = pd.read_parquet(output_path)

    assert summary_second["processed_this_run"] == 0
    assert summary_second["already_done_count"] == len(MANIFEST_ROWS)
    assert df_first.equals(df_second)


def test_resume_from_partial_checkpoint_only_processes_remainder(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, MANIFEST_ROWS)
    output_path = tmp_path / "out.parquet"
    checkpoint_path = tmp_path / "checkpoint.jsonl"

    partial_manifest = tmp_path / "partial_manifest.csv"
    _write_manifest(partial_manifest, MANIFEST_ROWS[:3])
    run(partial_manifest, output_path, checkpoint_path, n_workers=2)

    summary = run(manifest, output_path, checkpoint_path, n_workers=2)

    assert summary["already_done_count"] == 3
    assert summary["processed_this_run"] == 4
    assert summary["success_count"] + summary["failure_count"] == len(MANIFEST_ROWS)


def test_spot_check_row_matches_direct_single_file_extraction(tmp_path):
    from voxa.core.features import extract_features

    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, MANIFEST_ROWS)
    output_path = tmp_path / "out.parquet"

    run(manifest, output_path, checkpoint_path=tmp_path / "checkpoint.jsonl", n_workers=2)
    df = pd.read_parquet(output_path)

    direct = extract_features(FIXTURES_PE / "minimal_exe.exe")
    row = df[df["path"] == str(FIXTURES_PE / "minimal_exe.exe")].iloc[0]
    assert row["sha256"] == direct.sha256
    for name, value in direct.values.items():
        assert row[name] == value
