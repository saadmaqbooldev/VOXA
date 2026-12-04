"""The `voxa` command, driven through Typer's runner. Roadmap Chunk 7.1,
validation: "CLI runner tests per command; exit codes asserted; `--json`
output validates against the `ScanResult` schema."

Every test here replaces `voxa.ui.cli.build_scan_service` with
`voxa.testing.fakes.FakeScanService`. That is the seam SP-3 exists for: the
real service loads an XGBoost booster, a TabNet archive, two calibrators and a
SHAP explainer on construction, which is far too slow to do once per test, and
a test asserting "a flagged file exits 1" should not depend on what the models
happen to predict today. The *real* path is exercised in
`tests/integration/test_scan_service.py` and was additionally run by hand
against `C:\\Windows\\System32\\notepad.exe` when this chunk was built.

The database is a real temporary SQLite file per test via `--db`, never the
per-user path, so nothing in the suite touches real scan history.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.exc import SQLAlchemyError
from typer.testing import CliRunner

from voxa.core.exceptions import CorruptPEFile, ExtractionTimeout, NotAPEFile
from voxa.core.models.scan_result import ScanResult
from voxa.testing.fakes import FakeScanService
from voxa.ui import cli
from voxa.ui.formatters import EXIT_BENIGN, EXIT_ERROR, EXIT_RANSOMWARE

runner = CliRunner()

COMMANDS = ("scan", "scan-dir", "history", "show", "export", "version", "gui")


@pytest.fixture(autouse=True)
def fake_service(monkeypatch):
    """Autouse: no test in this file may accidentally load the real models.
    A test that wants the real thing would have to undo this deliberately."""
    monkeypatch.setattr(cli, "build_scan_service", FakeScanService)


@pytest.fixture
def db(tmp_path) -> Path:
    return tmp_path / "cli_scans.db"


@pytest.fixture
def samples(tmp_path) -> Path:
    """A folder whose file names drive `FakeScanService`'s verdicts, plus a
    .txt that `scan-dir` must ignore."""
    folder = tmp_path / "samples"
    (folder / "sub").mkdir(parents=True)
    (folder / "clean.exe").write_bytes(b"MZ clean")
    (folder / "locker.exe").write_bytes(b"MZ flagged")
    (folder / "broken.exe").write_bytes(b"not a pe")
    (folder / "notes.txt").write_text("not scannable")
    (folder / "sub" / "nested.dll").write_bytes(b"MZ nested")
    return folder


def _invoke(*args: str):
    return runner.invoke(cli.app, list(args))


# -- help and discoverability (DoD: "help text complete") ------------------


def test_root_help_lists_every_command():
    result = _invoke("--help")
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_its_own_help_text(command: str):
    result = _invoke(command, "--help")
    assert result.exit_code == 0
    assert "Usage" in result.output
    # A command whose help is only the usage line has no documentation.
    assert len(result.output.strip().splitlines()) > 3


def test_bare_invocation_shows_help_rather_than_doing_nothing():
    assert "Usage" in _invoke().output


# -- version ---------------------------------------------------------------


def test_version_reports_both_frozen_contract_versions():
    result = _invoke("version")
    assert result.exit_code == 0
    assert "feature_spec_version" in result.output
    assert "scan_result_schema_version" in result.output


def test_version_json_is_parseable():
    result = _invoke("version", "--json")
    payload = json.loads(result.stdout)
    assert payload["feature_count"] == 23


# -- scan: exit codes (task 4) ---------------------------------------------


def test_scan_benign_exits_zero(samples, db):
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    assert result.exit_code == EXIT_BENIGN
    assert "BENIGN" in result.output


def test_scan_ransomware_exits_one(samples, db):
    result = _invoke("scan", str(samples / "locker.exe"), "--db", str(db))
    assert result.exit_code == EXIT_RANSOMWARE
    assert "RANSOMWARE" in result.output


def test_scan_failure_exits_two_and_shows_the_user_message(samples, db):
    result = _invoke("scan", str(samples / "broken.exe"), "--db", str(db))
    assert result.exit_code == EXIT_ERROR
    assert "ERROR" in result.output
    assert "not a Windows executable" in result.output


def test_scan_of_a_missing_path_names_the_problem(tmp_path, db):
    result = _invoke("scan", str(tmp_path / "nope.exe"), "--db", str(db))
    assert result.exit_code == EXIT_ERROR
    assert "does not exist" in result.stderr


def test_scan_of_a_directory_points_at_scan_dir(samples, db):
    result = _invoke("scan", str(samples), "--db", str(db))
    assert result.exit_code == EXIT_ERROR
    assert "scan-dir" in result.stderr


# -- scan: output (task 2) -------------------------------------------------


def test_scan_shows_both_model_scores_and_the_caution_line(samples, db):
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    assert "XGBoost" in result.output
    assert "TabNet" in result.output
    # A short fragment, because Rich wraps the full sentence at console width
    # and the line break would make a whole-sentence match fail for a
    # formatting reason rather than a real one.
    assert "research tool" in result.output
    assert "not a replacement for" in result.output


def test_scan_json_output_validates_against_the_scan_result_contract(samples, db):
    """The chunk's own validation criterion. Re-parsing into a `ScanResult` is
    a stronger check than a schema match: it applies the frozen 23-feature
    order validator too."""
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--json")
    assert result.exit_code == EXIT_BENIGN
    restored = ScanResult.model_validate(json.loads(result.stdout))
    assert restored.verdict == "benign"
    assert len(restored.features) == 23


def test_scan_json_stdout_carries_nothing_but_json(samples, db):
    """`voxa scan f.exe --json | jq` has to work, so no table, caution line or
    progress output may land on stdout."""
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--json")
    assert result.stdout.lstrip().startswith("{")
    assert "BENIGN" not in result.stdout
    assert "research tool" not in result.stdout
    # And it has to be a complete document, not a truncated one.
    assert json.loads(result.stdout)["verdict"] == "benign"


def test_scan_json_still_sets_the_exit_code(samples, db):
    result = _invoke("scan", str(samples / "locker.exe"), "--db", str(db), "--json")
    assert result.exit_code == EXIT_RANSOMWARE
    assert json.loads(result.stdout)["verdict"] == "ransomware"


def test_scan_features_flag_adds_the_full_table(samples, db):
    without = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    with_flag = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--features")
    assert "Extracted features" not in without.output
    assert "Extracted features" in with_flag.output
    assert "max_section_entropy" in with_flag.output


# -- scan: persistence (FR-9) ----------------------------------------------


def test_scan_is_recorded_in_history_by_default(samples, db):
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    history = _invoke("history", "--db", str(db), "--json")
    assert len(json.loads(history.stdout)) == 1


def test_no_save_leaves_history_untouched(samples, db):
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--no-save")
    history = _invoke("history", "--db", str(db), "--json")
    assert json.loads(history.stdout) == []


def test_a_failed_scan_is_persisted_too(samples, db):
    """Chunk 6.3 task 5: a failure is a structured result, so it belongs in
    history rather than vanishing."""
    _invoke("scan", str(samples / "broken.exe"), "--db", str(db))
    stored = json.loads(_invoke("history", "--db", str(db), "--json").stdout)
    assert len(stored) == 1
    assert stored[0]["verdict"] == "error"
    assert stored[0]["error_message"]


# -- scan-dir (tasks 3 and 4) ----------------------------------------------


def test_scan_dir_scans_only_executables_and_skips_subfolders_by_default(samples, db):
    result = _invoke("scan-dir", str(samples), "--db", str(db), "--json")
    names = {row["file_name"] for row in json.loads(result.stdout)}
    assert names == {"clean.exe", "locker.exe", "broken.exe"}
    assert "notes.txt" not in names
    assert "nested.dll" not in names


def test_scan_dir_recursive_includes_subfolders(samples, db):
    result = _invoke("scan-dir", str(samples), "--recursive", "--db", str(db), "--json")
    names = {row["file_name"] for row in json.loads(result.stdout)}
    assert "nested.dll" in names
    assert len(names) == 4


def test_scan_dir_exit_code_lets_a_detection_outrank_a_failure(samples, db):
    """The folder holds both a flagged file and a failing one; the flagged one
    must win, or a script could miss a detection."""
    result = _invoke("scan-dir", str(samples), "--db", str(db))
    assert result.exit_code == EXIT_RANSOMWARE


def test_scan_dir_exit_code_is_two_when_only_a_failure_occurred(tmp_path, db):
    folder = tmp_path / "only_broken"
    folder.mkdir()
    (folder / "broken.exe").write_bytes(b"junk")
    assert _invoke("scan-dir", str(folder), "--db", str(db)).exit_code == EXIT_ERROR


def test_scan_dir_exit_code_is_zero_when_everything_was_benign(tmp_path, db):
    folder = tmp_path / "all_clean"
    folder.mkdir()
    (folder / "a.exe").write_bytes(b"MZ")
    (folder / "b.dll").write_bytes(b"MZ")
    assert _invoke("scan-dir", str(folder), "--db", str(db)).exit_code == EXIT_BENIGN


def test_scan_dir_prints_a_summary_with_counts_and_failures(samples, db):
    result = _invoke("scan-dir", str(samples), "--db", str(db))
    assert "3 file(s) scanned" in result.output
    assert "1 flagged" in result.output
    assert "1 failed" in result.output
    assert "broken.exe" in result.output


def test_an_empty_folder_is_reported_not_treated_as_a_failure(tmp_path, db):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _invoke("scan-dir", str(empty), "--db", str(db))
    assert result.exit_code == EXIT_BENIGN
    assert "No .exe or .dll files found" in result.stderr


def test_empty_folder_with_json_still_emits_a_valid_empty_array(tmp_path, db):
    empty = tmp_path / "empty_json"
    empty.mkdir()
    result = _invoke("scan-dir", str(empty), "--db", str(db), "--json")
    assert json.loads(result.stdout) == []


def test_scan_dir_on_a_file_says_so(samples, db):
    result = _invoke("scan-dir", str(samples / "clean.exe"), "--db", str(db))
    assert result.exit_code == EXIT_ERROR
    assert "is not a folder" in result.stderr


def test_scan_dir_json_stdout_is_a_clean_array(samples, db):
    """The progress bar renders on stderr precisely so this holds."""
    result = _invoke("scan-dir", str(samples), "--db", str(db), "--json")
    assert result.stdout.lstrip().startswith("[")
    rows = [ScanResult.model_validate(row) for row in json.loads(result.stdout)]
    assert len(rows) == 3


# -- history ---------------------------------------------------------------


def test_history_is_empty_on_a_fresh_database(db):
    result = _invoke("history", "--db", str(db))
    assert result.exit_code == 0
    assert "No scans in history" in result.output


def test_history_limit_caps_the_rows(samples, db):
    _invoke("scan-dir", str(samples), "--db", str(db))
    rows = json.loads(_invoke("history", "--db", str(db), "--limit", "2", "--json").stdout)
    assert len(rows) == 2


def test_history_verdict_filter_returns_only_that_verdict(samples, db):
    _invoke("scan-dir", str(samples), "--db", str(db))
    rows = json.loads(
        _invoke("history", "--db", str(db), "--verdict", "ransomware", "--json").stdout
    )
    assert [row["verdict"] for row in rows] == ["ransomware"]


def test_history_verdict_filter_applies_before_the_limit(samples, db):
    """A filter applied to an already-limited page would return fewer rows than
    asked for; this is the regression that would catch it."""
    _invoke("scan-dir", str(samples), "--db", str(db))
    rows = json.loads(
        _invoke("history", "--db", str(db), "--verdict", "benign", "--limit", "1", "--json").stdout
    )
    assert len(rows) == 1
    assert rows[0]["verdict"] == "benign"


def test_history_rejects_an_unknown_verdict(db):
    result = _invoke("history", "--db", str(db), "--verdict", "suspicious")
    assert result.exit_code == EXIT_ERROR
    assert "unknown verdict" in result.stderr


def test_history_rejects_a_nonsensical_limit(db):
    result = _invoke("history", "--db", str(db), "--limit", "0")
    assert result.exit_code == EXIT_ERROR


# -- show ------------------------------------------------------------------


def test_show_reopens_a_stored_scan_without_rescanning(samples, db):
    _invoke("scan", str(samples / "locker.exe"), "--db", str(db))
    result = _invoke("show", "1", "--db", str(db))
    assert result.exit_code == 0
    assert "RANSOMWARE" in result.output
    assert "locker.exe" in result.output


def test_show_json_matches_what_the_scan_emitted(samples, db):
    scanned = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--json")
    shown = _invoke("show", "1", "--db", str(db), "--json")
    original = ScanResult.model_validate(json.loads(scanned.stdout))
    reloaded = ScanResult.model_validate(json.loads(shown.stdout))
    assert reloaded == original


def test_show_reports_an_unknown_id(db):
    result = _invoke("show", "404", "--db", str(db))
    assert result.exit_code == EXIT_ERROR
    assert "no scan with id 404" in result.stderr


# -- export ----------------------------------------------------------------


def test_export_json_to_stdout_round_trips(samples, db):
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    result = _invoke("export", "1", "--db", str(db))
    assert result.exit_code == 0
    assert ScanResult.model_validate(json.loads(result.stdout)).file_name == "clean.exe"


def test_export_writes_to_a_file_when_asked(samples, db, tmp_path):
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    target = tmp_path / "out" / "scan.json"
    result = _invoke("export", "1", "--db", str(db), "--output", str(target))
    assert result.exit_code == 0
    assert target.exists()
    assert ScanResult.model_validate(json.loads(target.read_text(encoding="utf-8")))


def test_export_pdf_writes_a_valid_one_page_report(samples, db, tmp_path):
    """Chunk 7.3's report service, reached through the CLI. The PDF's *content*
    is asserted in tests/unit/test_report_service.py, where it can be read back
    without a display; what matters here is that the command produces one."""
    pypdf = pytest.importorskip("pypdf")

    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    target = tmp_path / "report.pdf"
    result = _invoke("export", "1", "--db", str(db), "--format", "pdf", "--output", str(target))

    assert result.exit_code == 0
    assert target.read_bytes().startswith(b"%PDF-")
    assert len(pypdf.PdfReader(target).pages) == 1
    text = pypdf.PdfReader(target).pages[0].extract_text()
    assert "clean.exe" in text


def test_export_pdf_requires_an_output_path(samples, db):
    """A PDF is binary; writing it into a terminal would corrupt the stream and
    tell the user nothing."""
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    result = _invoke("export", "1", "--db", str(db), "--format", "pdf")
    assert result.exit_code == EXIT_ERROR
    assert "--output" in result.stderr


def test_the_gui_and_the_cli_export_the_same_json(samples, db, tmp_path):
    """Both go through `voxa/services/report_service.py`, so a report cannot
    differ depending on which interface produced it."""
    from voxa.db.session import open_repository
    from voxa.services.report_service import build_json

    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    from_cli = _invoke("export", "1", "--db", str(db)).stdout
    with open_repository(db) as repository:
        stored = repository.get_by_id(1)
    assert from_cli == build_json(stored)


def test_export_rejects_an_unknown_format(samples, db):
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    result = _invoke("export", "1", "--db", str(db), "--format", "xml")
    assert result.exit_code == EXIT_ERROR
    assert "unknown format" in result.stderr


def test_export_reports_an_unknown_id(db):
    result = _invoke("export", "404", "--db", str(db))
    assert result.exit_code == EXIT_ERROR


# -- gui launcher ----------------------------------------------------------


def test_gui_command_launches_the_window_and_returns_its_exit_code(monkeypatch, tmp_path):
    """The command's own job is argument handling and exit-code propagation;
    the window itself is covered by tests/integration/test_gui.py."""
    calls: list[dict] = []

    def fake_run_gui(db_path=None, file_to_scan=None, **kwargs):
        calls.append({"db_path": db_path, "file_to_scan": file_to_scan})
        return 0

    monkeypatch.setattr("voxa.ui.gui.app.run_gui", fake_run_gui)
    db = tmp_path / "gui.db"
    result = _invoke("gui", "--db", str(db))

    assert result.exit_code == 0
    assert calls == [{"db_path": db, "file_to_scan": None}]


def test_gui_command_preselects_a_path_without_scanning_it(monkeypatch, samples):
    captured: list[Path | None] = []

    def fake_run_gui(db_path=None, file_to_scan=None, **kwargs):
        captured.append(file_to_scan)
        return 0

    monkeypatch.setattr("voxa.ui.gui.app.run_gui", fake_run_gui)
    target = samples / "clean.exe"
    assert _invoke("gui", str(target)).exit_code == 0
    assert captured == [target]


def test_gui_command_rejects_a_missing_preselected_path(monkeypatch, tmp_path):
    def fake_run_gui(**kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("the window should not open for a missing file")

    monkeypatch.setattr("voxa.ui.gui.app.run_gui", fake_run_gui)
    result = _invoke("gui", str(tmp_path / "ghost.exe"))
    assert result.exit_code == EXIT_ERROR
    assert "does not exist" in result.stderr


# -- error handling (task 5) -----------------------------------------------


@pytest.mark.parametrize(
    ("exception", "expected_fragment"),
    [
        (NotAPEFile("bad magic"), "not a Windows executable"),
        (CorruptPEFile("truncated"), "structure is corrupt"),
        (ExtractionTimeout("too slow"), "timed out"),
        (SQLAlchemyError("locked"), "database could not be opened"),
        (PermissionError(13, "Access is denied"), "Access is denied"),
    ],
)
def test_every_mapped_failure_becomes_its_user_facing_message(
    monkeypatch, samples, db, exception: Exception, expected_fragment: str
):
    """Task 5's actual requirement: each exception class maps to a clear
    message. The typed file errors already carry a `user_message` written for
    this purpose, so the test asserts the CLI uses *that* rather than
    `str(exception)` -- "bad magic" and "truncated" must not reach the user."""

    def explode(_repository):
        raise exception

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))

    assert result.exit_code == EXIT_ERROR
    assert expected_fragment in result.stderr
    assert "Traceback" not in result.stderr


def test_a_file_error_message_does_not_leak_its_internal_detail(monkeypatch, samples, db):
    def explode(_repository):
        raise NotAPEFile("offset 0x3c points past EOF")

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    assert "0x3c" not in result.stderr


def test_verbose_adds_the_traceback_to_a_mapped_failure_too(monkeypatch, samples, db):
    def explode(_repository):
        raise NotAPEFile("bad magic")

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--verbose")
    assert "Traceback" in result.stderr


def test_an_unexpected_failure_never_prints_a_stack_trace(monkeypatch, samples, db):
    def explode(_repository):
        raise RuntimeError("the booster file is a potato")

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))

    assert result.exit_code == EXIT_ERROR
    assert "Traceback" not in result.stderr
    assert "the booster file is a potato" in result.stderr
    assert "--verbose" in result.stderr


def test_verbose_opts_into_the_full_traceback(monkeypatch, samples, db):
    def explode(_repository):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db), "--verbose")

    assert result.exit_code == EXIT_ERROR
    assert "Traceback" in result.stderr


def test_a_missing_model_bundle_explains_how_to_rebuild_it(monkeypatch, samples, db):
    from voxa.core.inference.engine import ModelBundleError

    def explode(_repository):
        raise ModelBundleError("xgboost_v1.json is missing")

    monkeypatch.setattr(cli, "build_scan_service", explode)
    result = _invoke("scan", str(samples / "clean.exe"), "--db", str(db))

    assert result.exit_code == EXIT_ERROR
    assert "export_inference_bundle" in result.stderr
    assert "Traceback" not in result.stderr


def test_the_database_is_created_on_first_use_at_the_given_path(samples, db):
    assert not db.exists()
    _invoke("scan", str(samples / "clean.exe"), "--db", str(db))
    assert db.exists()
