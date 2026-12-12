"""Integration tests against a real temporary SQLite file, not a mock
(roadmap Chunk 6.1 subtask: "Integration tests against a temporary SQLite
file, not a mock"). Nothing here touches the real per-user database -- every
test is given an explicit path under pytest's tmp_path.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.models.scan_result import ExplanationEntry, ScanResult
from voxa.db.models import ScanExplanation, ScanFeature
from voxa.db.repository import ScanRepository, verdict_of
from voxa.db.session import create_all, create_db_engine, create_session_factory

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def session(tmp_path):
    engine = create_db_engine(tmp_path / "scans.db")
    create_all(engine)
    factory = create_session_factory(engine)
    with factory() as s:
        yield s
    engine.dispose()


@pytest.fixture
def repo(session):
    return ScanRepository(session)


def _scan_result(
    sha256: str = "a" * 64,
    scanned_at: datetime | None = None,
    verdict: str = "ransomware",
    with_features: bool = True,
) -> ScanResult:
    return ScanResult(
        file_name="sample.exe",
        file_path=r"C:\samples\sample.exe",
        sha256=sha256,
        file_size=98_304,
        scanned_at=scanned_at or datetime(2026, 10, 2, 9, 30, 0),
        verdict=verdict,  # type: ignore[arg-type]
        ensemble_confidence=0.8123,
        xgb_probability=0.8456,
        tabnet_probability=0.7311,
        models_agreed=True,
        model_version="bundle_v1",
        spec_version=FEATURE_SPEC_VERSION,
        duration_ms=412.75,
        features=(
            {name: float(i) + 0.5 for i, name in enumerate(FEATURE_NAMES)} if with_features else {}
        ),
        explanations=(
            ExplanationEntry(
                feature_name="max_section_entropy",
                attribution_value=1.2345,
                rank=1,
                rendered_text="The highest single-section entropy is 7.80 bits ...",
            ),
            ExplanationEntry(
                feature_name="imported_function_count",
                attribution_value=-0.5432,
                rank=2,
                rendered_text="The number of imported functions is 12 ...",
            ),
        ),
        suspicious_characteristics=("very high section entropy", "no digital signature"),
    )


def test_round_trip_is_field_for_field_identical(repo):
    """Chunk 6.1's validation criterion: save a ScanResult, reload it, assert
    field-for-field equality including the feature vector and explanations."""
    original = _scan_result()
    scan_id = repo.save(original)

    reloaded = repo.get_by_id(scan_id)
    assert reloaded is not None
    assert reloaded == original


def test_round_trip_preserves_frozen_feature_order(repo):
    scan_id = repo.save(_scan_result())
    reloaded = repo.get_by_id(scan_id)
    assert reloaded is not None
    assert tuple(reloaded.features.keys()) == FEATURE_NAMES


def test_get_by_id_returns_none_for_unknown_id(repo):
    assert repo.get_by_id(12345) is None


def test_list_recent_orders_newest_first_and_respects_limit(repo):
    base = datetime(2026, 10, 1, 12, 0, 0)
    for offset in range(5):
        repo.save(_scan_result(sha256=f"{offset:064d}", scanned_at=base + timedelta(hours=offset)))

    recent = repo.list_recent(limit=3)
    assert len(recent) == 3
    timestamps = [r.scanned_at for r in recent]
    assert timestamps == sorted(timestamps, reverse=True)


def test_search_by_hash_finds_every_scan_of_that_file(repo):
    target = "b" * 64
    repo.save(_scan_result(sha256=target, scanned_at=datetime(2026, 10, 1, 8, 0, 0)))
    repo.save(_scan_result(sha256=target, scanned_at=datetime(2026, 10, 2, 8, 0, 0)))
    repo.save(_scan_result(sha256="c" * 64))

    found = repo.search_by_hash(target)
    assert len(found) == 2
    assert all(r.sha256 == target for r in found)
    assert found[0].scanned_at > found[1].scanned_at


def test_search_by_hash_is_empty_for_unknown_hash(repo):
    repo.save(_scan_result())
    assert repo.search_by_hash("f" * 64) == []


def test_delete_removes_the_scan_and_its_child_rows(repo, session):
    scan_id = repo.save(_scan_result())
    assert session.query(ScanFeature).count() == len(FEATURE_NAMES)
    assert session.query(ScanExplanation).count() == 2

    assert repo.delete(scan_id) is True
    assert repo.get_by_id(scan_id) is None
    assert session.query(ScanFeature).count() == 0
    assert session.query(ScanExplanation).count() == 0


def test_delete_returns_false_for_unknown_id(repo):
    assert repo.delete(999) is False


def test_error_result_with_no_features_round_trips(repo):
    """Chunk 6.3 task 5 needs a failed scan to persist as a structured result;
    an error result legitimately has no extracted features."""
    failed = _scan_result(verdict="error", with_features=False).model_copy(
        update={"error_message": "Not a PE file."}
    )
    scan_id = repo.save(failed)

    reloaded = repo.get_by_id(scan_id)
    assert reloaded is not None
    assert reloaded.verdict == "error"
    assert reloaded.error_message == "Not a PE file."
    assert reloaded.features == {}


def test_count_and_export_cover_every_saved_scan(repo):
    for offset in range(3):
        repo.save(_scan_result(sha256=f"{offset:064d}"))

    assert repo.count() == 3
    exported = repo.export()
    assert len(exported) == 3
    # Must be plain JSON-serializable data, not ORM rows or pydantic objects.
    assert all(isinstance(entry, dict) for entry in exported)
    assert exported[0]["sha256"]


def test_delete_older_than_prunes_history_and_leaves_newer_rows(repo, session):
    old = datetime(2026, 1, 1, 0, 0, 0)
    new = datetime(2026, 10, 2, 0, 0, 0)
    repo.save(_scan_result(sha256="0" * 64, scanned_at=old))
    repo.save(_scan_result(sha256="1" * 64, scanned_at=old))
    repo.save(_scan_result(sha256="2" * 64, scanned_at=new))

    removed = repo.delete_older_than(datetime(2026, 6, 1, 0, 0, 0))
    assert removed == 2
    assert repo.count() == 1
    # The pruned scans' child rows must go too, or the database grows without
    # bound in exactly the way task 6 exists to prevent.
    assert session.query(ScanFeature).count() == len(FEATURE_NAMES)
    assert session.query(ScanExplanation).count() == 2


def test_delete_older_than_is_a_noop_when_nothing_is_old_enough(repo):
    repo.save(_scan_result(scanned_at=datetime(2026, 10, 2, 0, 0, 0)))
    assert repo.delete_older_than(datetime(2026, 1, 1, 0, 0, 0)) == 0
    assert repo.count() == 1


# -- Chunk 7.3's history queries -------------------------------------------


def _populate(repo) -> None:
    base = datetime(2026, 9, 1, 10, 0, 0)
    repo.save(_scan_result(sha256="a" * 64, scanned_at=base, verdict="ransomware"))
    repo.save(_scan_result(sha256="b" * 64, scanned_at=base + timedelta(days=10), verdict="benign"))
    repo.save(_scan_result(sha256="c" * 64, scanned_at=base + timedelta(days=20), verdict="benign"))
    failed = _scan_result(
        sha256="d" * 64, scanned_at=base + timedelta(days=30), verdict="error", with_features=False
    ).model_copy(update={"error_message": "Not a PE file.", "ensemble_confidence": 0.0})
    repo.save(failed)


def test_search_with_no_criteria_returns_everything_newest_first(repo):
    _populate(repo)
    found = repo.search()
    assert len(found) == 4
    assert found[0].scanned_at > found[-1].scanned_at


def test_search_filters_by_verdict(repo):
    _populate(repo)
    assert [r.verdict for r in repo.search(verdict="benign")] == ["benign", "benign"]
    assert len(repo.search(verdict="error")) == 1


def test_search_filters_by_file_name_case_insensitively(repo):
    _populate(repo)
    assert len(repo.search(file_name="SAMPLE")) == 4
    assert repo.search(file_name="nothing-like-this") == []


def test_search_filters_by_exact_hash_ignoring_case(repo):
    _populate(repo)
    assert len(repo.search(sha256=("A" * 64))) == 1
    # A partial hash is not something anybody means to search for.
    assert repo.search(sha256="a" * 32) == []


def test_search_filters_by_date_range_inclusively(repo):
    _populate(repo)
    base = datetime(2026, 9, 1, 10, 0, 0)
    assert len(repo.search(since=base, until=base)) == 1, "an exact boundary must be included"
    assert len(repo.search(since=base + timedelta(days=10))) == 3
    assert len(repo.search(until=base + timedelta(days=10))) == 2


def test_search_combines_criteria(repo):
    _populate(repo)
    base = datetime(2026, 9, 1, 10, 0, 0)
    found = repo.search(verdict="benign", since=base + timedelta(days=15))
    assert len(found) == 1
    assert found[0].sha256 == "c" * 64


def test_search_applies_its_filter_before_the_limit(repo):
    """The regression this exists for: filtering an already-limited page in
    Python would return fewer rows than `limit` asked for."""
    _populate(repo)
    found = repo.search(verdict="benign", limit=2)
    assert len(found) == 2
    assert all(r.verdict == "benign" for r in found)


def test_search_returns_complete_results_so_reopening_needs_no_rescan(repo):
    """Chunk 7.3 task 2 depends on this: the history view reopens a row from what
    `search` already returned, explanations and features included."""
    _populate(repo)
    found = repo.search(verdict="ransomware")[0]
    assert len(found.features) == len(FEATURE_NAMES)
    assert len(found.explanations) == 2


def test_ids_for_recovers_primary_keys_for_displayed_results(repo):
    _populate(repo)
    results = repo.search()
    ids = repo.ids_for(results)
    assert len(ids) == len(results)
    assert repo.get_by_id(ids[0]) == results[0]


def test_ids_for_skips_a_result_that_is_no_longer_stored(repo):
    _populate(repo)
    results = repo.search()
    repo.delete(repo.ids_for([results[0]])[0])
    assert len(repo.ids_for(results)) == len(results) - 1


def test_statistics_counts_scans_detections_and_failures(repo):
    _populate(repo)
    stats = repo.statistics()
    assert stats["scans"] == 4
    assert stats["detections"] == 1
    assert stats["failures"] == 1


def test_statistics_excludes_failures_from_the_average_confidence(repo):
    """A failed scan stores 0.0 as a documented placeholder. Averaging it in
    would drag the figure down in proportion to how many files failed to parse,
    which is not what "average confidence" means to a reader."""
    _populate(repo)
    scored = [r.ensemble_confidence for r in repo.search() if r.verdict != "error"]
    assert repo.statistics()["average_confidence"] == pytest.approx(sum(scored) / len(scored))


def test_statistics_on_an_empty_database_is_all_zeros(repo):
    stats = repo.statistics()
    assert stats == {"scans": 0, "detections": 0, "failures": 0, "average_confidence": 0.0}


def test_delete_all_removes_every_scan_and_its_child_rows(repo, session):
    _populate(repo)
    assert repo.delete_all() == 4
    assert repo.count() == 0
    assert session.query(ScanFeature).count() == 0
    assert session.query(ScanExplanation).count() == 0


def test_delete_all_on_an_empty_database_is_a_noop(repo):
    assert repo.delete_all() == 0


def test_verdict_of_uses_the_threshold_not_a_hardcoded_half():
    assert verdict_of(0.80, threshold=0.7358) == "ransomware"
    assert verdict_of(0.60, threshold=0.7358) == "benign"


def test_database_file_is_created_on_first_use(tmp_path):
    db_path = tmp_path / "nested" / "dir" / "scans.db"
    assert not db_path.exists()

    engine = create_db_engine(db_path)
    create_all(engine)
    engine.dispose()

    assert db_path.exists()


def _alembic(db_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-x",
            f"db_url=sqlite:///{db_path.as_posix()}",
            *args,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


@pytest.mark.slow
def test_migration_applies_to_an_empty_database(tmp_path):
    db_path = tmp_path / "migrate_empty.db"
    result = _alembic(db_path, "upgrade", "head")
    assert result.returncode == 0, result.stderr
    assert db_path.exists()

    engine = create_db_engine(db_path)
    factory = create_session_factory(engine)
    with factory() as s:
        # The schema the migration produced must actually accept a real save.
        assert ScanRepository(s).count() == 0
    engine.dispose()


@pytest.mark.slow
def test_second_migration_applies_to_a_populated_database_preserving_data(tmp_path):
    """The roadmap's "migration applies ... to one with data" criterion, now
    genuinely testable: revision 79f19d71a8da adds `scans.stage_timings` on top
    of the initial revision, so a database populated under revision 1 can be
    upgraded and must come out with its rows intact and the new column NULL."""
    db_path = tmp_path / "migrate_upgrade.db"
    assert _alembic(db_path, "upgrade", "3fcd6abebe9c").returncode == 0

    # Written with raw SQL against the revision-1 column set, because the
    # current ORM model knows about `stage_timings` and could not have produced
    # this row -- which is precisely the situation being tested.
    legacy = sqlite3.connect(db_path)
    legacy.execute(
        """INSERT INTO scans (
               file_name, file_path, sha256, file_size, scanned_at, verdict,
               ensemble_confidence, xgb_probability, tabnet_probability,
               models_agreed, model_version, spec_version, duration_ms,
               suspicious_characteristics, error_message
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "sample.exe",
            r"C:\samples\sample.exe",
            "a" * 64,
            98_304,
            "2026-10-02 09:30:00.000000",
            "ransomware",
            0.8123,
            0.8456,
            0.7311,
            1,
            "bundle_v1",
            FEATURE_SPEC_VERSION,
            412.75,
            "[]",
            None,
        ),
    )
    legacy.executemany(
        "INSERT INTO scan_features (scan_id, feature_name, value) VALUES (1, ?, ?)",
        [(name, float(i)) for i, name in enumerate(FEATURE_NAMES)],
    )
    legacy.commit()
    legacy.close()

    assert _alembic(db_path, "upgrade", "head").returncode == 0

    engine = create_db_engine(db_path)
    factory = create_session_factory(engine)
    with factory() as s:
        repo = ScanRepository(s)
        assert repo.count() == 1, "the pre-existing row must survive the upgrade"
        reloaded = repo.list_recent(limit=1)[0]
        assert reloaded.file_name == "sample.exe"
        assert len(reloaded.features) == len(FEATURE_NAMES)
        # Written before the column existed, so there is nothing to report --
        # all-zero timings is the honest representation, not invented numbers.
        assert reloaded.timings.total_ms == 0.0
    engine.dispose()


@pytest.mark.slow
def test_migration_round_trips_on_a_database_with_data(tmp_path):
    """Data survives a re-run at head, and a full downgrade/upgrade cycle
    completes cleanly against a populated file (a down-migration to base
    necessarily drops the tables it created, so the data going with it is
    correct behaviour rather than a failure)."""
    db_path = tmp_path / "migrate_data.db"
    assert _alembic(db_path, "upgrade", "head").returncode == 0

    engine = create_db_engine(db_path)
    factory = create_session_factory(engine)
    with factory() as s:
        ScanRepository(s).save(_scan_result())
    engine.dispose()

    # Re-running at head is a no-op that must not disturb existing rows.
    assert _alembic(db_path, "upgrade", "head").returncode == 0
    engine = create_db_engine(db_path)
    factory = create_session_factory(engine)
    with factory() as s:
        assert ScanRepository(s).count() == 1
    engine.dispose()

    assert _alembic(db_path, "downgrade", "base").returncode == 0
    assert _alembic(db_path, "upgrade", "head").returncode == 0
