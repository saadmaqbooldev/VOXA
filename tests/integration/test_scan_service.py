"""End-to-end integration tests for the scan orchestrator. Roadmap Chunk 6.3
validation: every FR-8 field populated on committed benign fixtures, a
malformed file producing a persisted error result rather than a crash, and the
total scan time recorded and within the agreed budget.

Needs a real exported bundle in `models/` (gitignored per ADR-0003), so these
skip on a fresh clone that has not run training. The rule engine's own tests
(`tests/unit/test_rules.py`) need no artifacts and always run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.inference.engine import reset_engine
from voxa.core.inference.registry import MANIFEST_NAME
from voxa.core.models.scan_result import ScanResult
from voxa.db.repository import ScanRepository
from voxa.db.session import create_all, create_db_engine, create_session_factory
from voxa.services.scan_service import ScanService

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
PE_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "pe"
MALFORMED_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "malformed"

# docs/charter.md's single-scan detection-time target, including explanation.
DETECTION_TIME_BUDGET_MS = 5000

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / MANIFEST_NAME).exists(),
    reason="No exported bundle in models/; run training.models.export_inference_bundle.",
)


@pytest.fixture(scope="module", autouse=True)
def _reset_singleton():
    reset_engine()
    yield
    reset_engine()


@pytest.fixture
def repo(tmp_path):
    engine = create_db_engine(tmp_path / "scans.db")
    create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        yield ScanRepository(session)
    engine.dispose()


@pytest.fixture
def service(repo):
    return ScanService(repository=repo)


# --- FR-8: every reported field is populated ---------------------------------


def test_scan_populates_every_fr8_field(service):
    result = service.scan(PE_FIXTURES / "minimal_exe.exe")

    # File information.
    assert result.file_name == "minimal_exe.exe"
    assert result.file_path.endswith("minimal_exe.exe")
    assert len(result.sha256) == 64
    assert result.file_size > 0
    assert result.scanned_at is not None

    # Detection result and confidence (FR-3).
    assert result.verdict in ("ransomware", "benign")
    assert 0.0 <= result.ensemble_confidence <= 1.0

    # Per-model predictions (FR-4).
    assert 0.0 <= result.xgb_probability <= 1.0
    assert 0.0 <= result.tabnet_probability <= 1.0
    assert isinstance(result.models_agreed, bool)

    # The 23 extracted features (FR-5) in frozen order.
    assert tuple(result.features.keys()) == FEATURE_NAMES

    # Explanation (FR-6): ranked, non-empty, human-readable.
    assert len(result.explanations) == 5
    assert [e.rank for e in result.explanations] == [1, 2, 3, 4, 5]
    assert all(e.rendered_text for e in result.explanations)
    assert all(e.feature_name in FEATURE_NAMES for e in result.explanations)

    # Provenance and timing.
    assert result.spec_version == FEATURE_SPEC_VERSION
    assert result.model_version
    assert result.duration_ms > 0
    assert result.error_message is None


def test_scan_records_every_stage_timing(service):
    """Chunk 6.2 task 6: detection time measured per stage, not estimated."""
    result = service.scan(PE_FIXTURES / "minimal_exe.exe")
    timings = result.timings

    for stage in (
        timings.extraction_ms,
        timings.preprocess_ms,
        timings.xgboost_ms,
        timings.tabnet_ms,
        timings.ensemble_ms,
        timings.explain_ms,
    ):
        assert stage > 0, "every stage the orchestrator runs must be measured"

    # The per-stage total cannot exceed the wall-clock total it decomposes.
    assert timings.total_ms <= result.duration_ms + 1.0


def test_scan_is_within_the_detection_time_budget(service):
    result = service.scan(PE_FIXTURES / "minimal_exe.exe")
    assert result.duration_ms < DETECTION_TIME_BUDGET_MS


@pytest.mark.parametrize(
    "fixture_name", ["minimal_exe.exe", "minimal_dll.dll", "minimal_pe32plus.exe"]
)
def test_scan_succeeds_on_every_committed_benign_fixture(service, fixture_name):
    result = service.scan(PE_FIXTURES / fixture_name)
    assert result.verdict != "error"
    assert result.error_message is None
    assert len(result.features) == len(FEATURE_NAMES)


# --- Task 5: failures are structured, persisted results, never exceptions -----


@pytest.mark.parametrize(
    "fixture_name",
    ["zero_byte.exe", "text_renamed.exe", "truncated_dos_header_only.exe"],
)
def test_malformed_file_produces_a_persisted_error_result(service, repo, fixture_name):
    result = service.scan(MALFORMED_FIXTURES / fixture_name)

    assert result.verdict == "error"
    assert result.error_message  # the exception's non-technical user_message
    assert result.features == {}
    assert result.explanations == ()

    # Persisted, reloadable, and identical -- not swallowed.
    stored = repo.list_recent(limit=1)
    assert len(stored) == 1
    assert stored[0] == result


def test_missing_file_produces_an_error_result_not_an_exception(service, tmp_path):
    result = service.scan(tmp_path / "does_not_exist.exe")
    assert result.verdict == "error"
    assert result.error_message
    # No bytes to hash, so the hash is honestly empty rather than fabricated.
    assert result.sha256 == ""


def test_error_result_confidence_is_not_presented_as_a_real_score(service):
    result = service.scan(MALFORMED_FIXTURES / "zero_byte.exe")
    assert result.verdict == "error"
    assert result.ensemble_confidence == 0.0
    assert result.models_agreed is False


# --- FR-9: persistence ---------------------------------------------------------


def test_scan_persists_a_round_trippable_result(service, repo):
    result = service.scan(PE_FIXTURES / "minimal_exe.exe")

    assert repo.count() == 1
    reloaded = repo.list_recent(limit=1)[0]
    assert reloaded == result
    # The per-stage timings survive the round trip through the JSON column.
    assert reloaded.timings.total_ms == pytest.approx(result.timings.total_ms)


def test_scan_is_findable_by_hash_afterwards(service, repo):
    result = service.scan(PE_FIXTURES / "minimal_exe.exe")
    found = repo.search_by_hash(result.sha256)
    assert len(found) == 1
    assert found[0].sha256 == result.sha256


def test_scan_without_a_repository_still_returns_a_result():
    """The service must work with persistence disabled -- the CLI may want a
    one-off scan that leaves no history."""
    result = ScanService(repository=None).scan(PE_FIXTURES / "minimal_exe.exe")
    assert isinstance(result, ScanResult)
    assert result.verdict != "error"


# --- Task 4: batch scanning with a progress callback --------------------------


def test_scan_batch_scans_every_path_and_reports_progress(service, repo):
    paths = [
        PE_FIXTURES / "minimal_exe.exe",
        PE_FIXTURES / "minimal_dll.dll",
        MALFORMED_FIXTURES / "zero_byte.exe",
    ]
    seen: list[tuple[int, int, str]] = []

    results = service.scan_batch(paths, progress=lambda i, n, r: seen.append((i, n, r.verdict)))

    assert len(results) == 3
    # A failed file still advances the callback, because scan() returns an
    # error result rather than raising out of the batch.
    assert [i for i, _, _ in seen] == [1, 2, 3]
    assert all(n == 3 for _, n, _ in seen)
    assert seen[2][2] == "error"
    assert repo.count() == 3


def test_scan_batch_works_without_a_progress_callback(service):
    results = service.scan_batch([PE_FIXTURES / "minimal_exe.exe"])
    assert len(results) == 1


def test_scan_batch_on_an_empty_list_is_a_noop(service, repo):
    assert service.scan_batch([]) == []
    assert repo.count() == 0


# --- Determinism --------------------------------------------------------------


def test_repeated_scans_of_the_same_file_agree(service):
    first = service.scan(PE_FIXTURES / "minimal_exe.exe")
    second = service.scan(PE_FIXTURES / "minimal_exe.exe")

    assert first.verdict == second.verdict
    assert first.ensemble_confidence == second.ensemble_confidence
    assert first.sha256 == second.sha256
    assert first.suspicious_characteristics == second.suspicious_characteristics
