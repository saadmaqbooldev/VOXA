"""Detection time against the agreed budget. Roadmap Chunk 8.2 task 6.

The charter's figure is **"Detection time (single scan, CPU) ≤ 5 seconds
including explanation"** (`docs/charter.md`), so that is what is asserted here,
with the real bundle and real files -- a performance test over fakes measures
nothing.

Two timings are distinguished, because conflating them would either make the
test meaningless or make it fail for the wrong reason:

- **Warm scan** — the budgeted number. The engine is a load-once process
  singleton (Chunk 6.2), so every scan after the first pays only extraction,
  preprocessing, both models, the ensemble and SHAP. This is what a user
  experiences for all but their first file, and what the charter's budget is
  about.
- **Cold start** — loading the booster, the TabNet archive, two calibrators and
  the SHAP explainer. Measured and *reported* rather than budgeted, because it
  is a one-off per process and is not detection time. It was measured at ~61s on
  a cold filesystem cache while Chunk 7.2 was built, which is precisely why the
  GUI loads models on a worker thread; see `docs/limitations.md`.

The assertions use generous multiples of observed times rather than tight
bounds. A CI runner is shared, throttled hardware and a test that fails when a
neighbour's build starts is a test people learn to ignore.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from voxa.core.features import extract_features
from voxa.core.inference.engine import get_engine
from voxa.services.scan_service import ScanService

pytestmark = pytest.mark.slow

# docs/charter.md: "Detection time (single scan, CPU) | <= 5 seconds including
# explanation". Asserted as the hard budget.
DETECTION_BUDGET_MS = 5_000.0

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "pe"
WARMUP_RUNS = 2
TIMED_RUNS = 5


@pytest.fixture(scope="module")
def service() -> ScanService:
    """No repository: a performance test should measure the scan, not SQLite."""
    service = ScanService(repository=None)
    # Force the load here so the first timed scan is not paying for it.
    service._engine.self_test()
    return service


@pytest.fixture(scope="module")
def sample() -> Path:
    path = FIXTURES / "minimal_exe.exe"
    assert path.exists(), "the committed PE fixture is required for the performance test"
    return path


def _pure_python_tracer_active() -> bool:
    """True when coverage is tracing *and* its C accelerator is unavailable.

    Measured on this project's Windows host, where Smart App Control / WDAC blocks
    `coverage.tracer`: the pure-Python fallback traces every line of
    `voxa/core/features/entropy.py` -- the Shannon-entropy loop over section bytes,
    which is what extraction time consists of -- and inflates it **6.7x**. The same
    test file measured 1,326 ms/MB under coverage and 197 ms/MB without it, and
    `mshtml.dll` took 28,383 ms against 6,904 ms.

    A timing assertion run under that multiplier is measuring the tracer, not the code,
    so the two tests that compare measured durations skip with a reason rather than
    fail. The budget tests are left alone: they still pass, and an inflated reading is
    a conservative one there.
    """
    try:
        import coverage
    except ImportError:  # pragma: no cover - coverage is a dev dependency
        return False
    if coverage.Coverage.current() is None:
        return False
    try:
        import coverage.tracer  # noqa: F401
    except ImportError:
        return True
    return False  # pragma: no cover - host-dependent


requires_real_timing = pytest.mark.skipif(
    _pure_python_tracer_active(),
    reason=(
        "coverage's C tracer is blocked on this host, and its pure-Python fallback "
        "inflates extraction ~6.7x (1,326 vs 197 ms/MB measured), so a duration "
        "comparison here would measure the tracer. Re-run with --no-cov."
    ),
)


def _time_scans(service: ScanService, path: Path, runs: int) -> list[float]:
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        service.scan(path)
        timings.append((time.perf_counter() - started) * 1000)
    return timings


# -- the budget ------------------------------------------------------------


def test_a_warm_scan_is_within_the_charter_budget(service, sample, capsys):
    _time_scans(service, sample, WARMUP_RUNS)
    timings = _time_scans(service, sample, TIMED_RUNS)

    worst = max(timings)
    median = sorted(timings)[len(timings) // 2]
    with capsys.disabled():
        print(
            f"\n  warm scan: median {median:.0f} ms, worst {worst:.0f} ms "
            f"over {TIMED_RUNS} runs (budget {DETECTION_BUDGET_MS:.0f} ms)"
        )

    assert worst < DETECTION_BUDGET_MS, (
        f"slowest warm scan took {worst:.0f} ms, over the charter's "
        f"{DETECTION_BUDGET_MS:.0f} ms detection-time budget"
    )


def test_the_scan_reports_its_own_duration_consistently(service, sample):
    """`ScanResult.duration_ms` is what the GUI and the Phase 8 evaluation quote,
    so it has to agree with a wall-clock measurement rather than being a number
    nobody checked."""
    started = time.perf_counter()
    result = service.scan(sample)
    wall_ms = (time.perf_counter() - started) * 1000

    assert result.duration_ms <= wall_ms + 50, "reported duration exceeds wall clock"
    assert result.duration_ms > 0
    # The per-stage breakdown must account for most of it; the remainder is
    # hashing and orchestration, which no stage claims.
    assert result.timings.total_ms <= result.duration_ms + 1e-6


def test_every_stage_is_recorded_for_a_successful_scan(service, sample):
    """The Phase 8 evaluation chapter reports detection time *per stage*, so a
    silently-zero stage would become a false claim in the report."""
    timings = service.scan(sample).timings
    for stage in ("extraction_ms", "preprocess_ms", "xgboost_ms", "tabnet_ms", "explain_ms"):
        assert getattr(timings, stage) > 0.0, f"{stage} was not measured"


def test_explanation_is_the_dominant_cost_as_documented(service, sample, capsys):
    """Not a budget -- a recorded shape. SHAP dominates a VOXA scan, which is why
    `explain_predictions=False` exists as an option at all, and if that ever
    stops being true the documentation in docs/explainability.md is stale."""
    timings = service.scan(sample).timings
    with capsys.disabled():
        print(
            f"\n  stages: extraction {timings.extraction_ms:.1f} ms, "
            f"preprocess {timings.preprocess_ms:.2f} ms, "
            f"xgboost {timings.xgboost_ms:.1f} ms, tabnet {timings.tabnet_ms:.1f} ms, "
            f"explain {timings.explain_ms:.1f} ms"
        )
    assert timings.explain_ms > timings.xgboost_ms


@requires_real_timing
def test_skipping_explanation_is_measurably_faster(sample, capsys):
    """The documented escape hatch for batch work, verified to actually help."""
    fast = ScanService(repository=None, explain_predictions=False)
    fast.scan(sample)  # warm
    with_explain = ScanService(repository=None)
    with_explain.scan(sample)

    fast_ms = min(_time_scans(fast, sample, 3))
    slow_ms = min(_time_scans(with_explain, sample, 3))
    with capsys.disabled():
        print(f"\n  without explanation {fast_ms:.0f} ms vs with {slow_ms:.0f} ms")
    assert fast_ms < slow_ms


# -- batch and large-file behaviour ----------------------------------------


def test_a_batch_scan_stays_within_budget_per_file(service, capsys):
    """Nothing in the pipeline should accumulate per-file cost -- a leak would
    show up as the last file being slower than the first."""
    paths = sorted(FIXTURES.glob("*"))
    assert len(paths) >= 3

    started = time.perf_counter()
    results = service.scan_batch(paths)
    total_ms = (time.perf_counter() - started) * 1000

    per_file = total_ms / len(results)
    with capsys.disabled():
        print(f"\n  batch of {len(results)}: {total_ms:.0f} ms total, {per_file:.0f} ms per file")
    assert per_file < DETECTION_BUDGET_MS
    assert all(r.duration_ms < DETECTION_BUDGET_MS for r in results)


# Measured during Chunk 8.2: extraction costs ~256 ms/MB (Shannon entropy over
# section bytes dominates) on top of ~195 ms of fixed cost, so the charter's
# 5,000 ms budget is breached somewhere around 19 MB. Recorded in
# docs/limitations.md with the measurements behind it.
MEASURED_EXTRACTION_MS_PER_MB = 256.0
BUDGET_BREACH_SIZE_MB = 19.0


def test_a_real_typical_binary_stays_within_budget(service, capsys):
    """A committed fixture is a few kilobytes; the budget has to hold on a real
    Windows executable too. Deliberately a *typical* one (a few hundred KB):
    that is what the charter's figure describes, and it leaves enough margin that
    the assertion does not depend on what else the machine is doing."""
    candidates = [
        Path(r"C:\Windows\System32\notepad.exe"),
        Path(r"C:\Windows\System32\calc.exe"),
        Path(r"C:\Windows\System32\where.exe"),
    ]
    sample = next((p for p in candidates if p.exists()), None)
    if sample is None:  # pragma: no cover - host-dependent
        pytest.skip("no system binary available on this host")

    size_mb = sample.stat().st_size / (1024 * 1024)
    service.scan(sample)  # warm the filesystem cache
    started = time.perf_counter()
    result = service.scan(sample)
    elapsed_ms = (time.perf_counter() - started) * 1000

    with capsys.disabled():
        print(f"\n  {sample.name} ({size_mb:.1f} MB): {elapsed_ms:.0f} ms")
    assert result.verdict in ("benign", "ransomware")
    assert (
        elapsed_ms < DETECTION_BUDGET_MS
    ), f"{sample.name} ({size_mb:.1f} MB) took {elapsed_ms:.0f} ms, over budget"


def test_a_multi_megabyte_binary_is_measured_and_the_margin_is_thin(service, capsys):
    """Records how little headroom there is above a few megabytes. Measured at
    ~3.6 s for a 7.6 MB file -- 71% of the budget -- which is why the assertion
    here is a loose catastrophic-regression bound rather than the budget itself:
    the same file *did* exceed 5 s when the rest of the suite was competing for
    the CPU, and a test that fails because a neighbouring build started is a test
    people learn to ignore. The real conclusion lives in docs/limitations.md.
    """
    sample = Path(r"C:\Windows\System32\shell32.dll")
    if not sample.exists():  # pragma: no cover - host-dependent
        pytest.skip("shell32.dll is not present on this host")

    size_mb = sample.stat().st_size / (1024 * 1024)
    service.scan(sample)  # warm the filesystem cache
    started = time.perf_counter()
    service.scan(sample)
    elapsed_ms = (time.perf_counter() - started) * 1000

    with capsys.disabled():
        print(
            f"\n  {sample.name} ({size_mb:.1f} MB): {elapsed_ms:.0f} ms "
            f"= {elapsed_ms / DETECTION_BUDGET_MS:.0%} of the budget"
        )
    assert elapsed_ms < 3 * DETECTION_BUDGET_MS, "a 3x regression against a recorded time"


@pytest.mark.xfail(
    reason=(
        "Known, measured limitation, not a flake: extraction costs ~256 ms/MB, so a "
        "file above ~19 MB exceeds the charter's 5,000 ms detection-time budget while "
        "settings.max_file_size_mb still accepts up to 100 MB. Recorded in "
        "docs/limitations.md. Kept as xfail rather than deleted so the day it is fixed "
        "(or regresses further) is visible."
    ),
    strict=False,
)
def test_a_very_large_binary_exceeds_the_budget(service, capsys):
    """Documents the breach rather than hiding it. This is the honest version of
    a test that would otherwise have been quietly loosened until it passed."""
    large = Path(r"C:\Windows\System32\mshtml.dll")
    if not large.exists():  # pragma: no cover - host-dependent
        pytest.skip("mshtml.dll is not present on this host")

    size_mb = large.stat().st_size / (1024 * 1024)
    if size_mb < BUDGET_BREACH_SIZE_MB:  # pragma: no cover - host-dependent
        pytest.skip(f"{large.name} is only {size_mb:.1f} MB on this host")

    started = time.perf_counter()
    service.scan(large)
    elapsed_ms = (time.perf_counter() - started) * 1000
    with capsys.disabled():
        print(
            f"\n  {large.name} ({size_mb:.1f} MB): {elapsed_ms:.0f} ms "
            f"(budget {DETECTION_BUDGET_MS:.0f} ms)"
        )
    assert elapsed_ms < DETECTION_BUDGET_MS


@requires_real_timing
def test_extraction_cost_scales_with_file_size_as_documented(service, capsys):
    """Pins the measured rate that `docs/limitations.md` quotes, so the documented
    ~19 MB breach threshold cannot silently go stale. A wide tolerance, because
    this is about the order of magnitude, not the exact constant."""
    pairs = [
        (p, p.stat().st_size / (1024 * 1024))
        for p in (
            Path(r"C:\Windows\System32\notepad.exe"),
            Path(r"C:\Windows\System32\shell32.dll"),
        )
        if p.exists()
    ]
    if len(pairs) < 2:  # pragma: no cover - host-dependent
        pytest.skip("need two differently-sized system binaries")

    measurements = []
    for path, size_mb in pairs:
        extract_features(path)  # warm the cache
        started = time.perf_counter()
        extract_features(path)
        measurements.append(((time.perf_counter() - started) * 1000, size_mb))

    (small_ms, small_mb), (large_ms, large_mb) = sorted(measurements, key=lambda m: m[1])
    rate = (large_ms - small_ms) / (large_mb - small_mb)
    with capsys.disabled():
        print(
            f"\n  extraction rate: {rate:.0f} ms/MB "
            f"(documented {MEASURED_EXTRACTION_MS_PER_MB:.0f})"
        )
    assert 0.2 * MEASURED_EXTRACTION_MS_PER_MB < rate < 5 * MEASURED_EXTRACTION_MS_PER_MB


# -- cold start: measured and reported, not budgeted ------------------------


def test_extraction_alone_is_a_small_fraction_of_the_budget(sample, capsys):
    """Extraction is the only stage whose cost scales with file size, so it is
    worth knowing separately from the model work."""
    extract_features(sample)  # warm the filesystem cache
    started = time.perf_counter()
    for _ in range(5):
        extract_features(sample)
    per_call_ms = (time.perf_counter() - started) * 1000 / 5

    with capsys.disabled():
        print(f"\n  extraction only: {per_call_ms:.1f} ms per call")
    assert per_call_ms < DETECTION_BUDGET_MS / 5


def test_the_engine_is_loaded_once_per_process(sample):
    """If `get_engine()` ever stopped memoising, every scan would pay the cold
    load and the budget would be missed by an order of magnitude. Cheaper and
    more direct to assert identity than to assert a timing."""
    assert get_engine() is get_engine()
    first = ScanService(repository=None)
    second = ScanService(repository=None)
    assert first._engine is second._engine
