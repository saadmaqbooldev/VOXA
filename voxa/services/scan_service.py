"""`scan(path) -> ScanResult` -- the nine steps of the proposal's solution in
one place. Roadmap Chunk 6.3, the project's main integration point.

Sequence (task 1): validate -> hash -> extract -> preprocess -> predict both
models -> ensemble -> explain -> build report -> persist. Validation, hashing
and extraction are a single `extract_features()` call, because that function
already owns all three and is the one module training and inference share --
re-implementing the order here would be exactly the training-serving drift the
shared extractor exists to prevent.

**FR-2 holds by construction**: nothing in this path executes, loads, or maps
the file as code; `scripts/check_execution_guard.py` enforces that for the
whole of `voxa/core` and `voxa/services` in CI. **FR-7 holds by
construction**: every artifact is local and no module here opens a socket.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from voxa.core.exceptions import VoxaFileError
from voxa.core.explain import explain
from voxa.core.features import extract_features
from voxa.core.inference.engine import InferenceEngine, get_engine
from voxa.core.models.prediction import StageTimings
from voxa.core.models.scan_result import ExplanationEntry, ScanResult
from voxa.core.rules import evaluate_rules
from voxa.core.validator import compute_sha256
from voxa.db.repository import ScanRepository
from voxa.utils.logging import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[int, int, ScanResult], None]

UNKNOWN_SHA256 = ""


class ScanService:
    """Holds the loaded engine and (optionally) a repository. One instance per
    application run: the engine inside it is the load-once singleton from
    Chunk 6.2, so constructing a ScanService per scan would defeat that."""

    def __init__(
        self,
        engine: InferenceEngine | None = None,
        repository: ScanRepository | None = None,
        explain_predictions: bool = True,
    ):
        self._engine = engine or get_engine()
        self._repository = repository
        self._explain = explain_predictions

    # -- the nine steps ----------------------------------------------------

    def scan(self, path: Path | str) -> ScanResult:
        """Always returns a `ScanResult`; never raises for a bad input file
        (task 5). An unreadable, non-PE, corrupt, or timed-out file comes back
        as a persisted `verdict="error"` result carrying the exception's
        non-technical `user_message`."""
        path = Path(path)
        started = time.perf_counter()
        scanned_at = datetime.now(UTC).replace(tzinfo=None)

        try:
            feature_vector, extraction_ms = self._extract(path)
        except VoxaFileError as exc:
            return self._error_result(path, scanned_at, started, exc)

        prediction = self._engine.predict(feature_vector.values)

        explanations, explain_ms = self._explain_prediction(feature_vector)

        timings = StageTimings(
            extraction_ms=extraction_ms,
            preprocess_ms=prediction.timings.preprocess_ms,
            xgboost_ms=prediction.timings.xgboost_ms,
            tabnet_ms=prediction.timings.tabnet_ms,
            ensemble_ms=prediction.timings.ensemble_ms,
            explain_ms=explain_ms,
        )

        result = ScanResult(
            file_name=path.name,
            file_path=str(path),
            sha256=feature_vector.sha256,
            file_size=path.stat().st_size,
            scanned_at=scanned_at,
            verdict=prediction.verdict,
            ensemble_confidence=prediction.ensemble_probability,
            xgb_probability=prediction.xgboost_calibrated,
            tabnet_probability=prediction.tabnet_calibrated,
            models_agreed=prediction.models_agreed,
            model_version=prediction.model_version,
            spec_version=prediction.spec_version,
            duration_ms=(time.perf_counter() - started) * 1000,
            features=feature_vector.values,
            explanations=explanations,
            # Task 3: rule findings sit beside the model output, not in place of it.
            suspicious_characteristics=evaluate_rules(feature_vector.values),
            timings=timings,
        )
        return self._finish(result)

    def scan_batch(
        self,
        paths: Iterable[Path | str],
        progress: ProgressCallback | None = None,
    ) -> list[ScanResult]:
        """Task 4: directory scanning with a progress callback the UI can
        subscribe to. Called once per file *after* that file completes, with
        (index, total, result) -- so a failed file still advances the bar,
        since `scan()` returns an error result rather than raising."""
        paths = list(paths)
        total = len(paths)
        results: list[ScanResult] = []
        for index, path in enumerate(paths, start=1):
            result = self.scan(path)
            results.append(result)
            if progress is not None:
                progress(index, total, result)
        return results

    # -- stages ------------------------------------------------------------

    def _extract(self, path: Path):
        start = time.perf_counter()
        feature_vector = extract_features(path)
        return feature_vector, (time.perf_counter() - start) * 1000

    def _explain_prediction(self, feature_vector) -> tuple[tuple[ExplanationEntry, ...], float]:
        """SHAP is the primary attribution and TabNet's mask a secondary
        agreement indicator (Chunk 5.2 task 3); the agreement flag is folded
        into the rendered text rather than dropped, since `ExplanationEntry`
        persists only what the `scan_explanations` table has columns for."""
        if not self._explain:
            return (), 0.0

        bundle = self._engine.bundle
        start = time.perf_counter()
        processed = bundle.preprocessor.transform_single(feature_vector.values)
        explanation = explain(
            feature_vector.as_array(),
            processed,
            bundle.booster,
            bundle.tabnet,
            bundle.population_median,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        entries = tuple(
            ExplanationEntry(
                feature_name=attribution.name,
                attribution_value=attribution.shap_value,
                rank=rank,
                rendered_text=(
                    attribution.sentence
                    + (" TabNet's attention agrees." if attribution.tabnet_agrees else "")
                ),
            )
            for rank, attribution in enumerate(explanation.top_features, start=1)
        )
        return entries, elapsed_ms

    def _error_result(
        self, path: Path, scanned_at: datetime, started: float, exc: VoxaFileError
    ) -> ScanResult:
        """A failed scan is still a structured, persisted result (task 5). The
        hash is computed best-effort so an error is still findable by hash --
        for a non-PE or corrupt file the bytes are readable even though the
        features are not."""
        try:
            sha256 = compute_sha256(path)
        except OSError:
            sha256 = UNKNOWN_SHA256

        try:
            file_size = path.stat().st_size
        except OSError:
            file_size = 0

        result = ScanResult(
            file_name=path.name,
            file_path=str(path),
            sha256=sha256,
            file_size=file_size,
            scanned_at=scanned_at,
            verdict="error",
            # A failed scan has no confidence to report; 0.0 is a placeholder the
            # UI must not render as "0% likely ransomware" -- verdict=="error"
            # is the field to branch on.
            ensemble_confidence=0.0,
            xgb_probability=0.0,
            tabnet_probability=0.0,
            models_agreed=False,
            model_version=self._engine.model_version,
            spec_version=self._engine.bundle.manifest.feature_spec_version,
            duration_ms=(time.perf_counter() - started) * 1000,
            features={},
            explanations=(),
            suspicious_characteristics=(),
            error_message=exc.user_message,
        )
        return self._finish(result)

    def _finish(self, result: ScanResult) -> ScanResult:
        if self._repository is not None:
            self._repository.save(result)
        self._log(result)
        return result

    @staticmethod
    def _log(result: ScanResult) -> None:
        """Task 6: one line per scan with hash, verdict, confidence and
        duration, plus the per-stage breakdown so detection time in the Phase 8
        evaluation is measured rather than estimated."""
        logger.info(
            "scan sha256=%s verdict=%s confidence=%.4f duration_ms=%.2f stages=%s",
            result.sha256 or "<unknown>",
            result.verdict,
            result.ensemble_confidence,
            result.duration_ms,
            result.timings.model_dump(),
        )


def scan(path: Path | str, repository: ScanRepository | None = None) -> ScanResult:
    """Module-level convenience over `ScanService`, for callers that do not
    hold a service instance. The engine inside it is still the process-wide
    singleton, so this does not reload models per call."""
    return ScanService(repository=repository).scan(path)


def scan_batch(
    paths: Sequence[Path | str],
    repository: ScanRepository | None = None,
    progress: ProgressCallback | None = None,
) -> list[ScanResult]:
    return ScanService(repository=repository).scan_batch(paths, progress=progress)


__all__ = ["ScanService", "scan", "scan_batch"]
