"""Fake `ScanResult`s and a fake scan service. Roadmap SP-3.

The roadmap's Phase 7 recommended assumption: "define the `ScanResult` contract
in Chunk 6.3 *first*, then build the UI against a fake implementation of it."
By the time Phase 7 was reached the real `scan()` already worked, so these are
not a stand-in for missing functionality -- they exist because the real service
loads an XGBoost booster, a TabNet zip, two calibrators and a SHAP explainer on
construction, which is far too expensive to do once per CLI test, and because a
UI test asserting on a verdict should not depend on what the models happen to
predict today.

The values below are **invented, not measured**, and every result these produce
carries a `model_version` of `"fake"` so nothing can mistake one for a real
scan or quote it as a result. The one thing they are faithful about is the
*shape*: they build genuine `ScanResult` instances, so pydantic validation
(including the frozen 23-feature order) applies exactly as it does in
production, and a contract change breaks them the same way it breaks the UI.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.models.prediction import StageTimings
from voxa.core.models.scan_result import ExplanationEntry, ScanResult
from voxa.db.repository import ScanRepository

FAKE_MODEL_VERSION = "fake"
FAKE_SCANNED_AT = datetime(2026, 10, 2, 9, 30, 0)

# Plausible-looking but invented; chosen so no value is a round number that
# might read as a real measurement.
_FAKE_FEATURES: dict[str, float] = {
    "machine": 332.0,
    "number_of_sections": 6.0,
    "timedatestamp": 1_696_000_000.0,
    "size_of_optional_header": 224.0,
    "characteristics": 258.0,
    "major_linker_version": 14.0,
    "size_of_code": 41_472.0,
    "size_of_initialized_data": 28_160.0,
    "size_of_uninitialized_data": 0.0,
    "address_of_entry_point": 20_912.0,
    "image_base": 4_194_304.0,
    "size_of_image": 102_400.0,
    "size_of_headers": 1_024.0,
    "subsystem": 2.0,
    "dll_characteristics": 33_120.0,
    "mean_section_entropy": 5.1432,
    "max_section_entropy": 6.4821,
    "imported_dll_count": 9.0,
    "imported_function_count": 143.0,
    "exported_function_count": 0.0,
    "suspicious_api_import_count": 2.0,
    "resource_count": 17.0,
    "signature_present": 1.0,
}


def fake_features(**overrides: float) -> dict[str, float]:
    """The 23 features in frozen order. Overriding a name that is not one of
    the 23 is a mistake worth failing on immediately, rather than letting
    `ScanResult` reject the whole dict with a less specific message."""
    unknown = sorted(set(overrides) - set(FEATURE_NAMES))
    if unknown:
        raise KeyError(f"not VOXA features: {unknown}")
    values = dict(_FAKE_FEATURES)
    values.update(overrides)
    return {name: float(values[name]) for name in FEATURE_NAMES}


def fake_explanations(count: int = 3) -> tuple[ExplanationEntry, ...]:
    pool = (
        (
            "max_section_entropy",
            0.8142,
            "The highest single-section entropy is 6.48 bits, which is moderate "
            "for a compiled executable.",
        ),
        (
            "suspicious_api_import_count",
            0.4015,
            "This file imports 2 functions from the crypto / filesystem keyword list.",
        ),
        (
            "imported_function_count",
            -0.6238,
            "The file imports 143 functions, a normal amount for a working executable.",
        ),
        (
            "number_of_sections",
            -0.2104,
            "The file has 6 sections, which is typical.",
        ),
        (
            "signature_present",
            -0.1877,
            "The file carries an embedded digital signature.",
        ),
    )
    return tuple(
        ExplanationEntry(
            feature_name=name,
            attribution_value=value,
            rank=rank,
            rendered_text=text,
        )
        for rank, (name, value, text) in enumerate(pool[:count], start=1)
    )


def fake_scan_result(
    *,
    file_name: str = "sample.exe",
    file_path: str | None = None,
    sha256: str | None = None,
    verdict: str = "benign",
    ensemble_confidence: float = 0.1483,
    explanation_count: int = 3,
    **overrides: object,
) -> ScanResult:
    """A complete, schema-valid `ScanResult`. `overrides` passes straight
    through to the model, so a test needing one odd field does not need a new
    factory for it."""
    fields: dict[str, object] = {
        "file_name": file_name,
        # `is None`, not `or`: an empty path or hash is a legitimate value a
        # test needs to be able to ask for (an error result whose bytes were
        # unreadable has `sha256 == ""`), and `or` would silently replace it
        # with the default.
        "file_path": rf"C:\samples\{file_name}" if file_path is None else file_path,
        "sha256": "3f" * 32 if sha256 is None else sha256,
        "file_size": 102_400,
        "scanned_at": FAKE_SCANNED_AT,
        "verdict": verdict,
        "ensemble_confidence": ensemble_confidence,
        "xgb_probability": 0.1216,
        "tabnet_probability": 0.1904,
        "models_agreed": True,
        "model_version": FAKE_MODEL_VERSION,
        "spec_version": FEATURE_SPEC_VERSION,
        "duration_ms": 237.42,
        "timings": StageTimings(
            extraction_ms=18.73,
            preprocess_ms=0.41,
            xgboost_ms=1.96,
            tabnet_ms=6.08,
            ensemble_ms=0.12,
            explain_ms=204.55,
        ),
        "features": fake_features(),
        "explanations": fake_explanations(explanation_count),
        "suspicious_characteristics": (
            "2 import(s) matched the crypto / filesystem / recovery-sabotage / "
            "persistence keyword list.",
        ),
    }
    fields.update(overrides)
    return ScanResult(**fields)  # type: ignore[arg-type]


def fake_ransomware_result(**overrides: object) -> ScanResult:
    defaults: dict[str, object] = {
        "file_name": "locker.exe",
        "verdict": "ransomware",
        "ensemble_confidence": 0.9127,
        "sha256": "ab" * 32,
        "xgb_probability": 0.9342,
        "tabnet_probability": 0.8663,
        "features": fake_features(
            max_section_entropy=7.8814,
            mean_section_entropy=7.2051,
            imported_function_count=7.0,
            signature_present=0.0,
            suspicious_api_import_count=11.0,
        ),
        "suspicious_characteristics": (
            "Very high section entropy (7.88 bits) -- consistent with packed or " "encrypted code.",
            "Unusually small import table (7 functions) -- imports may be "
            "resolved at runtime by a packer stub.",
        ),
    }
    defaults.update(overrides)
    return fake_scan_result(**defaults)  # type: ignore[arg-type]


def fake_error_result(
    *,
    file_name: str = "broken.exe",
    error_message: str = "This file is not a Windows executable (.exe/.dll).",
    **overrides: object,
) -> ScanResult:
    """An error result has no features and no explanations -- extraction is
    exactly what failed. `ensemble_confidence` is 0.0 as a placeholder that a
    renderer must not show as "0% likely ransomware"; `verdict == "error"` is
    the field to branch on."""
    defaults: dict[str, object] = {
        "file_name": file_name,
        "verdict": "error",
        "ensemble_confidence": 0.0,
        "xgb_probability": 0.0,
        "tabnet_probability": 0.0,
        "models_agreed": False,
        "features": {},
        "explanations": (),
        "suspicious_characteristics": (),
        "error_message": error_message,
    }
    defaults.update(overrides)
    return fake_scan_result(**defaults)  # type: ignore[arg-type]


ProgressCallback = Callable[[int, int, ScanResult], None]


class FakeScanService:
    """Interface-compatible with `voxa.services.scan_service.ScanService` for
    `scan` / `scan_batch`, loading nothing.

    The verdict is decided by file name so a test can express intent in the
    fixture it creates: a name containing "locker", "crypt" or "ransom" comes
    back as ransomware, one containing "broken" or "bad" as an error, anything
    else as benign. That is a test convenience and obviously not a detection
    strategy -- which is why this class lives here and not in `voxa.services`.
    """

    def __init__(self, repository: ScanRepository | None = None):
        self._repository = repository
        self.scanned: list[Path] = []

    def scan(self, path: Path | str) -> ScanResult:
        path = Path(path)
        self.scanned.append(path)
        name = path.name.lower()
        if any(token in name for token in ("locker", "crypt", "ransom")):
            result = fake_ransomware_result(file_name=path.name, file_path=str(path))
        elif any(token in name for token in ("broken", "bad")):
            result = fake_error_result(file_name=path.name, file_path=str(path))
        else:
            result = fake_scan_result(file_name=path.name, file_path=str(path))
        if self._repository is not None:
            self._repository.save(result)
        return result

    def scan_batch(
        self,
        paths: Iterable[Path | str],
        progress: ProgressCallback | None = None,
    ) -> list[ScanResult]:
        paths = list(paths)
        total = len(paths)
        results: list[ScanResult] = []
        for index, path in enumerate(paths, start=1):
            result = self.scan(path)
            results.append(result)
            if progress is not None:
                progress(index, total, result)
        return results


__all__ = [
    "FAKE_MODEL_VERSION",
    "FakeScanService",
    "fake_error_result",
    "fake_explanations",
    "fake_features",
    "fake_ransomware_result",
    "fake_scan_result",
]
