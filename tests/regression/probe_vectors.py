"""Diverse synthetic feature vectors for the regression suite. Chunk 8.2 task 3.

The file-level regression layer (`expected_verdicts.json` over the committed
fixtures) catches a broken extractor, but it has limited discriminative power:
the committed PE fixtures are deliberately minimal and nearly identical, so they
all land in the same low-confidence region and a *subtle* shift in preprocessing
or calibration would not move them enough to notice.

These probes fix that. Each is a hand-written 23-feature vector placed somewhere
different in the input space -- a packed stub, a large signed application, a
resource-heavy installer, an anomaly with no imports -- and fed straight to
`InferenceEngine.predict`, bypassing extraction. That path is preprocessing ->
XGBoost -> TabNet -> calibration -> ensemble, which is exactly where Phase 6
found a shipped preprocessor fitted on the wrong population while every declared
version string still matched. A spread of inputs through that path is the test
that would have caught it.

The vectors are **invented, not measured**, with one deliberate exception noted at its
definition (`ransomware_median_profile`, added 2026-12-10, whose values are per-feature
medians of the training table's ransomware rows). They are plausible shapes, not real
samples, and nothing here claims otherwise. What matters is that they are fixed,
diverse, and span the feature ranges `docs/feature_spec.md` documents.

**At least one probe must score ransomware.** Until 2026-12-10 none did, which meant a
model that answered "benign" to everything would have satisfied every verdict assertion
in this layer. `test_the_probe_set_contains_a_positive_case` enforces it.
"""

from __future__ import annotations

from voxa.core.features.spec import FEATURE_NAMES

# A mid-range, unremarkable 32-bit console executable. Every probe below is this
# with a few fields changed, so a probe's name says exactly what it varies.
_BASE: dict[str, float] = {
    "machine": 332.0,
    "number_of_sections": 5.0,
    "timedatestamp": 1_600_000_000.0,
    "size_of_optional_header": 224.0,
    "characteristics": 258.0,
    "major_linker_version": 14.0,
    "size_of_code": 40_960.0,
    "size_of_initialized_data": 20_480.0,
    "size_of_uninitialized_data": 0.0,
    "address_of_entry_point": 20_000.0,
    "image_base": 4_194_304.0,
    "size_of_image": 98_304.0,
    "size_of_headers": 1_024.0,
    "subsystem": 3.0,
    "dll_characteristics": 33_120.0,
    "mean_section_entropy": 5.0,
    "max_section_entropy": 6.0,
    "imported_dll_count": 8.0,
    "imported_function_count": 120.0,
    "exported_function_count": 0.0,
    "suspicious_api_import_count": 1.0,
    "resource_count": 10.0,
    "signature_present": 1.0,
}


def _vector(**overrides: float) -> dict[str, float]:
    unknown = sorted(set(overrides) - set(FEATURE_NAMES))
    if unknown:
        raise KeyError(f"not VOXA features: {unknown}")
    values = dict(_BASE)
    values.update(overrides)
    # Frozen order, because `InferenceEngine.predict` rejects anything else --
    # which is itself one of the behaviours worth regression-testing.
    return {name: float(values[name]) for name in FEATURE_NAMES}


# Ordered, named, and stable. Adding a probe is fine; renaming or removing one
# invalidates the recorded baseline, which is the point.
PROBE_VECTORS: tuple[tuple[str, dict[str, float]], ...] = (
    ("baseline_console_exe", _vector()),
    ("gui_subsystem", _vector(subsystem=2.0)),
    (
        "packed_stub_high_entropy",
        _vector(
            number_of_sections=3.0,
            mean_section_entropy=7.4,
            max_section_entropy=7.95,
            imported_dll_count=1.0,
            imported_function_count=4.0,
            resource_count=0.0,
            signature_present=0.0,
            size_of_code=4_096.0,
        ),
    ),
    (
        "no_imports_at_all",
        _vector(
            imported_dll_count=0.0, imported_function_count=0.0, suspicious_api_import_count=0.0
        ),
    ),
    (
        "large_signed_application",
        _vector(
            size_of_code=4_194_304.0,
            size_of_initialized_data=2_097_152.0,
            size_of_image=8_388_608.0,
            imported_dll_count=24.0,
            imported_function_count=980.0,
            resource_count=140.0,
            signature_present=1.0,
            number_of_sections=7.0,
        ),
    ),
    (
        "resource_heavy_installer",
        _vector(
            resource_count=900.0, size_of_initialized_data=10_485_760.0, max_section_entropy=7.1
        ),
    ),
    (
        "dll_with_exports",
        _vector(characteristics=8_450.0, exported_function_count=240.0, subsystem=3.0),
    ),
    (
        "pe32plus_64bit",
        _vector(machine=34_404.0, size_of_optional_header=240.0, image_base=5_368_709_120.0),
    ),
    (
        "many_sections",
        _vector(number_of_sections=14.0, mean_section_entropy=6.5, max_section_entropy=7.6),
    ),
    (
        "zero_sections_sentinel",
        _vector(number_of_sections=0.0, mean_section_entropy=-1.0, max_section_entropy=-1.0),
    ),
    (
        "crypto_api_heavy",
        _vector(
            suspicious_api_import_count=28.0, imported_function_count=210.0, signature_present=0.0
        ),
    ),
    (
        "zeroed_timestamp",
        _vector(timedatestamp=0.0, major_linker_version=0.0, signature_present=0.0),
    ),
    (
        "mitigations_disabled",
        _vector(dll_characteristics=0.0, signature_present=0.0, max_section_entropy=7.2),
    ),
    (
        "tiny_file",
        _vector(
            size_of_code=512.0,
            size_of_initialized_data=256.0,
            size_of_image=8_192.0,
            imported_function_count=6.0,
            resource_count=0.0,
        ),
    ),
    # The one probe in this file that is *measured* rather than invented, and the only
    # one that scores ransomware. Added 2026-12-10 to close a real gap: before it, the
    # whole regression layer -- 11 fixtures and 14 probes -- produced zero ransomware
    # verdicts under `bundle_v3`, so a defect that made the model answer "benign" to
    # everything would have passed every verdict assertion in it.
    #
    # Each value below is the **median of that feature over the 8,462 ransomware rows**
    # of `data/processed/ember_ransomware_v1.0.0.parquet`, the table bundle_v3 was
    # trained on. A median rather than a real sample: it is a synthetic central point,
    # so it carries no file, no hash and nothing that `docs/safe_handling.md` governs,
    # while still sitting where the positive class actually is instead of where someone
    # guessed it was. The four unreconstructable features keep the base vector's values,
    # since they were constant during training and the median of a NaN column is
    # undefined.
    #
    # Measured under bundle_v3 when added: xgboost_calibrated 0.90625, tabnet_calibrated
    # 0.9, ensemble 0.905937 against a threshold of 0.5, both models agreeing. If a
    # future bundle moves this to "benign", that is a real regression in detection and
    # the suite should fail -- which is the entire point of adding it.
    (
        "ransomware_median_profile",
        _vector(
            number_of_sections=4.0,
            timedatestamp=1_494_505_297.0,
            characteristics=271.0,
            major_linker_version=6.0,
            size_of_code=84_224.0,
            size_of_image=1_855_488.0,
            size_of_headers=1_536.0,
            subsystem=2.0,
            dll_characteristics=0.0,
            mean_section_entropy=5.43,
            max_section_entropy=7.21,
            imported_dll_count=2.0,
            imported_function_count=13.0,
            suspicious_api_import_count=2.0,
            resource_count=1.0,
            signature_present=0.0,
        ),
    ),
)

PROBE_NAMES: tuple[str, ...] = tuple(name for name, _ in PROBE_VECTORS)

__all__ = ["PROBE_NAMES", "PROBE_VECTORS"]
