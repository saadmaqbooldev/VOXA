"""The `ScanResult` contract -- one file's complete scan outcome. FR-8.

Defined here rather than inside Chunk 6.3 on the roadmap's own advice (§Phase 7:
"define the `ScanResult` contract in Chunk 6.3 *first*, then build the UI
against a fake implementation of it"), and because Chunk 6.1's validation
criterion is a field-for-field round-trip of a `ScanResult` through the
repository -- the persistence layer cannot be validated against a contract
that does not exist yet. Chunk 6.3's `scan()` populates it; Chunk 6.1's
`ScanRepository` persists and reloads it; Phase 7's interfaces render it.

**FROZEN at SP-3 (roadmap §Synchronisation points, "before 7.1 starts").** This
is the shape the CLI (Chunk 7.1) and the GUI (Chunks 7.2, 7.3) render, and the
shape `--json` emits, so the two tracks can diverge safely. The freeze is
mechanical, not a promise: `SCAN_RESULT_FIELDS` and `EXPLANATION_FIELDS` below
pin the field sets, and `docs/scan_result_schema.json` pins the full JSON Schema
including every type, literal and default. `tests/unit/test_scan_result_contract.py`
fails if the model drifts from either. Changing the contract therefore means
editing the manifest, regenerating the schema, and bumping
`SCAN_RESULT_SCHEMA_VERSION` -- three deliberate acts, where a rename would
otherwise have been one silent one that breaks the UI at runtime.

`docs/scan_result_contract.md` is the human-readable companion; where the two
disagree, this module wins and the document is stale.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator

from voxa.core.features.spec import FEATURE_COUNT, FEATURE_NAMES
from voxa.core.models.prediction import StageTimings, Verdict

# Bump on any change to the field sets below or to the nested StageTimings /
# ExplanationEntry shapes. Distinct from FEATURE_SPEC_VERSION (the 23-feature
# contract, SP-1) and from a bundle's model_version: a UI can be compatible
# with one and not another, so they version independently.
SCAN_RESULT_SCHEMA_VERSION = "1.0.0"

__all__ = [
    "EXPLANATION_FIELDS",
    "SCAN_RESULT_FIELDS",
    "SCAN_RESULT_SCHEMA_VERSION",
    "ExplanationEntry",
    "ScanResult",
    "Verdict",
]


class ExplanationEntry(BaseModel):
    """One ranked feature attribution, as rendered for an analyst. Mirrors
    `voxa.core.explain.FeatureAttribution` (Chunk 5.2) reduced to the fields
    worth persisting -- the `scan_explanations` table's columns."""

    model_config = ConfigDict(frozen=True)

    feature_name: str
    attribution_value: float
    rank: int
    rendered_text: str


class ScanResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    # File information (FR-8).
    file_name: str
    file_path: str
    sha256: str
    file_size: int
    scanned_at: datetime

    # Detection result and confidence (FR-3, FR-8). `ensemble_confidence` is a
    # calibrated probability (Chunk 4.3 task 1) -- never a raw model score,
    # which would make the number shown to the user misleading.
    verdict: Verdict
    ensemble_confidence: float

    # Per-model predictions (FR-8) and the disagreement flag (Chunk 5.1 task 4).
    xgb_probability: float
    tabnet_probability: float
    models_agreed: bool

    # Provenance: which artifact set and which frozen feature spec produced this.
    model_version: str
    spec_version: str
    duration_ms: float

    # Per-stage breakdown of `duration_ms` (Chunk 6.2 task 6). Persisted so the
    # Phase 8 evaluation chapter can report measured detection times per stage
    # rather than estimating them from a single total.
    timings: StageTimings = StageTimings()

    # The extracted feature vector and the ranked explanation behind the verdict.
    features: dict[str, float]
    explanations: tuple[ExplanationEntry, ...] = ()

    # Rule-based findings (Chunk 6.3 task 3), presented alongside -- never
    # instead of -- the model output.
    suspicious_characteristics: tuple[str, ...] = ()

    # Populated only when `verdict == "error"`; a failed scan is still a
    # persisted, structured result rather than an exception reaching the UI
    # (Chunk 6.3 task 5).
    error_message: str | None = None

    @field_validator("features")
    @classmethod
    def _validate_feature_keys(cls, values: dict[str, float]) -> dict[str, float]:
        if not values:
            # An error result may legitimately have no extracted features --
            # extraction is exactly what failed.
            return values
        if len(values) != FEATURE_COUNT or tuple(values.keys()) != FEATURE_NAMES:
            raise ValueError("features must be the 23 FEATURE_NAMES, in frozen order.")
        return values


# The frozen field sets, in declaration order (SP-3). Written out as literals
# rather than derived from `model_fields` -- deriving them would make
# tests/unit/test_scan_result_contract.py vacuously true, which is the opposite
# of a freeze. Importing these is also how a UI enumerates "every field there
# is" without reflecting over pydantic internals.
SCAN_RESULT_FIELDS: tuple[str, ...] = (
    "file_name",
    "file_path",
    "sha256",
    "file_size",
    "scanned_at",
    "verdict",
    "ensemble_confidence",
    "xgb_probability",
    "tabnet_probability",
    "models_agreed",
    "model_version",
    "spec_version",
    "duration_ms",
    "timings",
    "features",
    "explanations",
    "suspicious_characteristics",
    "error_message",
)

EXPLANATION_FIELDS: tuple[str, ...] = (
    "feature_name",
    "attribution_value",
    "rank",
    "rendered_text",
)
