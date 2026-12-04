"""`PredictionResult` -- what the inference engine returns for one feature
vector. Roadmap Chunk 6.2 task 3.

Carries both raw and calibrated probabilities deliberately: the calibrated
numbers are what may be shown to a user (FR-3, Chunk 4.3 task 1), while the
raw ones are kept so a disagreement or a surprising verdict can be debugged
after the fact without re-running the models.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

# Defined here rather than in scan_result.py because the engine is what first
# produces a verdict; scan_result.py re-exports it so callers can keep importing
# it from either module.
Verdict = Literal["ransomware", "benign", "error"]


class StageTimings(BaseModel):
    """Per-stage milliseconds (Chunk 6.2 task 6), so "detection time" in the
    evaluation is measured rather than estimated.

    The engine fills in only the stages it actually runs (preprocess, xgboost,
    tabnet, ensemble); `extraction_ms` and `explain_ms` are filled in by Chunk
    6.3's orchestrator, which owns those stages. A stage left at 0.0 therefore
    means "not run by this caller", not "took no time"."""

    model_config = ConfigDict(frozen=True)

    extraction_ms: float = 0.0
    preprocess_ms: float = 0.0
    xgboost_ms: float = 0.0
    tabnet_ms: float = 0.0
    ensemble_ms: float = 0.0
    explain_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.extraction_ms
            + self.preprocess_ms
            + self.xgboost_ms
            + self.tabnet_ms
            + self.ensemble_ms
            + self.explain_ms
        )


class PredictionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    xgboost_raw: float
    tabnet_raw: float
    xgboost_calibrated: float
    tabnet_calibrated: float

    ensemble_probability: float
    verdict: Verdict
    models_agreed: bool

    threshold: float
    model_version: str
    spec_version: str
    timings: StageTimings
