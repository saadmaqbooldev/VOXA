"""Pydantic schema for one file's extracted feature vector. Roadmap Chunk 2.1, task 5.

Carries both the ordered NumPy-ready array and a name-to-value mapping so the UI can
render "field name -> value" without re-deriving the order, while the array itself is
what the preprocessing pipeline and models actually consume.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from voxa.core.features.spec import FEATURE_COUNT, FEATURE_NAMES


class FeatureVector(BaseModel):
    model_config = ConfigDict(frozen=True)

    sha256: str
    values: dict[str, float]

    @field_validator("values")
    @classmethod
    def _validate_order_and_length(cls, values: dict[str, float]) -> dict[str, float]:
        if len(values) != FEATURE_COUNT:
            raise ValueError(f"Expected {FEATURE_COUNT} features, got {len(values)}.")
        if tuple(values.keys()) != FEATURE_NAMES:
            raise ValueError("Feature keys must match FEATURE_NAMES, in order.")
        return values

    def as_array(self) -> list[float]:
        """The ordered array consumed by voxa/core/preprocess.py and the models,
        in the frozen FEATURE_NAMES order."""
        return [self.values[name] for name in FEATURE_NAMES]
