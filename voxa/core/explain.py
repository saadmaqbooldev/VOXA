"""Turns a prediction into a structured, analyst-readable explanation.
Roadmap Chunk 5.2.

TreeSHAP (exact, fast -- no background dataset needed for tree models) is the
primary attribution for the XGBoost component. TabNet's own attention mask is
a secondary agreement indicator for the same sample -- the two are never
averaged, since they are not on the same scale (task 3): SHAP drives the
ranking and sentences; TabNet's mask only adds a per-feature
"did TabNet also attend here" flag.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import shap
import xgboost as xgb

from voxa.core.explanations.templates import build_sentence
from voxa.core.features.spec import FEATURE_NAMES

TOP_N = 5
TABNET_AGREEMENT_TOP_K = 5


@dataclass(frozen=True)
class FeatureAttribution:
    name: str
    shap_value: float
    direction: str  # "increases" | "decreases"
    sample_value: float
    population_median: float
    sentence: str
    tabnet_agrees: bool


@dataclass(frozen=True)
class Explanation:
    top_features: tuple[FeatureAttribution, ...]
    base_value: float
    latency_ms: float


class ExplainerCache:
    """Caches the `shap.TreeExplainer` across calls (task 7) -- rebuilding it
    from the booster's tree structure on every scan would waste latency
    budget the explainer only needs to pay once, at application start."""

    _explainer: shap.TreeExplainer | None = None
    _booster_id: int | None = None

    @classmethod
    def get(cls, booster: xgb.Booster) -> shap.TreeExplainer:
        if cls._explainer is None or cls._booster_id != id(booster):
            cls._explainer = shap.TreeExplainer(booster)
            cls._booster_id = id(booster)
        return cls._explainer

    @classmethod
    def reset(cls) -> None:  # test-only: force a fresh explainer next call
        cls._explainer = None
        cls._booster_id = None


def explain(
    x_raw: np.ndarray,
    x_processed: np.ndarray,
    booster: xgb.Booster,
    tabnet_model: Any,
    population_median: dict[str, float],
    top_n: int = TOP_N,
) -> Explanation:
    """`x_processed` is the one already-preprocessed 23-length row the
    models actually score (same transform path Chunk 3.2's `Preprocessor`
    produces); `x_raw` is the same sample's un-preprocessed values, used only
    for the human-readable sentences (task 4/5) -- SHAP ranks and signs
    reflect what the model actually saw, but "0.73 standard deviations" means
    nothing to an analyst, so display uses the real units."""
    start = time.perf_counter()
    x_row = np.asarray(x_processed, dtype=np.float32).reshape(1, -1)
    raw_row = np.asarray(x_raw, dtype=np.float64).reshape(-1)

    explainer = ExplainerCache.get(booster)
    shap_values = np.asarray(explainer.shap_values(x_row))[0]
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    m_explain, _ = tabnet_model.explain(x_row)
    tabnet_scores = np.asarray(m_explain)[0]
    tabnet_top_k = set(np.argsort(tabnet_scores)[::-1][:TABNET_AGREEMENT_TOP_K].tolist())

    order = np.argsort(np.abs(shap_values))[::-1][:top_n]
    attributions = []
    for idx in order:
        name = FEATURE_NAMES[idx]
        shap_value = float(shap_values[idx])
        direction = "increases" if shap_value > 0 else "decreases"
        sample_value = float(raw_row[idx])
        median = population_median.get(name, sample_value)
        sentence = build_sentence(name, sample_value, direction, median)
        attributions.append(
            FeatureAttribution(
                name=name,
                shap_value=shap_value,
                direction=direction,
                sample_value=sample_value,
                population_median=median,
                sentence=sentence,
                tabnet_agrees=int(idx) in tabnet_top_k,
            )
        )

    latency_ms = (time.perf_counter() - start) * 1000
    return Explanation(
        top_features=tuple(attributions), base_value=base_value, latency_ms=latency_ms
    )
