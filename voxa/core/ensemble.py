"""Combines two calibrated probabilities into one ensemble decision. Roadmap
Chunk 5.1. Pure inference-time logic -- no training, no file I/O beyond
loading a serialized `EnsembleConfig`. `training/models/train_ensemble.py` is
where the strategy, weight/stacking coefficients and threshold are selected
on validation data and this config is produced; this module only applies it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from voxa.core.features.spec import FEATURE_SPEC_VERSION

DISAGREEMENT_THRESHOLD = 0.3


@dataclass(frozen=True)
class EnsembleConfig:
    strategy: str  # "average" | "weighted" | "stacking"
    threshold: float
    xgboost_weight: float | None = None  # only for "weighted"
    stacking_coef: tuple[float, float] | None = None  # (coef_xgb, coef_tabnet)
    stacking_intercept: float | None = None
    component_versions: dict[str, str] = field(default_factory=dict)
    # Declared so Chunk 6.2's ModelRegistry can verify this config was produced
    # against the same frozen feature contract as the other artifacts.
    feature_spec_version: str = FEATURE_SPEC_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnsembleConfig:
        data = dict(data)
        if data.get("stacking_coef") is not None:
            data["stacking_coef"] = tuple(data["stacking_coef"])
        return cls(**data)

    @classmethod
    def load(cls, path: Path) -> EnsembleConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass(frozen=True)
class EnsembleDecision:
    proba: float
    predicted_label: int
    disagreement: bool
    xgboost_proba: float
    tabnet_proba: float


def combine(config: EnsembleConfig, proba_xgb: float, proba_tabnet: float) -> float:
    """Task 1: the three strategies behind one interface."""
    if config.strategy == "average":
        return (proba_xgb + proba_tabnet) / 2.0
    if config.strategy == "weighted":
        if config.xgboost_weight is None:
            raise ValueError("weighted strategy requires xgboost_weight")
        w = config.xgboost_weight
        return w * proba_xgb + (1.0 - w) * proba_tabnet
    if config.strategy == "stacking":
        if config.stacking_coef is None or config.stacking_intercept is None:
            raise ValueError("stacking strategy requires stacking_coef/stacking_intercept")
        coef_xgb, coef_tabnet = config.stacking_coef
        z = config.stacking_intercept + coef_xgb * proba_xgb + coef_tabnet * proba_tabnet
        return 1.0 / (1.0 + math.exp(-z))
    raise ValueError(f"Unknown ensemble strategy: {config.strategy}")


def is_disagreement(
    proba_xgb: float, proba_tabnet: float, threshold: float = DISAGREEMENT_THRESHOLD
) -> bool:
    """Task 4: surfaced as a flag, not hidden behind the combined number."""
    return abs(proba_xgb - proba_tabnet) > threshold


def decide(config: EnsembleConfig, proba_xgb: float, proba_tabnet: float) -> EnsembleDecision:
    proba = combine(config, proba_xgb, proba_tabnet)
    return EnsembleDecision(
        proba=proba,
        predicted_label=int(proba >= config.threshold),
        disagreement=is_disagreement(proba_xgb, proba_tabnet),
        xgboost_proba=proba_xgb,
        tabnet_proba=proba_tabnet,
    )
