"""Attribution for fix-plan Phase 3, stage D.

Two things are produced, and the distinction between them is the point:

  - **TreeSHAP values for XGBoost**, which are attributions: exact Shapley values for
    this model's output under the tree path-dependent expectation, computed by XGBoost's
    own `pred_contribs=True` rather than by the `shap` package, so no extra dependency
    and no sampling approximation.
  - **TabNet's attention masks**, which are *not* attributions. A TabNet mask says which
    features the network's sparse selection layer *looked at*; it carries no sign and no
    magnitude relative to the prediction, so a feature can be attended to and push the
    score down. `docs/explainability.md` and the paper must label it as attention.

Keeping them in one module with one shared interface is deliberate -- it is what makes
the mislabelling easy to avoid, because every call site gets `kind` back alongside the
numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Rows sampled for attribution. TreeSHAP is O(trees x depth^2) per row, and the mean
#: absolute contribution over a few thousand rows is stable to more decimal places than
#: the stability analysis resolves; the whole 68,000-row test set would cost minutes per
#: seed for no change in the answer.
EXPLAIN_SAMPLE = 4_000


def sample_rows(n_rows: int, limit: int = EXPLAIN_SAMPLE, seed: int = 0) -> np.ndarray:
    """A fixed random subset of row positions, the same one for every model at a seed.

    Shared across models so XGBoost and TabNet are explained on identical rows; a
    different subset per model would make their rankings incomparable.
    """
    if n_rows <= limit:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed + 31_000)
    return np.sort(rng.choice(n_rows, size=limit, replace=False))


def xgboost_shap(model: Any, X: np.ndarray) -> dict[str, Any]:
    """Mean absolute TreeSHAP contribution per feature, plus the signed mean.

    Both are reported because they answer different questions. Mean absolute magnitude
    ranks features by how much they move the score at all; the signed mean says which
    direction a feature pushes on average, which is what a reader needs to check whether
    the model's reasoning is plausible (`entropy` pushing *towards* ransomware is
    expected; `signature_present` doing so would be a red flag worth reporting).
    """
    import xgboost as xgb

    booster = model.get_booster()
    contributions = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    contributions = np.asarray(contributions, dtype=float)
    # The final column is the base value (the model's expected output), not a feature.
    base = contributions[:, -1]
    per_feature = contributions[:, :-1]
    return {
        "kind": "attribution",
        "method": "TreeSHAP (xgboost pred_contribs, path-dependent)",
        "units": "log-odds, pre-calibration",
        "rows": int(len(X)),
        "mean_abs": np.abs(per_feature).mean(axis=0),
        "mean_signed": per_feature.mean(axis=0),
        "base_value": float(base.mean()),
        "note": (
            "contributions are to the uncalibrated margin; the calibrator is monotone, "
            "so the ranking is unchanged but the magnitudes are not probabilities"
        ),
    }


def tabnet_attention(model: Any, X: np.ndarray) -> dict[str, Any]:
    """Mean TabNet feature-selection mass per feature. **Attention, not attribution.**"""
    explanation, _masks = model.explain(X)
    explanation = np.asarray(explanation, dtype=float)
    total = explanation.sum()
    return {
        "kind": "attention",
        "method": "TabNet aggregate feature-selection mask (model.explain)",
        "units": "unitless selection mass, non-negative",
        "rows": int(len(X)),
        "mean_abs": explanation.mean(axis=0),
        "mean_signed": None,
        "share_of_total": (
            (explanation.mean(axis=0) / (total / len(explanation))).tolist() if total else None
        ),
        "note": (
            "a mask says which features the sparse selection layer attended to. It is "
            "non-negative and carries no direction, so it must not be read as "
            "'this feature pushed the score up' and must not be compared numerically "
            "with SHAP values"
        ),
    }


def explain_fitted(name: str, model: Any, X: np.ndarray) -> dict[str, Any]:
    if name == "xgboost":
        return xgboost_shap(model, X)
    if name == "tabnet":
        return tabnet_attention(model, X)
    raise ValueError(f"no attribution method registered for model {name!r}")


def top_features(
    importance: np.ndarray, feature_names: list[str], k: int = 10
) -> list[dict[str, Any]]:
    importance = np.asarray(importance, dtype=float)
    order = (-importance).argsort()[:k]
    return [
        {"feature": feature_names[i], "importance": float(importance[i]), "rank": rank + 1}
        for rank, i in enumerate(order)
    ]
