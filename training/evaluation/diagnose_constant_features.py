"""Measure what constant-feature neutralisation actually does to the shipped bundle.

Fix-plan Phase 2 task 3. `docs/limitations.md` §3 records TabNet returning exactly
`0.0000` for every realistic input, which caps the weighted ensemble at 0.7500 against
a 0.7358 threshold and makes the measured 0.00% false-positive rate an artifact of a
detector that cannot fire. `voxa/core/preprocess.py::_neutralise_degenerate` is the fix:
any feature that was constant at fit time is forced back to the value training saw,
before either model sees the row.

This script does not take the fix on trust, and it does not compare against the numbers
in `docs/limitations.md` either -- those were measured on a different run, possibly a
different host state, so a difference would not be attributable. Instead it scores
**the same files, on the same host, in the same process, twice**:

  - *before*: `Preprocessor._neutralise_degenerate` monkeypatched to the identity, which
    reproduces exactly the broken behaviour §3 describes;
  - *after*: the real method, i.e. the code as shipped.

Both passes go through `InferenceEngine.predict`, the production path, so neither number
is a reimplementation of the pipeline that could drift from it. The only difference
between the two is the one line under test.

Run:
    python -m training.evaluation.diagnose_constant_features --limit 10
    python -m training.evaluation.diagnose_constant_features
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from voxa.core import preprocess as preprocess_module
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.inference.engine import get_engine

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports" / "phase2"
REPORT_PATH = REPORT_DIR / "constant_feature_diagnosis.json"


@dataclass
class ModeStats:
    """Component behaviour over one corpus under one neutralisation setting."""

    mode: str
    files: int
    tabnet_distinct: int
    tabnet_min: float
    tabnet_max: float
    xgboost_distinct: int
    xgboost_min: float
    xgboost_max: float
    ensemble_distinct: int
    ensemble_min: float
    ensemble_max: float
    flagged: int
    false_positive_rate: float
    models_agreed: int
    scaled_value_min: float
    scaled_value_max: float
    tabnet_logit_gap_min: float | None = None
    tabnet_logit_gap_max: float | None = None


@dataclass
class Diagnosis:
    generated_at: str
    model_version: str
    corpus: str
    paths: list[str]
    degenerate_features: list[str]
    training_constants: dict[str, float]
    real_value_stats: dict[str, dict[str, float]]
    threshold: float
    xgboost_weight: float
    ensemble_ceiling_before: float
    ensemble_ceiling_after: float
    before: dict[str, Any] = field(default_factory=dict)
    after: dict[str, Any] = field(default_factory=dict)
    verdict_changes: int = 0
    per_file: list[dict[str, Any]] = field(default_factory=list)


def _identity_neutralise(self: Any, scaled: np.ndarray) -> np.ndarray:  # noqa: ANN401
    """Stand-in for `_neutralise_degenerate` that does nothing -- i.e. the behaviour
    `docs/limitations.md` §3 measured, reproduced on demand so "before" and "after" are
    the same files in the same process."""
    return scaled


def _tabnet_logit_gap(bundle: Any, row: np.ndarray) -> float | None:  # noqa: ANN401
    """Malicious-minus-benign raw logit, if the TabNet network can be reached.

    `docs/limitations.md` §3 quotes a gap of -5.145e7, identical to four significant
    figures across probes, as the direct evidence of softmax saturation. Reading it
    requires the network behind `predict_proba`, which is an implementation detail of
    pytorch-tabnet, so every failure mode here degrades to `None` rather than taking
    the run down -- the probability-level numbers are the ones that matter.
    """
    try:
        import torch

        network = bundle.tabnet.network
        network.eval()
        with torch.no_grad():
            output = network(torch.as_tensor(row, dtype=torch.float32))
        logits = output[0] if isinstance(output, tuple) else output
        values = np.asarray(logits.detach().cpu().numpy()).reshape(-1)
        if values.size < 2:
            return None
        return float(values[1] - values[0])
    except Exception:  # noqa: BLE001 - diagnostic only, never fatal
        return None


def _summarise(
    mode: str,
    records: list[dict[str, Any]],
    threshold: float,
) -> ModeStats:
    tabnet = [r["tabnet_calibrated"] for r in records]
    xgboost = [r["xgboost_calibrated"] for r in records]
    ensemble = [r["ensemble_probability"] for r in records]
    scaled_min = min(r["scaled_min"] for r in records)
    scaled_max = max(r["scaled_max"] for r in records)
    gaps = [r["tabnet_logit_gap"] for r in records if r["tabnet_logit_gap"] is not None]
    flagged = sum(1 for value in ensemble if value >= threshold)
    return ModeStats(
        mode=mode,
        files=len(records),
        tabnet_distinct=len(set(tabnet)),
        tabnet_min=min(tabnet),
        tabnet_max=max(tabnet),
        xgboost_distinct=len(set(xgboost)),
        xgboost_min=min(xgboost),
        xgboost_max=max(xgboost),
        ensemble_distinct=len(set(ensemble)),
        ensemble_min=min(ensemble),
        ensemble_max=max(ensemble),
        flagged=flagged,
        false_positive_rate=flagged / len(records) if records else float("nan"),
        models_agreed=sum(1 for r in records if r["models_agreed"]),
        scaled_value_min=scaled_min,
        scaled_value_max=scaled_max,
        tabnet_logit_gap_min=min(gaps) if gaps else None,
        tabnet_logit_gap_max=max(gaps) if gaps else None,
    )


def extract_corpus(paths: Sequence[Path]) -> list[tuple[Path, dict[str, float]]]:
    """Extract every path once, and once only.

    Extraction dominates the runtime (`docs/limitations.md` §7: ~256 ms/MB, Shannon
    entropy over section bytes) and is independent of the setting under test, so doing
    it per mode would double the cost for nothing. Caching it also removes a subtler
    problem: both modes are then guaranteed to see byte-identical inputs, so any
    difference in the output is attributable to the one line being toggled and to
    nothing else. Unparseable files are skipped here, which keeps the two modes over
    the same corpus by construction.
    """
    items: list[tuple[Path, dict[str, float]]] = []
    for path in paths:
        try:
            vector = extract_features(path)
        except Exception:  # noqa: BLE001 - unparseable file, not a diagnostic failure
            continue
        items.append((path, dict(vector.values)))
    return items


def score_cached(
    items: Sequence[tuple[Path, dict[str, float]]], neutralise: bool
) -> list[dict[str, Any]]:
    """Score pre-extracted feature dicts through the production engine, with
    constant-feature neutralisation on or off.

    The toggle is a monkeypatch of `Preprocessor._neutralise_degenerate` rather than a
    reimplementation of the transform, so the "before" number is the real pipeline
    minus exactly one line, and is restored in a `finally` so a failure mid-corpus
    cannot leave the process scoring wrongly.
    """
    engine = get_engine()
    bundle = engine.bundle
    original = preprocess_module.Preprocessor._neutralise_degenerate
    if not neutralise:
        preprocess_module.Preprocessor._neutralise_degenerate = _identity_neutralise  # type: ignore[method-assign]
    records: list[dict[str, Any]] = []
    try:
        for path, values in items:
            scaled = np.asarray(bundle.preprocessor.transform_single(values))
            prediction = engine.predict(values)
            records.append(
                {
                    "path": str(path),
                    "xgboost_raw": prediction.xgboost_raw,
                    "tabnet_raw": prediction.tabnet_raw,
                    "xgboost_calibrated": round(prediction.xgboost_calibrated, 6),
                    "tabnet_calibrated": round(prediction.tabnet_calibrated, 6),
                    "ensemble_probability": round(prediction.ensemble_probability, 6),
                    "verdict": prediction.verdict,
                    "models_agreed": bool(prediction.models_agreed),
                    "scaled_min": float(scaled.min()),
                    "scaled_max": float(scaled.max()),
                    "tabnet_logit_gap": _tabnet_logit_gap(
                        bundle, scaled.reshape(1, -1).astype(np.float32)
                    ),
                    "features": values,
                }
            )
    finally:
        preprocess_module.Preprocessor._neutralise_degenerate = original  # type: ignore[method-assign]
    return records


def degenerate_detail(bundle: Any) -> tuple[list[str], dict[str, float]]:  # noqa: ANN401
    """The features that were constant at fit time, and the constant each one held.

    For a zero-variance column `StandardScaler` stores the constant in `mean_` and sets
    `scale_ = 1.0` only to avoid dividing by zero, so `(x - mean_) / 1.0` is the raw
    offset from the training constant -- which is why forcing the scaled column to 0.0
    is *identical* to substituting the training constant before scaling, not merely
    similar to it. Both are recorded so the ADR can state that equivalence as measured
    fact.
    """
    scaler = getattr(bundle.preprocessor, "_scaler", None)
    if scaler is None or not hasattr(scaler, "var_"):
        return [], {}
    names: list[str] = []
    constants: dict[str, float] = {}
    for index, name in enumerate(FEATURE_NAMES):
        if float(scaler.var_[index]) == 0.0:
            names.append(name)
            constants[name] = float(scaler.mean_[index])
    return names, constants


def real_value_stats(
    records: list[dict[str, Any]], names: Sequence[str]
) -> dict[str, dict[str, float]]:
    """What the *real* files actually hold in the constant features.

    This is the other half of the limitation: the columns are constant in training and
    emphatically not constant at inference, which is the whole train/serve mismatch.
    These numbers are also what the scan report has to show the analyst, marked as not
    used by the model.
    """
    stats: dict[str, dict[str, float]] = {}
    for name in names:
        values = [
            float(r["features"][name]) for r in records if r["features"].get(name) is not None
        ]
        if not values:
            continue
        stats[name] = {
            "min": min(values),
            "max": max(values),
            "median": float(statistics.median(values)),
            "distinct": float(len(set(values))),
        }
    return stats


def diagnose(paths: Sequence[Path], corpus_name: str) -> Diagnosis:
    from voxa.core.ensemble import combine

    engine = get_engine()
    bundle = engine.bundle
    names, constants = degenerate_detail(bundle)

    items = extract_corpus(paths)
    if not items:
        raise SystemExit(
            "No file in the corpus could be parsed. Check that the corpus paths exist."
        )
    before_records = score_cached(items, neutralise=False)
    after_records = score_cached(items, neutralise=True)

    threshold = float(bundle.ensemble.threshold)
    weight = float(bundle.ensemble.xgboost_weight or 1.0)
    before_by_path = {r["path"]: r for r in before_records}
    per_file = [
        {
            "path": r["path"],
            "ensemble_before": before_by_path[r["path"]]["ensemble_probability"],
            "ensemble_after": r["ensemble_probability"],
            "tabnet_before": before_by_path[r["path"]]["tabnet_calibrated"],
            "tabnet_after": r["tabnet_calibrated"],
            "xgboost_before": before_by_path[r["path"]]["xgboost_calibrated"],
            "xgboost_after": r["xgboost_calibrated"],
            "verdict_before": before_by_path[r["path"]]["verdict"],
            "verdict_after": r["verdict"],
        }
        for r in after_records
    ]
    changes = sum(1 for r in after_records if before_by_path[r["path"]]["verdict"] != r["verdict"])

    return Diagnosis(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model_version=engine.model_version,
        corpus=corpus_name,
        paths=[str(path) for path, _ in items],
        degenerate_features=names,
        training_constants=constants,
        real_value_stats=real_value_stats(after_records, names),
        threshold=threshold,
        xgboost_weight=weight,
        # The ceiling §3 computes: what the ensemble returns when XGBoost is certain and
        # TabNet is pinned at zero. Identical in both modes by construction -- it is a
        # property of the ensemble weights, not of the inputs -- and reported for both
        # so the arithmetic in §3 can be checked rather than assumed.
        ensemble_ceiling_before=float(combine(bundle.ensemble, 1.0, 0.0)),
        ensemble_ceiling_after=float(combine(bundle.ensemble, 1.0, 0.0)),
        before=asdict(_summarise("before (neutralisation disabled)", before_records, threshold)),
        after=asdict(_summarise("after (as shipped)", after_records, threshold)),
        verdict_changes=changes,
        per_file=per_file,
    )


def _print(diagnosis: Diagnosis) -> None:
    print()
    print(f"Model version: {diagnosis.model_version}")
    print(f"Corpus: {diagnosis.corpus} ({len(diagnosis.paths)} files scored twice)")
    print(f"Threshold: {diagnosis.threshold:.4f}   xgboost_weight: {diagnosis.xgboost_weight}")
    print(f"Ensemble ceiling with TabNet pinned at 0: {diagnosis.ensemble_ceiling_after:.4f}")
    print()
    print(f"Constant-at-fit-time features ({len(diagnosis.degenerate_features)}):")
    for name in diagnosis.degenerate_features:
        stats = diagnosis.real_value_stats.get(name, {})
        print(
            f"  {name:<30} training constant {diagnosis.training_constants[name]:>12,.1f}"
            f"   real files: {stats.get('distinct', 0):.0f} distinct,"
            f" {stats.get('min', float('nan')):,.0f} .. {stats.get('max', float('nan')):,.0f}"
        )
    print()
    header = f"{'':<22}{'before':>18}{'after':>18}"
    print(header)
    print("-" * len(header))
    rows = [
        ("TabNet distinct", "tabnet_distinct", "{:.0f}"),
        ("TabNet min", "tabnet_min", "{:.6f}"),
        ("TabNet max", "tabnet_max", "{:.6f}"),
        ("XGBoost distinct", "xgboost_distinct", "{:.0f}"),
        ("XGBoost min", "xgboost_min", "{:.6f}"),
        ("XGBoost max", "xgboost_max", "{:.6f}"),
        ("Ensemble distinct", "ensemble_distinct", "{:.0f}"),
        ("Ensemble max", "ensemble_max", "{:.6f}"),
        ("Flagged", "flagged", "{:.0f}"),
        ("FPR", "false_positive_rate", "{:.2%}"),
        ("models_agreed", "models_agreed", "{:.0f}"),
        ("scaled value min", "scaled_value_min", "{:.4g}"),
        ("scaled value max", "scaled_value_max", "{:.4g}"),
        ("TabNet logit gap min", "tabnet_logit_gap_min", "{:.4g}"),
        ("TabNet logit gap max", "tabnet_logit_gap_max", "{:.4g}"),
    ]
    for label, key, fmt in rows:
        b, a = diagnosis.before.get(key), diagnosis.after.get(key)
        bs = fmt.format(b) if b is not None else "n/a"
        as_ = fmt.format(a) if a is not None else "n/a"
        print(f"{label:<22}{bs:>18}{as_:>18}")
    print()
    print(f"Verdict changes between the two modes: {diagnosis.verdict_changes}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score real benign files twice -- with constant-feature neutralisation off "
            "and on -- and report what changes."
        )
    )
    parser.add_argument(
        "--corpus",
        choices=("easy", "hard", "both"),
        default="easy",
        help="easy = System32 control; hard = installers/self-extractors from Program Files",
    )
    parser.add_argument("--limit", type=int, default=40, help="max files per corpus")
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)

    from training.evaluation.robustness import (
        EASY_BENIGN_ROOT,
        HARD_BENIGN_ROOTS,
        HARD_BENIGN_TOKENS,
        collect_benign,
    )

    paths: list[Path] = []
    if args.corpus in ("easy", "both"):
        paths += collect_benign((EASY_BENIGN_ROOT,), None, args.limit)
    if args.corpus in ("hard", "both"):
        paths += collect_benign(HARD_BENIGN_ROOTS, HARD_BENIGN_TOKENS, args.limit)
    if not paths:
        parser.error("no benign files found on this machine for the requested corpus")

    print("Loading the inference bundle (cold start can take ~60 s)...", flush=True)
    diagnosis = diagnose(paths, args.corpus)
    _print(diagnosis)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(diagnosis)
    args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
