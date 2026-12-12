"""Unit tests for training/evaluation/diagnose_constant_features.py (fix-plan Phase 2).

No model bundle and no real PE files: the engine is a stub whose preprocessor is a
*real* `Preprocessor` fitted on a frame with a genuinely constant column, so the
neutralisation toggle under test has something real to toggle. That matters -- a stub
preprocessor would let the toggle pass its tests while doing nothing to the pipeline.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from training.evaluation import diagnose_constant_features as mod
from voxa.core import preprocess as preprocess_module
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.prediction import PredictionResult, StageTimings
from voxa.core.preprocess import Preprocessor

CONSTANT_FEATURE = "image_base"
CONSTANT_VALUE = 0.0
#: A 64-bit default image base -- the value `docs/limitations.md` §3 names as reaching
#: the network unscaled at 5,368,709,120.
REAL_IMAGE_BASE = float(0x140000000)


def _training_frame(rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {}
    for name in FEATURE_NAMES:
        if name == CONSTANT_FEATURE:
            data[name] = np.full(rows, CONSTANT_VALUE)
        else:
            data[name] = rng.uniform(1.0, 100.0, size=rows)
    return pd.DataFrame(data)


class _Ensemble:
    threshold = 0.5
    xgboost_weight = 0.75
    strategy = "weighted"


class _StubTabNet:
    network = None


class _StubBundle:
    def __init__(self, preprocessor: Preprocessor):
        self.preprocessor = preprocessor
        self.ensemble = _Ensemble()
        self.tabnet = _StubTabNet()


class _StubEngine:
    """Predicts from the *scaled* vector, so what the preprocessor does is visible in
    the output. TabNet saturates to 0.0 on a large-magnitude input, which is the
    behaviour `docs/limitations.md` §3 measured."""

    model_version = "stub-1"

    def __init__(self, preprocessor: Preprocessor):
        self._bundle = _StubBundle(preprocessor)

    @property
    def bundle(self) -> _StubBundle:
        return self._bundle

    def predict(self, values: dict[str, float]) -> PredictionResult:
        scaled = np.asarray(self._bundle.preprocessor.transform_single(values))
        magnitude = float(np.abs(scaled).max())
        tabnet = 0.0 if magnitude > 1e3 else round(1.0 / (1.0 + magnitude), 6)
        xgb = round(min(0.9, magnitude / 100.0), 6)
        ensemble = 0.75 * xgb + 0.25 * tabnet
        return PredictionResult(
            xgboost_raw=xgb,
            tabnet_raw=tabnet,
            xgboost_calibrated=xgb,
            tabnet_calibrated=tabnet,
            ensemble_probability=ensemble,
            verdict="ransomware" if ensemble >= 0.5 else "benign",
            models_agreed=abs(xgb - tabnet) < 0.5,
            threshold=0.5,
            model_version="stub-1",
            spec_version="1.0.0",
            timings=StageTimings(preprocess_ms=0.0, xgboost_ms=0.0, tabnet_ms=0.0, ensemble_ms=0.0),
        )


@pytest.fixture()
def fitted_preprocessor() -> Preprocessor:
    return Preprocessor().fit(_training_frame())


@pytest.fixture()
def stub_engine(monkeypatch, fitted_preprocessor):
    engine = _StubEngine(fitted_preprocessor)
    monkeypatch.setattr(mod, "get_engine", lambda *a, **k: engine)
    return engine


def _values(image_base: float = REAL_IMAGE_BASE) -> dict[str, float]:
    values = {name: 10.0 for name in FEATURE_NAMES}
    values[CONSTANT_FEATURE] = image_base
    return values


# ------------------------------------------------- the premise under test


def test_the_fitted_preprocessor_really_has_a_degenerate_column(fitted_preprocessor):
    assert fitted_preprocessor.degenerate_features() == (CONSTANT_FEATURE,)


def test_neutralisation_is_what_keeps_the_scaled_vector_in_range(fitted_preprocessor):
    index = FEATURE_NAMES.index(CONSTANT_FEATURE)
    with_fix = fitted_preprocessor.transform_single(_values())
    original = preprocess_module.Preprocessor._neutralise_degenerate
    preprocess_module.Preprocessor._neutralise_degenerate = mod._identity_neutralise
    try:
        without_fix = fitted_preprocessor.transform_single(_values())
    finally:
        preprocess_module.Preprocessor._neutralise_degenerate = original
    assert with_fix[index] == 0.0
    assert without_fix[index] == pytest.approx(REAL_IMAGE_BASE)
    assert abs(with_fix).max() < 10
    assert abs(without_fix).max() > 1e9


def test_identity_neutralise_returns_the_array_unchanged():
    array = np.array([[1.0, 2.0, 3.0]])
    assert mod._identity_neutralise(None, array) is array


# ------------------------------------------------------------ the toggle


def test_score_cached_toggles_the_pipeline_and_restores_it(stub_engine, tmp_path):
    items = [(tmp_path / "a.exe", _values())]

    before = mod.score_cached(items, neutralise=False)
    after = mod.score_cached(items, neutralise=True)

    assert before[0]["tabnet_calibrated"] == 0.0  # saturated, as §3 measured
    assert after[0]["tabnet_calibrated"] > 0.0  # varied again
    assert before[0]["scaled_max"] > 1e9
    assert after[0]["scaled_max"] < 10
    # and the production method is back in place afterwards
    assert preprocess_module.Preprocessor._neutralise_degenerate is not mod._identity_neutralise


def test_score_cached_restores_the_method_even_when_scoring_raises(stub_engine, tmp_path):
    original = preprocess_module.Preprocessor._neutralise_degenerate

    def boom(self, values):
        raise RuntimeError("scoring blew up")

    stub_engine.predict = boom.__get__(stub_engine)
    with pytest.raises(RuntimeError, match="scoring blew up"):
        mod.score_cached([(tmp_path / "a.exe", _values())], neutralise=False)
    assert preprocess_module.Preprocessor._neutralise_degenerate is original


def test_score_cached_with_neutralisation_never_patches_anything(stub_engine, tmp_path):
    original = preprocess_module.Preprocessor._neutralise_degenerate
    mod.score_cached([(tmp_path / "a.exe", _values())], neutralise=True)
    assert preprocess_module.Preprocessor._neutralise_degenerate is original


# -------------------------------------------------------- extraction once


def test_extract_corpus_skips_unparseable_files_and_extracts_once(monkeypatch, tmp_path):
    calls = []

    class _Vector:
        values = {name: 1.0 for name in FEATURE_NAMES}

    def fake_extract(path):
        calls.append(path)
        if path.name == "bad.exe":
            raise ValueError("not a PE")
        return _Vector()

    monkeypatch.setattr(mod, "extract_features", fake_extract)
    paths = [tmp_path / "good.exe", tmp_path / "bad.exe", tmp_path / "also_good.exe"]
    items = mod.extract_corpus(paths)

    assert [p.name for p, _ in items] == ["good.exe", "also_good.exe"]
    assert len(calls) == 3  # every path attempted exactly once, none twice


# ------------------------------------------------------------ reporting


def _record(**overrides):
    base = {
        "path": "a.exe",
        "xgboost_raw": 0.1,
        "tabnet_raw": 0.0,
        "xgboost_calibrated": 0.1,
        "tabnet_calibrated": 0.0,
        "ensemble_probability": 0.075,
        "verdict": "benign",
        "models_agreed": True,
        "scaled_min": -2.0,
        "scaled_max": 3.0,
        "tabnet_logit_gap": -3.0,
        "features": {name: 1.0 for name in FEATURE_NAMES},
    }
    base.update(overrides)
    return base


def test_summarise_counts_distinct_outputs_and_the_false_positive_rate():
    records = [
        _record(tabnet_calibrated=0.0, ensemble_probability=0.1),
        _record(tabnet_calibrated=0.0, ensemble_probability=0.9),
        _record(tabnet_calibrated=0.4, ensemble_probability=0.9),
    ]
    stats = mod._summarise("after", records, threshold=0.5)
    assert stats.files == 3
    assert stats.tabnet_distinct == 2
    assert stats.ensemble_distinct == 2
    assert stats.flagged == 2
    assert stats.false_positive_rate == pytest.approx(2 / 3)
    assert stats.tabnet_logit_gap_min == -3.0


def test_summarise_reports_no_logit_gap_when_none_could_be_read():
    stats = mod._summarise("after", [_record(tabnet_logit_gap=None)], threshold=0.5)
    assert stats.tabnet_logit_gap_min is None
    assert stats.tabnet_logit_gap_max is None


def test_degenerate_detail_reports_the_constant_each_feature_held(fitted_preprocessor):
    names, constants = mod.degenerate_detail(_StubBundle(fitted_preprocessor))
    assert names == [CONSTANT_FEATURE]
    # For a zero-variance column StandardScaler stores the constant in mean_, which is
    # why forcing the scaled column to 0.0 equals substituting the training constant.
    assert constants[CONSTANT_FEATURE] == pytest.approx(CONSTANT_VALUE)


def test_degenerate_detail_is_empty_without_a_fitted_scaler():
    class _Empty:
        preprocessor = object()

    assert mod.degenerate_detail(_Empty()) == ([], {})


def test_real_value_stats_shows_the_features_are_not_constant_at_inference():
    records = [
        _record(features={**{n: 1.0 for n in FEATURE_NAMES}, CONSTANT_FEATURE: 4194304.0}),
        _record(features={**{n: 1.0 for n in FEATURE_NAMES}, CONSTANT_FEATURE: REAL_IMAGE_BASE}),
    ]
    stats = mod.real_value_stats(records, [CONSTANT_FEATURE])
    assert stats[CONSTANT_FEATURE]["min"] == 4194304.0
    assert stats[CONSTANT_FEATURE]["max"] == REAL_IMAGE_BASE
    assert stats[CONSTANT_FEATURE]["distinct"] == 2.0


def test_real_value_stats_skips_a_feature_with_no_values():
    assert mod.real_value_stats([], [CONSTANT_FEATURE]) == {}


# ------------------------------------------------------------ end to end


def test_diagnose_records_both_modes_and_the_verdict_changes(stub_engine, monkeypatch, tmp_path):
    class _Vector:
        values = _values()

    monkeypatch.setattr(mod, "extract_features", lambda path: _Vector())
    diagnosis = mod.diagnose([tmp_path / "a.exe", tmp_path / "b.exe"], "stub")

    assert diagnosis.corpus == "stub"
    assert len(diagnosis.paths) == 2
    assert diagnosis.degenerate_features == [CONSTANT_FEATURE]
    assert diagnosis.before["tabnet_distinct"] == 1
    assert diagnosis.before["tabnet_max"] == 0.0
    assert diagnosis.after["tabnet_max"] > 0.0
    assert len(diagnosis.per_file) == 2
    assert diagnosis.per_file[0]["tabnet_before"] == 0.0
    assert diagnosis.per_file[0]["tabnet_after"] > 0.0
    assert math.isfinite(diagnosis.before["false_positive_rate"])
    assert diagnosis.threshold == 0.5


def test_diagnose_refuses_an_entirely_unparseable_corpus(stub_engine, monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "extract_features", lambda path: (_ for _ in ()).throw(ValueError()))
    with pytest.raises(SystemExit, match="could be parsed"):
        mod.diagnose([tmp_path / "a.exe"], "stub")


def test_print_runs_without_a_logit_gap(stub_engine, monkeypatch, tmp_path, capsys):
    class _Vector:
        values = _values()

    monkeypatch.setattr(mod, "extract_features", lambda path: _Vector())
    diagnosis = mod.diagnose([tmp_path / "a.exe"], "stub")
    mod._print(diagnosis)
    out = capsys.readouterr().out
    assert "Constant-at-fit-time features (1)" in out
    assert CONSTANT_FEATURE in out
    assert "TabNet distinct" in out
