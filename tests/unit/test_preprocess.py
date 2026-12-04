"""Roadmap Chunk 3.2: the training-side transform() and the inference-side
transform_single() must produce numerically identical output for the same row --
this is the guard against training-serving skew and must stay in CI.
"""

import numpy as np
import pandas as pd
import pytest

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.preprocess import Preprocessor, PreprocessorVersionMismatch


def _synthetic_training_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for name in FEATURE_NAMES:
        if name in ("mean_section_entropy", "max_section_entropy"):
            # Mix of real entropy values and the -1.0 "zero sections" sentinel.
            values = rng.uniform(0, 8, size=n)
            values[rng.random(n) < 0.05] = -1.0
            data[name] = values
        elif name == "signature_present":
            data[name] = rng.integers(0, 2, size=n).astype(float)
        else:
            # Non-negative, heavy-tailed-ish counts/sizes -- lognormal is a
            # reasonable stand-in for the real size/count fields' shape.
            data[name] = rng.lognormal(mean=5, sigma=2, size=n)
    return pd.DataFrame(data)


def test_fit_requires_train_only_then_transform_produces_right_shape():
    train = _synthetic_training_frame(200)
    pre = Preprocessor().fit(train)
    out = pre.transform(train)
    assert out.shape == (200, 23)


def test_transform_before_fit_raises():
    pre = Preprocessor()
    with pytest.raises(RuntimeError):
        pre.transform(_synthetic_training_frame(5))


def test_sentinel_entropy_is_imputed_not_left_as_minus_one():
    train = _synthetic_training_frame(200)
    pre = Preprocessor().fit(train)

    row = train.iloc[[0]].copy()
    row["mean_section_entropy"] = -1.0
    row["max_section_entropy"] = -1.0
    out = pre.transform(row)[0]

    entropy_idx_mean = FEATURE_NAMES.index("mean_section_entropy")
    entropy_idx_max = FEATURE_NAMES.index("max_section_entropy")
    # After imputation + scaling, a formerly-sentinel value should land near the
    # training median's scaled position (~0), not at some huge negative outlier
    # the raw -1.0 would have produced after log1p/scaling of other features.
    assert abs(out[entropy_idx_mean]) < 3
    assert abs(out[entropy_idx_max]) < 3


def test_training_path_and_inference_path_are_numerically_identical():
    """The parity test. Same row, two call paths -- must match exactly."""
    train = _synthetic_training_frame(200)
    pre = Preprocessor().fit(train)

    single_row_df = train.iloc[[5]]
    training_path_result = pre.transform(single_row_df)[0]

    inference_path_values = train.iloc[5].to_dict()
    inference_path_result = pre.transform_single(inference_path_values)

    np.testing.assert_array_equal(training_path_result, inference_path_result)


def test_parity_holds_for_a_row_with_sentinel_entropy():
    train = _synthetic_training_frame(200)
    pre = Preprocessor().fit(train)

    row = train.iloc[0].to_dict()
    row["mean_section_entropy"] = -1.0
    row["max_section_entropy"] = -1.0
    df_row = pd.DataFrame([row])

    training_path_result = pre.transform(df_row)[0]
    inference_path_result = pre.transform_single(row)

    np.testing.assert_array_equal(training_path_result, inference_path_result)


def test_save_and_load_round_trips_and_matches_original(tmp_path):
    train = _synthetic_training_frame(200)
    pre = Preprocessor().fit(train)
    original_output = pre.transform(train)

    save_path = tmp_path / "preprocessor.joblib"
    pre.save(save_path)
    loaded = Preprocessor.load(save_path)
    loaded_output = loaded.transform(train)

    np.testing.assert_array_equal(original_output, loaded_output)


def test_load_rejects_mismatched_feature_spec_version(tmp_path, monkeypatch):
    train = _synthetic_training_frame(50)
    pre = Preprocessor().fit(train)
    save_path = tmp_path / "preprocessor.joblib"
    pre.save(save_path)

    import joblib

    data = joblib.load(save_path)
    data["feature_spec_version"] = "0.0.1-old"
    joblib.dump(data, save_path)

    with pytest.raises(PreprocessorVersionMismatch):
        Preprocessor.load(save_path)


def test_fit_only_touches_training_data_not_val_or_test():
    # A regression guard for the DoD requirement "no fit ever touches
    # validation or test data": fitting on a subset and transforming a
    # disjoint, differently-distributed subset should use the *training*
    # subset's median/scale, not silently refit on whatever is transformed.
    train = _synthetic_training_frame(200, seed=1)
    other_distribution = _synthetic_training_frame(50, seed=99) * 1000  # shifted scale

    pre = Preprocessor().fit(train)
    medians_after_fit = dict(pre._medians)  # type: ignore[arg-type]

    pre.transform(other_distribution)  # must not refit
    assert pre._medians == medians_after_fit


def test_fit_handles_a_column_that_is_entirely_missing():
    # A degenerate but real edge case: an entire feature column NaN in the
    # training split has an undefined median -- must fall back to a finite
    # value (0.0), never leave NaN in the fitted medians or poison transform().
    train = _synthetic_training_frame(100)
    train["address_of_entry_point"] = np.nan

    pre = Preprocessor().fit(train)
    assert pre._medians["address_of_entry_point"] == 0.0

    out = pre.transform(train)
    assert not np.isnan(out).any()
