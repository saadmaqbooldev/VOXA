import pytest
from pydantic import ValidationError

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.feature_vector import FeatureVector


def _valid_values() -> dict[str, float]:
    return {name: float(i) for i, name in enumerate(FEATURE_NAMES)}


def test_valid_feature_vector_round_trips():
    fv = FeatureVector(sha256="a" * 64, values=_valid_values())
    assert fv.as_array() == [float(i) for i in range(23)]


def test_rejects_wrong_length():
    values = _valid_values()
    del values[FEATURE_NAMES[0]]
    with pytest.raises(ValidationError):
        FeatureVector(sha256="a" * 64, values=values)


def test_rejects_wrong_order():
    values = _valid_values()
    keys = list(values.keys())
    keys[0], keys[1] = keys[1], keys[0]
    reordered = {k: values[k] for k in keys}
    with pytest.raises(ValidationError):
        FeatureVector(sha256="a" * 64, values=reordered)


def test_is_frozen():
    fv = FeatureVector(sha256="a" * 64, values=_valid_values())
    with pytest.raises(ValidationError):
        fv.sha256 = "b" * 64
