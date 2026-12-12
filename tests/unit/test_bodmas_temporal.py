"""Unit tests for the Phase 4 BODMAS temporal scripts.

Phase 4 was written, linted and left untested, which the fix-progress notes flagged as
owed before the commit. This file pays that debt.

Scope is deliberate. Neither script can be run end to end here: `verify_bodmas_indices`
needs the `ember` library in a separate environment (it conflicts with this project's
pinned numpy/scikit-learn), and `bodmas_temporal` needs the 261 MB `bodmas.npz` plus a
verified index file that does not exist yet. Tests that require either would be skipped
on every machine, which is the same as not having them.

What *is* testable is every pure decision the two scripts make, and those are where the
errors that would silently corrupt a published number live:

- the float comparison that decides whether a column matches (`close_enough`);
- the getters that say what each feature's expected value is;
- the refusal logic that stops Phase 4 running on an unverified or under-verified index;
- the matrix assembly that must put EMBER's columns in the same order as BODMAS's.

The parts left untested are the two I/O functions, and they are named here so the gap is
visible rather than implied: `load_bodmas_matrix` (reads the npz and the metadata CSVs)
and `run` (fits the models).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from training.research import bodmas_temporal

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_verify_module() -> Any:
    """`scripts/` is not a package with an `__init__.py`, and the module must import
    without the `ember` library present -- which it does, because `verify()` imports
    `ember` inside the function body. Loading it by path proves both at once."""
    path = REPO_ROOT / "scripts" / "verify_bodmas_indices.py"
    spec = importlib.util.spec_from_file_location("verify_bodmas_indices", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_module = _load_verify_module()


# -- close_enough: the comparison the whole index verification rests on ----------


def test_close_enough_treats_zero_as_an_absolute_comparison():
    """A relative tolerance around zero would be zero, so nothing would ever match a
    feature whose expected value is 0 -- and several of the 23 are 0 constantly."""
    assert verify_module.close_enough(0.0, 0.0)
    assert verify_module.close_enough(1e-6, 0.0)
    assert not verify_module.close_enough(0.1, 0.0)


def test_close_enough_scales_with_magnitude():
    """EMBER's vector is float32, so a 32-bit timestamp cannot be compared exactly
    against the Python int from the JSON. The tolerance must grow with the value."""
    timestamp = 1_500_000_000.0
    assert verify_module.close_enough(timestamp + 10.0, timestamp)
    assert not verify_module.close_enough(timestamp * 1.1, timestamp)


def test_close_enough_never_tightens_below_the_absolute_tolerance():
    """`max(1.0, abs(expected))` is what keeps small expected values from producing a
    tolerance so tight that float32 rounding fails it."""
    assert verify_module.close_enough(1.0 + 1e-6, 1.0)
    assert verify_module.close_enough(2.0 + 1e-6, 2.0)


def test_close_enough_is_symmetric_about_the_expected_value():
    expected = 1000.0
    delta = verify_module.RELATIVE_TOLERANCE * expected * 0.5
    assert verify_module.close_enough(expected + delta, expected)
    assert verify_module.close_enough(expected - delta, expected)


# -- the candidate getters ------------------------------------------------------


def _raw_record() -> dict[str, Any]:
    """A minimal EMBER raw JSONL record, shaped like the real thing."""
    return {
        "section": {"sections": [{"name": ".text"}, {"name": ".data"}]},
        "header": {
            "coff": {"timestamp": 1_500_000_000},
            "optional": {
                "major_linker_version": 14,
                "sizeof_code": 4096,
                "sizeof_headers": 1024,
                "sizeof_image": 32768,
            },
        },
        "imports": {"kernel32.dll": ["CreateFileW", "WriteFile"], "user32.dll": ["MessageBoxW"]},
        "exports": ["DllMain"],
        "datadirectories": [],
        "general": {"has_signature": 1, "exports": 1, "imports": 3},
        "resources": {"entries": []},
    }


def test_every_candidate_declares_a_getter_and_a_proxy_field():
    """`proxy` may be None, but it must be present: a proxy silently treated as exact
    would make the temporal result unreadable, which is the module's own warning."""
    assert verify_module.CANDIDATES, "no candidates defined"
    for name, spec in verify_module.CANDIDATES.items():
        assert callable(spec["getter"]), name
        assert "proxy" in spec, name


def test_the_unambiguous_getters_read_the_fields_they_claim():
    record = _raw_record()
    candidates = verify_module.CANDIDATES
    assert candidates["number_of_sections"]["getter"](record) == 2
    assert candidates["timedatestamp"]["getter"](record) == 1_500_000_000
    assert candidates["major_linker_version"]["getter"](record) == 14


def test_a_getter_raises_rather_than_inventing_a_value_for_a_malformed_record():
    """`verify()` catches KeyError/TypeError and records the feature as unconfirmed.
    A getter that returned a default instead would confirm a column against a value
    that was never in the file."""
    record = _raw_record()
    del record["header"]["coff"]["timestamp"]
    with pytest.raises((KeyError, TypeError)):
        verify_module.CANDIDATES["timedatestamp"]["getter"](record)


# -- load_verified: the refusal that protects every Phase 4 number --------------


def _index_payload(confirmed: int, unconfirmed: int = 0) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for i in range(confirmed):
        features[f"feature_{i}"] = {"confirmed": True, "index": i, "proxy": None}
    for i in range(unconfirmed):
        features[f"unconfirmed_{i}"] = {"confirmed": False, "reason": "ambiguous"}
    return {"features": features}


def test_load_verified_refuses_a_missing_index_file(tmp_path):
    """Phase 4 must not run on an unverified column index: a wrong index silently
    trains on the wrong feature and produces a number that looks plausible."""
    with pytest.raises(SystemExit) as caught:
        bodmas_temporal.load_verified(tmp_path / "nope.json")
    assert "verify_bodmas_indices" in str(caught.value)


def test_load_verified_refuses_too_few_confirmed_features(tmp_path):
    path = tmp_path / "indices.json"
    below = bodmas_temporal.MIN_VERIFIED_FEATURES - 1
    path.write_text(json.dumps(_index_payload(below)), encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        bodmas_temporal.load_verified(path)
    message = str(caught.value)
    assert str(below) in message
    assert "could not be run" in message, "the refusal should state the honest outcome"


def test_load_verified_accepts_exactly_the_threshold(tmp_path):
    """Boundary: the check is `< MIN`, so the threshold itself must pass. An
    off-by-one here would block a defensible run."""
    path = tmp_path / "indices.json"
    path.write_text(
        json.dumps(_index_payload(bodmas_temporal.MIN_VERIFIED_FEATURES)), encoding="utf-8"
    )
    loaded = bodmas_temporal.load_verified(path)
    assert len(loaded["confirmed"]) == bodmas_temporal.MIN_VERIFIED_FEATURES


def test_load_verified_drops_unconfirmed_features_and_keeps_the_payload(tmp_path):
    path = tmp_path / "indices.json"
    payload = _index_payload(bodmas_temporal.MIN_VERIFIED_FEATURES, unconfirmed=3)
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = bodmas_temporal.load_verified(path)
    assert len(loaded["confirmed"]) == bodmas_temporal.MIN_VERIFIED_FEATURES
    assert all(entry["confirmed"] for entry in loaded["confirmed"].values())
    # The full payload is kept so the report can state what was rejected and why.
    assert len(loaded["payload"]["features"]) == bodmas_temporal.MIN_VERIFIED_FEATURES + 3


# -- ember_matrix: column order is the correctness property ---------------------


def test_ember_matrix_follows_the_confirmed_feature_order_not_the_frame_order():
    """BODMAS's matrix is built by indexing `confirmed`'s columns in iteration order.
    If the EMBER side used the DataFrame's own column order instead, the two matrices
    would be silently transposed feature-for-feature and every number would be wrong."""
    frame = pd.DataFrame({"b_feature": [10.0, 20.0], "a_feature": [1.0, 2.0]})
    confirmed = {"a_feature": {"index": 0}, "b_feature": {"index": 1}}
    matrix = bodmas_temporal.ember_matrix(frame, confirmed)
    assert matrix.shape == (2, 2)
    assert list(matrix[:, 0]) == [1.0, 2.0], "first column must be a_feature"
    assert list(matrix[:, 1]) == [10.0, 20.0], "second column must be b_feature"


def test_ember_matrix_binarises_the_declared_features():
    """`resource_count` is a count in the frozen spec but a presence flag on the BODMAS
    side, so it is binarised to make the two comparable."""
    assert "resource_count" in bodmas_temporal.BINARISE
    frame = pd.DataFrame({"resource_count": [0.0, 1.0, 17.0]})
    matrix = bodmas_temporal.ember_matrix(frame, {"resource_count": {"index": 0}})
    assert list(matrix[:, 0]) == [0.0, 1.0, 1.0]


def test_ember_matrix_leaves_undeclared_features_as_counts():
    frame = pd.DataFrame({"imported_dll_count": [0.0, 1.0, 17.0]})
    matrix = bodmas_temporal.ember_matrix(frame, {"imported_dll_count": {"index": 0}})
    assert list(matrix[:, 0]) == [0.0, 1.0, 17.0]


def test_ember_matrix_returns_floats_even_for_integer_input():
    """The models expect float input; an int matrix would work until a NaN appeared."""
    frame = pd.DataFrame({"number_of_sections": [1, 2, 3]})
    matrix = bodmas_temporal.ember_matrix(frame, {"number_of_sections": {"index": 0}})
    assert matrix.dtype.kind == "f"


# -- the constants the fix plan fixed -------------------------------------------


def test_the_phase_4_constants_match_the_recorded_plan():
    """These are quoted in docs/fix_progress.md; drift would make the doc wrong."""
    assert bodmas_temporal.MIN_VERIFIED_FEATURES == 8
    assert bodmas_temporal.SEED == 0
    assert 0.0 < bodmas_temporal.VAL_FRACTION < 1.0
