"""Tests for the golden-vector guard and its one narrow exception.

The guard exists so a bundle cannot be served against an expectation recorded for a
different bundle. The exception exists because regenerating that expectation requires
loading the bundle it is about to describe -- a genuine chicken-and-egg that bit the
first `bundle_v2` export, after both models had already trained.

These tests exercise `_load_golden` directly. It is private, but it is the whole guard,
and reaching it through a full `load()` would need a complete bundle on disk and would
test artifact plumbing rather than the decision under test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxa.core.features.spec import FEATURE_SPEC_VERSION
from voxa.core.inference.registry import (
    MANIFEST_NAME,
    PREVIOUS_MANIFEST_NAME,
    BundleManifest,
    ModelBundleError,
    ModelRegistry,
)


def _manifest(bundle_version: str) -> BundleManifest:
    return BundleManifest(
        bundle_version=bundle_version,
        feature_spec_version=FEATURE_SPEC_VERSION,
        training_data_tag="test",
        artifacts={
            "preprocessor": "p",
            "xgboost": "x",
            "tabnet": "t",
            "ensemble": "e",
            "calibrators": "c",
        },
        preprocessor_fit_samples=1,
        created_at="now",
    )


@pytest.fixture
def recorded_version() -> str:
    """The bundle version the committed golden vector actually names."""
    from voxa.core.inference import registry as registry_module

    path = Path(registry_module.__file__).with_name("golden_vector.json")
    if not path.exists():  # pragma: no cover - the file is committed
        pytest.skip("no committed golden vector")
    return json.loads(path.read_text(encoding="utf-8"))["bundle_version"]


def test_a_matching_golden_vector_loads(recorded_version):
    registry = ModelRegistry(Path("models"))
    golden = registry._load_golden(_manifest(recorded_version))  # noqa: SLF001
    assert golden is not None
    assert golden["bundle_version"] == recorded_version
    assert "features" in golden and "expected" in golden


def test_a_mismatched_golden_vector_is_refused_by_default():
    """The guard's whole purpose: serving v2 artifacts against a v1 expectation would
    make the self-test pass on numbers from a different model."""
    registry = ModelRegistry(Path("models"))
    with pytest.raises(ModelBundleError, match="Golden vector was recorded for bundle"):
        registry._load_golden(_manifest("bundle_from_some_other_universe"))  # noqa: SLF001


def test_the_refusal_names_the_exporter_that_regenerates_it():
    registry = ModelRegistry(Path("models"))
    with pytest.raises(ModelBundleError) as caught:
        registry._load_golden(_manifest("bundle_vX"))  # noqa: SLF001
    assert "training.research.export_bundle" in str(caught.value)


def test_an_exporter_may_bypass_the_guard_while_regenerating_the_file():
    """The narrow exception. Without it the committed golden vector could never be
    regenerated for a new bundle version: the strict load refuses, and the only thing
    that can produce a correct file is a load."""
    registry = ModelRegistry(Path("models"), MANIFEST_NAME, verify_golden=False)
    assert registry._load_golden(_manifest("bundle_v99")) is None  # noqa: SLF001


def test_the_bypass_returns_none_rather_than_the_stale_file(recorded_version):
    """Returning the stale vector would be far worse than raising: `self_test()` would
    check a previous bundle's probabilities against the new artifacts and pass or fail
    for the wrong reason. None makes `self_test()` refuse outright."""
    registry = ModelRegistry(Path("models"), MANIFEST_NAME, verify_golden=False)
    golden = registry._load_golden(_manifest("bundle_v99"))  # noqa: SLF001
    assert golden is None
    # ... and a *matching* version still comes back even with the flag set, so the flag
    # weakens nothing beyond the version check itself.
    assert registry._load_golden(_manifest(recorded_version)) is not None  # noqa: SLF001


def test_the_bypass_is_keyword_only():
    """So no call site can switch it off by passing a positional third argument while
    meaning to pass a manifest name."""
    with pytest.raises(TypeError):
        ModelRegistry(Path("models"), MANIFEST_NAME, False)  # type: ignore[misc]


def test_the_previous_manifest_name_is_exported_for_fallback():
    """`settings.bundle_manifest` can be pointed back at the superseded bundle; the name
    is a constant rather than a string literal scattered across call sites.

    The literal is pinned deliberately so that bumping the live bundle without moving the
    rollback target fails here rather than at a rollback. It tracked `bundle_v1.json`
    until the 2026-12-09 Phase 1 rebuild made `bundle_v3` live and v2 the thing to roll
    back to. v1 is still on disk and still loadable, just no longer one step back.
    """
    assert PREVIOUS_MANIFEST_NAME == "bundle_v2.json"
    assert MANIFEST_NAME != PREVIOUS_MANIFEST_NAME


def test_the_default_manifest_matches_the_configured_one():
    """A mismatch here would mean the CLI and a directly-constructed registry load
    different bundles, which is exactly the kind of split that produces a bug report
    nobody can reproduce."""
    from voxa.config import settings

    assert settings.bundle_manifest == MANIFEST_NAME
