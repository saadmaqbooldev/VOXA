"""The scan report must show a constant feature's real value AND say it was unused.

Fix-plan Phase 2 task 1, bullet 3, and ADR 0004. The point these tests defend is a
narrow one and easy to lose in a refactor: the real value stays visible, *and* it is
labelled. Hiding the value would be wrong (an analyst inspecting a PE wants
`image_base`), and showing it unlabelled beside a confidence score would be worse --
it implies the value informed the verdict when it could not have.

The marking is a display-layer lookup against the loaded bundle, not a persisted field,
per the operator's decision; `voxa/core/inference/engine.py::unused_feature_names` is
the single place that answers the question.
"""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.inference import engine as engine_module
from voxa.core.inference.engine import unused_feature_names
from voxa.testing.fakes import fake_scan_result
from voxa.ui.formatters import render_result

CONSTANT_FEATURES = (
    "size_of_initialized_data",
    "size_of_uninitialized_data",
    "address_of_entry_point",
    "image_base",
)
REAL_IMAGE_BASE = 5368709120.0


class _Preprocessor:
    def __init__(self, degenerate: tuple[str, ...]):
        self._degenerate = degenerate

    def degenerate_features(self) -> tuple[str, ...]:
        return self._degenerate


class _Bundle:
    def __init__(self, degenerate: tuple[str, ...]):
        self.preprocessor = _Preprocessor(degenerate)


class _Engine:
    def __init__(self, degenerate: tuple[str, ...]):
        self.bundle = _Bundle(degenerate)


@pytest.fixture()
def loaded_engine(monkeypatch):
    def _install(degenerate: tuple[str, ...] = CONSTANT_FEATURES):
        monkeypatch.setattr(engine_module, "_ENGINE", _Engine(degenerate))
        return degenerate

    return _install


# ---------------------------------------------------- the lookup itself


def test_unused_feature_names_is_empty_without_a_loaded_bundle(monkeypatch):
    """A renderer must never trigger a multi-second model load just to label a column,
    so no engine means no marking -- not a load, and not an exception."""
    monkeypatch.setattr(engine_module, "_ENGINE", None)
    assert unused_feature_names() == ()


def test_unused_feature_names_reports_the_bundles_constant_features(loaded_engine):
    loaded_engine()
    assert unused_feature_names() == CONSTANT_FEATURES


def test_unused_feature_names_is_empty_for_a_bundle_with_no_constant_features(loaded_engine):
    """A preprocessor fit on data where those features vary reports none, and the
    marking must then disappear completely rather than linger as a stale label."""
    loaded_engine(())
    assert unused_feature_names() == ()


def test_unused_feature_names_swallows_a_broken_bundle(monkeypatch):
    class _Broken:
        @property
        def bundle(self):
            raise RuntimeError("bundle is unreadable")

    monkeypatch.setattr(engine_module, "_ENGINE", _Broken())
    assert unused_feature_names() == ()


# ------------------------------------------------------------- the CLI


def _render(result, width: int = 200) -> str:
    console = Console(file=io.StringIO(), width=width, no_color=True, legacy_windows=False)
    render_result(result, console, show_features=True)
    return console.file.getvalue()


def test_the_cli_shows_the_real_value_and_marks_it_unused(loaded_engine):
    loaded_engine()
    result = fake_scan_result(
        features={**fake_scan_result().features, "image_base": REAL_IMAGE_BASE}
    )
    output = _render(result)

    assert "5368709120" in output  # the real value is still there
    assert "Used by model" in output
    assert "no — constant in training" in output
    assert "did not affect the verdict" in output


def test_the_cli_marks_every_constant_feature_and_nothing_else(loaded_engine):
    loaded_engine()
    output = _render(fake_scan_result())
    lines = output.splitlines()
    marked = [line for line in lines if "no — constant in training" in line]
    assert len(marked) == len(CONSTANT_FEATURES)
    for name in CONSTANT_FEATURES:
        assert any(name in line for line in marked), name
    # every other feature is present and reported as used
    assert sum(1 for line in lines if line.rstrip().endswith("yes")) == len(FEATURE_NAMES) - len(
        CONSTANT_FEATURES
    )


def test_the_cli_omits_the_footnote_when_nothing_is_unused(loaded_engine):
    loaded_engine(())
    output = _render(fake_scan_result())
    assert "Used by model" in output
    assert "no — constant in training" not in output
    assert "did not affect the verdict" not in output


def test_the_cli_renders_without_a_loaded_bundle(monkeypatch):
    monkeypatch.setattr(engine_module, "_ENGINE", None)
    output = _render(fake_scan_result())
    assert "Extracted features" in output
    assert "no — constant in training" not in output


def test_the_cli_still_hides_the_feature_table_unless_asked(loaded_engine):
    loaded_engine()
    console = Console(file=io.StringIO(), width=200, no_color=True, legacy_windows=False)
    render_result(fake_scan_result(), console, show_features=False)
    assert "Extracted features" not in console.file.getvalue()
