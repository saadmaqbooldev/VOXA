"""Tests for the positive-control fixture (`scripts/build_positive_control_fixture.py`).

A positive control is only useful if it is known to move the instrument. These tests
assert that the committed file still parses, still carries its import table, and still
sits in the feature region it was built to sit in -- so that a future change to the
extractor or the keyword list cannot silently turn it back into just another benign
fixture while the suite stays green.

The file itself is inert: entry point is a single `RET`, nothing calls any import, and
VOXA never executes an analysed file.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from voxa.core.features import extract_features
from voxa.core.features.api_groups import is_suspicious

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_positive_control_fixture import (  # noqa: E402
    HIGH_ENTROPY_BYTES,
    IMPORTS,
    build,
    deterministic_high_entropy,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pe" / "positive_control.exe"
BENIGN = Path(__file__).resolve().parents[1] / "fixtures" / "pe" / "minimal_pe32plus.exe"


@pytest.fixture(scope="module")
def features() -> dict:
    return extract_features(FIXTURE).values


@pytest.fixture(scope="module")
def benign_features() -> dict:
    return extract_features(BENIGN).values


# --------------------------------------------------------------- reproducibility


def test_the_committed_file_matches_what_the_script_builds():
    """If this fails, the script and the committed bytes have diverged and the fixture
    is no longer reproducible from the repository."""
    assert FIXTURE.read_bytes() == build()


def test_the_high_entropy_filler_is_deterministic_across_interpreters():
    """Chained SHA-256 rather than `random`, whose byte output has changed between
    Python versions before. A fixture whose entropy depends on the interpreter is not a
    fixture."""
    first = deterministic_high_entropy(1024)
    second = deterministic_high_entropy(1024)
    assert first == second
    assert len(first) == 1024
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


# ------------------------------------------------------------------- it is inert


def test_the_code_section_is_nothing_but_ret():
    """The whole safety argument in one assertion: there is no payload to run.

    The resize made `.text` 74,752 bytes instead of 1, so the claim is no longer "one
    instruction" but "one instruction, repeated" -- which is the same safety property
    stated over a larger section.
    """
    from build_positive_control_fixture import TEXT_BYTES

    data = FIXTURE.read_bytes()
    assert b"\xc3" * 1024 in data
    assert len(data) % 512 == 0, "file-aligned, with nothing appended after the sections"
    assert TEXT_BYTES == 74_752


def test_no_import_is_reachable_from_the_entry_point():
    """A table of names, not a call site. The import thunks are data in `.rdata`, and
    every byte of the code section is `RET`, so nothing can call any of them."""
    from build_positive_control_fixture import TEXT_STUB

    assert set(TEXT_STUB) == {0xC3}, "every byte is RET; there is no other instruction"
    assert len(TEXT_STUB) == 74_752


# --------------------------------------------------------- the import table parses


def test_pefile_reads_every_dll_and_function():
    import pefile

    pe = pefile.PE(str(FIXTURE))
    entries = pe.DIRECTORY_ENTRY_IMPORT
    assert [entry.dll.decode() for entry in entries] == [dll for dll, _ in IMPORTS]
    assert sum(len(entry.imports) for entry in entries) == sum(len(f) for _, f in IMPORTS)


def test_the_extractor_counts_the_imports(features):
    assert features["imported_dll_count"] == float(len(IMPORTS))
    assert features["imported_function_count"] == float(sum(len(f) for _, f in IMPORTS))


def test_the_committed_benign_fixtures_have_no_imports_at_all(benign_features):
    """Why this fixture had to exist: the three original fixtures cannot exercise the
    import path, because they have no import directory."""
    assert benign_features["imported_dll_count"] == 0.0
    assert benign_features["imported_function_count"] == 0.0


# ------------------------------------------------------- it sits where it should


def test_entropy_reaches_the_packed_payload_region(features, benign_features):
    assert features["max_section_entropy"] > 7.9
    assert benign_features["max_section_entropy"] < 1.0


def test_the_high_entropy_section_is_large_enough_to_converge():
    """48 KiB of uniform bytes measures within a hundredth of a bit of 8.0; a few
    hundred would not, and the fixture's entropy figure would be noise."""
    assert HIGH_ENTROPY_BYTES >= 32 * 1024


def test_suspicious_api_count_is_the_number_of_matching_imports(features):
    """Asserted against the keyword list rather than a hard-coded 15, so that extending
    `api_groups.py` updates this test's expectation instead of breaking it."""
    expected = sum(1 for _dll, functions in IMPORTS for f in functions if is_suspicious(f))
    assert features["suspicious_api_import_count"] == float(expected)
    assert expected >= 12, "the fixture must stay well inside the suspicious region"


def test_it_is_unsigned_and_has_no_resources(features):
    assert features["signature_present"] == 0.0
    assert features["resource_count"] == 0.0


def test_its_size_features_match_the_training_population(features):
    """Changed after `bundle_v2` scored the 512-byte version *below* `notepad.exe`.

    The original intent -- "deliberately not extreme, so any score is attributable to the
    imports and the entropy" -- turned out to be the opposite of what the model does:
    TreeSHAP put `size_of_code` at -3.10 against the +1.34 from entropy, so an
    unrealistic size dominated everything the fixture was built to exercise. Realistic
    size is what lets the behavioural features matter at all.
    """
    assert features["size_of_code"] == 74_752.0, "the population median, exactly"
    assert features["number_of_sections"] == 3.0
    assert features["size_of_image"] < 1_000_000


def test_the_resize_left_the_behavioural_features_untouched(features):
    """The honesty boundary of the resize, made checkable: only size changed."""
    assert features["max_section_entropy"] > 7.9
    assert features["imported_dll_count"] == 3.0
    assert features["imported_function_count"] == 21.0
    assert features["signature_present"] == 0.0


def test_every_frozen_feature_has_a_real_value(features):
    """No NaN. ADR 0004's four unreconstructable features are an EMBER artefact, not a
    property of real extraction, and this file proves the distinction on real bytes."""
    from voxa.core.features.spec import FEATURE_NAMES

    missing = [name for name in FEATURE_NAMES if features.get(name) is None]
    assert missing == []
