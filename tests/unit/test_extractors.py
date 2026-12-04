from pathlib import Path

import pytest

from voxa.core.exceptions import CorruptPEFile, NotAPEFile
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.validator import validate_pe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pe"


@pytest.fixture(params=["minimal_exe.exe", "minimal_dll.dll", "minimal_pe32plus.exe"])
def fixture_path(request) -> Path:
    return FIXTURES / request.param


def test_extract_features_returns_all_23_in_order(fixture_path: Path):
    fv = extract_features(fixture_path)
    assert tuple(fv.values.keys()) == FEATURE_NAMES
    assert len(fv.as_array()) == 23


def test_extraction_is_deterministic(fixture_path: Path):
    fv1 = extract_features(fixture_path)
    fv2 = extract_features(fixture_path)
    assert fv1.values == fv2.values
    assert fv1.sha256 == fv2.sha256


def test_zero_imports_exports_resources_are_real_zeros(fixture_path: Path):
    fv = extract_features(fixture_path)
    assert fv.values["imported_dll_count"] == 0.0
    assert fv.values["imported_function_count"] == 0.0
    assert fv.values["exported_function_count"] == 0.0
    assert fv.values["suspicious_api_import_count"] == 0.0
    assert fv.values["resource_count"] == 0.0
    assert fv.values["signature_present"] == 0.0


def test_minimal_exe_header_fields():
    fv = extract_features(FIXTURES / "minimal_exe.exe")
    assert fv.values["machine"] == 0x14C
    assert fv.values["number_of_sections"] == 1
    assert fv.values["size_of_optional_header"] == 224
    assert fv.values["image_base"] == 0x400000
    assert fv.values["address_of_entry_point"] == 0x1000


def test_minimal_dll_has_dll_characteristic_flag_set():
    fv = extract_features(FIXTURES / "minimal_dll.dll")
    IMAGE_FILE_DLL = 0x2000
    assert int(fv.values["characteristics"]) & IMAGE_FILE_DLL


def test_minimal_pe32plus_has_64bit_fields():
    fv = extract_features(FIXTURES / "minimal_pe32plus.exe")
    assert fv.values["machine"] == 0x8664
    assert fv.values["size_of_optional_header"] == 240
    assert fv.values["image_base"] == 0x140000000


def test_dll_high_entropy_section_exceeds_low_entropy_section():
    # minimal_dll.dll has a low-entropy .text (mostly zero-padded code) and a
    # near-random .rdata -- mean must sit strictly between the two, and max must
    # equal the high-entropy section, not the mean.
    fv = extract_features(FIXTURES / "minimal_dll.dll")
    assert fv.values["mean_section_entropy"] < fv.values["max_section_entropy"]
    assert fv.values["max_section_entropy"] > 7.0


def test_validate_pe_returns_matching_sha256(fixture_path: Path):
    expected_hash = validate_pe(fixture_path)
    fv = extract_features(fixture_path)
    assert fv.sha256 == expected_hash


def test_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.exe"
    empty.write_bytes(b"")
    with pytest.raises(NotAPEFile):
        extract_features(empty)


def test_rejects_missing_mz_magic(tmp_path):
    not_pe = tmp_path / "not_pe.exe"
    not_pe.write_bytes(b"this is not a PE file, just plain text padding" * 4)
    with pytest.raises(NotAPEFile):
        extract_features(not_pe)


def test_rejects_truncated_pe(tmp_path):
    real = (FIXTURES / "minimal_exe.exe").read_bytes()
    truncated = tmp_path / "truncated.exe"
    truncated.write_bytes(real[:100])
    with pytest.raises((NotAPEFile, CorruptPEFile)):
        extract_features(truncated)
