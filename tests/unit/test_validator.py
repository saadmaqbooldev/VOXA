import hashlib
import time
from pathlib import Path

import pytest

from voxa.core.exceptions import ExtractionTimeout, NotAPEFile, UnsupportedPEFile, VoxaFileError
from voxa.core.features import extract_features
from voxa.core.validator import (
    MAX_FILE_SIZE_BYTES,
    compute_sha256,
    run_with_timeout,
    validate_pe,
)

PE_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pe"
MALFORMED_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "malformed"


def test_compute_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "sample.exe"
    content = b"some arbitrary bytes" * 100
    path.write_bytes(content)
    assert compute_sha256(path) == hashlib.sha256(content).hexdigest()


def test_validate_pe_accepts_real_fixture():
    file_hash = validate_pe(PE_FIXTURES / "minimal_exe.exe")
    assert len(file_hash) == 64
    assert file_hash == compute_sha256(PE_FIXTURES / "minimal_exe.exe")


def test_validate_pe_rejects_missing_file(tmp_path):
    with pytest.raises(NotAPEFile):
        validate_pe(tmp_path / "does_not_exist.exe")


def test_validate_pe_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.exe"
    path.write_bytes(b"")
    with pytest.raises(NotAPEFile):
        validate_pe(path)


def test_validate_pe_rejects_wrong_extension(tmp_path):
    real_bytes = (PE_FIXTURES / "minimal_exe.exe").read_bytes()
    path = tmp_path / "not_accepted.txt"
    path.write_bytes(real_bytes)
    with pytest.raises(UnsupportedPEFile):
        validate_pe(path)


def test_validate_pe_rejects_oversized_file(tmp_path):
    # A sparse file: seek past the cap and write one byte, so this test doesn't
    # actually allocate 100 MB on disk just to exercise the size check.
    path = tmp_path / "huge.exe"
    with open(path, "wb") as f:
        f.seek(MAX_FILE_SIZE_BYTES + 1)
        f.write(b"\x00")
    with pytest.raises(UnsupportedPEFile):
        validate_pe(path)


def test_validate_pe_rejects_missing_mz_magic(tmp_path):
    path = tmp_path / "no_magic.exe"
    path.write_bytes(b"XX" + b"\x00" * 100)
    with pytest.raises(NotAPEFile):
        validate_pe(path)


def test_run_with_timeout_returns_normal_result():
    result = run_with_timeout(lambda x: x * 2, 21, timeout=5)
    assert result == 42


def test_run_with_timeout_raises_on_slow_function():
    def _slow(seconds):
        time.sleep(seconds)
        return "done"

    with pytest.raises(ExtractionTimeout):
        run_with_timeout(_slow, 2, timeout=0.1)


# --- Hostile fixture suite: roadmap Chunk 2.2 validation criterion -- zero
# uncaught exceptions, zero hangs, across every fixture in tests/fixtures/malformed/.

HOSTILE_FIXTURES = sorted(MALFORMED_FIXTURES.glob("*.exe"))


@pytest.mark.parametrize("path", HOSTILE_FIXTURES, ids=lambda p: p.name)
def test_hostile_fixture_never_raises_unexpected_exception(path: Path):
    """Every fixture must either extract successfully or raise a typed
    VoxaFileError -- never a raw pefile/struct/OS exception, and never hang
    (enforced implicitly: pytest itself times out this whole run if one does)."""
    try:
        extract_features(path, timeout=5)
    except VoxaFileError:
        pass  # any typed failure is an acceptable, safe outcome


def test_zero_byte_file_is_rejected():
    with pytest.raises(NotAPEFile):
        extract_features(MALFORMED_FIXTURES / "zero_byte.exe")


def test_text_renamed_as_exe_is_rejected():
    with pytest.raises(NotAPEFile):
        extract_features(MALFORMED_FIXTURES / "text_renamed.exe")


def test_truncated_dos_header_is_rejected():
    with pytest.raises(NotAPEFile):
        extract_features(MALFORMED_FIXTURES / "truncated_dos_header_only.exe")


def test_zero_sections_pe_extracts_with_entropy_sentinel():
    # A structurally valid PE that declares zero sections is not an error -- it's
    # the documented ENTROPY_SENTINEL path in docs/feature_spec.md.
    fv = extract_features(MALFORMED_FIXTURES / "zero_sections.exe")
    assert fv.values["number_of_sections"] == 0.0
    assert fv.values["mean_section_entropy"] == -1.0
    assert fv.values["max_section_entropy"] == -1.0


def test_huge_declared_section_count_does_not_hang_or_crash():
    # pefile stops at the first section it can actually read off disk and warns
    # about the rest; VOXA must not crash or hang chasing a header field that
    # lies about how many section headers actually follow it.
    fv = extract_features(MALFORMED_FIXTURES / "huge_declared_section_count.exe")
    assert fv.values["number_of_sections"] == 65535.0  # the (false) declared value
    assert fv.values["mean_section_entropy"] != -1.0  # but real section data was read


def test_dotnet_like_stub_extracts_without_crashing_on_clr_directory():
    fv = extract_features(MALFORMED_FIXTURES / "dotnet_like_stub.exe")
    assert fv.values["number_of_sections"] == 1.0
