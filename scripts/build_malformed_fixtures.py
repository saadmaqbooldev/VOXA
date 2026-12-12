"""Builds the hostile fixture set committed under tests/fixtures/malformed/.
Roadmap Chunk 2.2, task 4.

Each fixture targets one specific way a file handed to VOXA can be broken, corrupt,
or adversarially shaped, without ever being a live malware sample -- every byte here
is either empty, plain text, or a deliberately mangled copy of the benign fixtures
already built by scripts/build_pe_fixtures.py. Re-run this script (after
build_pe_fixtures.py) to regenerate the set byte-identically.
"""

from __future__ import annotations

import struct
from pathlib import Path

PE_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pe"
MALFORMED_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "malformed"

# Offsets into a minimal_exe.exe-shaped file (see build_pe_fixtures.py's layout):
# DOS header ends at 64, PE signature is 4 bytes, then IMAGE_FILE_HEADER starts.
_PE_SIG_OFFSET = 64
_FILE_HEADER_OFFSET = _PE_SIG_OFFSET + 4
_NUMBER_OF_SECTIONS_OFFSET = _FILE_HEADER_OFFSET + 2  # Machine(H) precedes it
_OPTIONAL_HEADER_OFFSET = _FILE_HEADER_OFFSET + 20
# Data directories sit at the end of the optional header's fixed part.
_PE32_OPTIONAL_FIXED_SIZE = 96
_DATA_DIRECTORY_OFFSET = _OPTIONAL_HEADER_OFFSET + _PE32_OPTIONAL_FIXED_SIZE
_CLR_RUNTIME_HEADER_INDEX = 14  # IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR


def build_zero_byte_file() -> bytes:
    return b""


def build_text_renamed_as_exe() -> bytes:
    return b"This is a plain text file with an .exe extension, not a PE binary.\n" * 5


def build_truncated_pe(source: bytes, cut_at: int) -> bytes:
    return source[:cut_at]


def build_huge_declared_section_count(source: bytearray) -> bytes:
    patched = bytearray(source)
    struct.pack_into("<H", patched, _NUMBER_OF_SECTIONS_OFFSET, 0xFFFF)
    return bytes(patched)


def build_zero_sections_pe(source: bytearray) -> bytes:
    # Claiming zero sections while the header otherwise looks like a normal,
    # well-formed PE -- pefile parses this without error, so this exercises the
    # extractor's own "zero sections" path (entropy sentinel), not a parser crash.
    patched = bytearray(source)
    struct.pack_into("<H", patched, _NUMBER_OF_SECTIONS_OFFSET, 0)
    return bytes(patched)


def build_dotnet_like_stub(source: bytearray) -> bytes:
    # Sets the CLR_RUNTIME_HEADER (COM descriptor) data directory to a non-zero
    # RVA/size, the structural marker pefile and real tools use to flag a PE as a
    # .NET assembly -- without needing genuine CLR metadata behind it, since the
    # extractor never reads that directory's contents, only structural fields.
    patched = bytearray(source)
    entry_offset = _DATA_DIRECTORY_OFFSET + _CLR_RUNTIME_HEADER_INDEX * 8
    struct.pack_into("<II", patched, entry_offset, 0x2000, 0x48)  # arbitrary RVA, size
    return bytes(patched)


def main() -> None:
    MALFORMED_DIR.mkdir(parents=True, exist_ok=True)
    minimal_exe = (PE_FIXTURES_DIR / "minimal_exe.exe").read_bytes()

    fixtures = {
        "zero_byte.exe": build_zero_byte_file(),
        "text_renamed.exe": build_text_renamed_as_exe(),
        "truncated_mid_header.exe": build_truncated_pe(minimal_exe, 100),
        "truncated_dos_header_only.exe": build_truncated_pe(minimal_exe, 40),
        "huge_declared_section_count.exe": build_huge_declared_section_count(minimal_exe),
        "zero_sections.exe": build_zero_sections_pe(minimal_exe),
        "dotnet_like_stub.exe": build_dotnet_like_stub(minimal_exe),
    }

    for name, data in fixtures.items():
        (MALFORMED_DIR / name).write_bytes(data)

    print(f"Wrote {len(fixtures)} hostile fixtures to {MALFORMED_DIR}")


if __name__ == "__main__":
    main()
