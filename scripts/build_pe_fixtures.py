"""Builds the tiny, self-authored PE fixtures committed under tests/fixtures/pe/.
Roadmap Chunk 2.1: "three committed tiny fixture PEs (benign, self-compiled, safe
to store in the repo)".

These are hand-assembled at the byte level (DOS header, COFF header, optional
header, section headers, section data) rather than compiled from source, so that
"self-compiled" here means "self-authored, deterministic, reproducible from this
script" -- no toolchain dependency, no ambiguity about what bytes ended up where,
and every field's value is a choice this script makes explicitly. Re-run this
script to regenerate the fixtures byte-identically.

Not part of the voxa package; a one-time authoring tool, run manually.
"""

from __future__ import annotations

import struct
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pe"

IMAGE_FILE_EXECUTABLE_IMAGE = 0x0002
IMAGE_FILE_32BIT_MACHINE = 0x0100
IMAGE_FILE_DLL = 0x2000
IMAGE_FILE_MACHINE_I386 = 0x14C
IMAGE_FILE_MACHINE_AMD64 = 0x8664

IMAGE_SCN_CNT_CODE = 0x00000020
IMAGE_SCN_CNT_INITIALIZED_DATA = 0x00000040
IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_READ = 0x40000000
IMAGE_SCN_MEM_WRITE = 0x80000000

SECTION_ALIGNMENT = 0x1000
FILE_ALIGNMENT = 0x200

# A tiny, valid x86 stub: push a return code, call ExitProcess-less RET so the file
# stays free of any import table. This is not meant to be run (VOXA never executes
# analyzed files); it exists purely to give the .text section real, low-entropy
# machine-code-shaped bytes instead of an arbitrary filler pattern.
CODE_BYTES = bytes([0x55, 0x89, 0xE5, 0x5D, 0xC3]) + b"\x90" * 11  # push ebp; mov; pop; ret; nops


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _pad(data: bytes, size: int) -> bytes:
    assert len(data) <= size
    return data + b"\x00" * (size - len(data))


def section_virtual_address(sections: list[tuple[str, bytes, int]], index: int) -> int:
    """The virtual address `build_pe` will assign to `sections[index]`.

    Exposed because a section that *contains RVAs pointing at itself* -- an import
    table, for example -- has to be assembled before it is handed to `build_pe`, and
    therefore has to know where it will land. The rule is simple and deliberately
    duplicated here rather than inferred: the first section starts one page in, and each
    subsequent one follows at the next section alignment boundary.
    """
    va = SECTION_ALIGNMENT
    for _name, data, _characteristics in sections[:index]:
        va += _align(len(data), SECTION_ALIGNMENT)
    return va


def build_pe(
    *,
    is_pe32_plus: bool,
    is_dll: bool,
    sections: list[tuple[str, bytes, int]],
    data_directories: bytes | None = None,
    timestamp: int = 0,
    major_linker_version: int = 14,
    subsystem: int | None = None,
    extra_characteristics: int = 0,
) -> bytes:
    """`sections` is a list of (name, raw_data, characteristics).

    `data_directories` overrides the 128-byte directory array. The default of all
    zeroes (no imports, no exports, no certificate) is what the three committed
    fixtures use, so leaving it alone keeps them byte-identical.

    `timestamp`, `major_linker_version`, `subsystem` and `extra_characteristics`
    override COFF/optional-header fields that were previously fixed. **Every default
    is the value this function already emitted**, so the committed fixtures stay
    byte-identical and their recorded hashes keep passing -- the overrides exist so a
    caller can place a file somewhere specific in the feature space without each
    caller patching header bytes at hand-computed offsets.

    `extra_characteristics` is OR-ed into the COFF characteristics rather than
    replacing them: the executable/DLL/32-bit bits are derived from the other
    arguments and must stay consistent with them.
    """
    subsystem_value = 3 if subsystem is None else subsystem
    machine = IMAGE_FILE_MACHINE_AMD64 if is_pe32_plus else IMAGE_FILE_MACHINE_I386
    size_of_optional_header = 240 if is_pe32_plus else 224
    magic = 0x20B if is_pe32_plus else 0x10B

    num_sections = len(sections)
    dos_header_size = 64
    pe_sig_size = 4
    file_header_size = 20
    section_header_size = 40

    headers_size = (
        dos_header_size
        + pe_sig_size
        + file_header_size
        + size_of_optional_header
        + section_header_size * num_sections
    )
    size_of_headers = _align(headers_size, FILE_ALIGNMENT)

    # Assign virtual addresses (one page apart, generously) and file offsets
    # (file-aligned) for each section.
    section_layout = []
    va = SECTION_ALIGNMENT
    file_offset = size_of_headers
    for name, data, characteristics in sections:
        virtual_size = len(data)
        raw_size = _align(len(data), FILE_ALIGNMENT)
        section_layout.append(
            {
                "name": name,
                "data": data,
                "characteristics": characteristics,
                "virtual_address": va,
                "virtual_size": virtual_size,
                "pointer_to_raw_data": file_offset,
                "size_of_raw_data": raw_size,
            }
        )
        va += _align(virtual_size, SECTION_ALIGNMENT)
        file_offset += raw_size

    size_of_image = _align(va, SECTION_ALIGNMENT)

    # --- DOS header: minimal, e_lfanew points immediately after these 64 bytes. ---
    e_lfanew = dos_header_size
    dos_header = bytearray(64)
    dos_header[0:2] = b"MZ"
    struct.pack_into("<I", dos_header, 60, e_lfanew)

    # --- PE signature + COFF file header ---
    pe_signature = b"PE\x00\x00"
    characteristics = IMAGE_FILE_EXECUTABLE_IMAGE
    if not is_pe32_plus:
        characteristics |= IMAGE_FILE_32BIT_MACHINE
    if is_dll:
        characteristics |= IMAGE_FILE_DLL
    characteristics |= extra_characteristics

    file_header = struct.pack(
        "<HHIIIHH",
        machine,
        num_sections,
        timestamp,  # default 0: byte-identical, reproducible fixtures
        0,  # PointerToSymbolTable
        0,  # NumberOfSymbols
        size_of_optional_header,
        characteristics,
    )

    # --- Optional header ---
    entry_point = section_layout[0]["virtual_address"]  # entry = start of first section
    size_of_code = sum(
        s["size_of_raw_data"] for s in section_layout if s["characteristics"] & IMAGE_SCN_CNT_CODE
    )
    size_of_init_data = sum(
        s["size_of_raw_data"]
        for s in section_layout
        if s["characteristics"] & IMAGE_SCN_CNT_INITIALIZED_DATA
    )
    base_of_code = section_layout[0]["virtual_address"]

    if is_pe32_plus:
        image_base = 0x140000000
        optional_header = struct.pack(
            "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
            magic,
            major_linker_version,
            0,  # Major/MinorLinkerVersion
            size_of_code,
            size_of_init_data,
            0,  # SizeOfUninitializedData
            entry_point,
            base_of_code,
            image_base,
            SECTION_ALIGNMENT,
            FILE_ALIGNMENT,
            6,
            0,  # Major/MinorOperatingSystemVersion
            0,
            0,  # Major/MinorImageVersion
            6,
            0,  # Major/MinorSubsystemVersion
            0,  # Win32VersionValue
            size_of_image,
            size_of_headers,
            0,  # CheckSum
            subsystem_value,  # default 3 = IMAGE_SUBSYSTEM_WINDOWS_CUI
            0,  # DllCharacteristics
            0x100000,
            0x1000,  # SizeOfStackReserve/Commit
            0x100000,
            0x1000,  # SizeOfHeapReserve/Commit
            0,  # LoaderFlags
            16,  # NumberOfRvaAndSizes
        )
    else:
        image_base = 0x400000
        base_of_data = section_layout[1]["virtual_address"] if len(section_layout) > 1 else 0
        optional_header = struct.pack(
            "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII",
            magic,
            major_linker_version,
            0,
            size_of_code,
            size_of_init_data,
            0,
            entry_point,
            base_of_code,
            base_of_data,
            image_base,
            SECTION_ALIGNMENT,
            FILE_ALIGNMENT,
            6,
            0,
            0,
            0,
            6,
            0,
            0,
            size_of_image,
            size_of_headers,
            0,  # CheckSum
            subsystem_value,  # default 3 = IMAGE_SUBSYSTEM_WINDOWS_CUI
            0,  # DllCharacteristics
            0x100000,
            0x1000,
            0x100000,
            0x1000,
            0,
            16,
        )

    if data_directories is None:
        # All 16 directories empty (no imports/exports/etc.).
        data_directories = b"\x00" * (8 * 16)
    assert len(data_directories) == 8 * 16, "the directory array is 16 entries of 8 bytes"

    # --- Section headers ---
    section_headers = bytearray()
    for s in section_layout:
        name_bytes = s["name"].encode("ascii")[:8].ljust(8, b"\x00")
        section_headers += struct.pack(
            "<8sIIIIIIHHI",
            name_bytes,
            s["virtual_size"],
            s["virtual_address"],
            s["size_of_raw_data"],
            s["pointer_to_raw_data"],
            0,  # PointerToRelocations
            0,  # PointerToLinenumbers
            0,  # NumberOfRelocations
            0,  # NumberOfLinenumbers
            s["characteristics"],
        )

    header_blob = bytes(dos_header) + pe_signature + file_header + optional_header
    header_blob += data_directories
    header_blob += bytes(section_headers)
    header_blob = _pad(header_blob, size_of_headers)

    body = bytearray()
    for s in section_layout:
        body += _pad(s["data"], s["size_of_raw_data"])

    return bytes(header_blob) + bytes(body)


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Minimal PE32 EXE, one code section, zero imports/exports/resources --
    #    the baseline "everything absent is a real zero" case.
    minimal_exe = build_pe(
        is_pe32_plus=False,
        is_dll=False,
        sections=[
            (".text", CODE_BYTES, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ),
        ],
    )
    (FIXTURES_DIR / "minimal_exe.exe").write_bytes(minimal_exe)

    # 2. Minimal PE32 DLL, two sections: low-entropy code + a deliberately
    #    high-entropy (near-random) data section, so mean/max section entropy
    #    are genuinely different and non-trivial to compute by accident.
    import random

    rng = random.Random(0)  # fixed seed -> byte-identical fixture on every rebuild
    high_entropy_data = bytes(rng.randrange(256) for _ in range(512))
    minimal_dll = build_pe(
        is_pe32_plus=False,
        is_dll=True,
        sections=[
            (".text", CODE_BYTES, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ),
            (
                ".rdata",
                high_entropy_data,
                IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
            ),
        ],
    )
    (FIXTURES_DIR / "minimal_dll.dll").write_bytes(minimal_dll)

    # 3. Minimal PE32+ (64-bit) EXE -- exercises the wider optional-header layout.
    minimal_pe32plus = build_pe(
        is_pe32_plus=True,
        is_dll=False,
        sections=[
            (".text", CODE_BYTES, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ),
        ],
    )
    (FIXTURES_DIR / "minimal_pe32plus.exe").write_bytes(minimal_pe32plus)

    print(f"Wrote 3 fixtures to {FIXTURES_DIR}")


if __name__ == "__main__":
    main()
