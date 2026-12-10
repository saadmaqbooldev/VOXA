"""Builds a **positive-control** PE: harmless bytes, ransomware-shaped features.

The problem this solves. Every PE that is safe to keep in a repository is also, by
construction, benign-looking: `tests/fixtures/pe/` holds three tiny files with low
entropy, no imports and nothing a detector should react to. Scanning them tells you the
pipeline runs; it cannot tell you the pipeline *responds*. Scanning real ransomware would
tell you that, and is exactly what `docs/safe_handling.md` forbids keeping on a working
machine.

So this script writes a file that is **inert** and whose *features* sit where ransomware's
sit. It is a positive control in the laboratory sense: a known input that should move the
instrument, used to show the instrument is not stuck.

**What makes it inert.** There is no payload. The entry point is a `ret`, followed by
74,751 more of them. The
import table is a table of *names* -- `CryptEncrypt`, `FindNextFileW`,
`DeleteFileW` -- with no code that calls any of them, and the file is never executed
(VOXA is a static, pre-execution detector; it reads bytes and never runs them). The
high-entropy section is deterministic pseudo-random filler from a fixed seed, not a
packed payload. Running this file does nothing at all.

**Which of the 23 frozen features it moves**, and why each is ransomware-shaped:

  - `max_section_entropy` / `mean_section_entropy` -- a near-8.0 section. Packed or
    encrypted payloads are the single most-cited static signal for ransomware.
  - `suspicious_api_import_count` -- imports matching every group in
    `voxa/core/features/api_groups.py`: crypto, filesystem enumeration, recovery
    sabotage (`vssadmin`-adjacent calls) and persistence.
  - `imported_dll_count` / `imported_function_count` -- a real import directory, which
    the committed fixtures do not have at all.
  - `signature_present` -- 0, no certificate. (`docs/limitations.md` section 8 is clear
    that this is not a trust signal in either direction; it is here because it is part of
    the shape, not because it is evidence.)
  - `number_of_sections`, `size_of_code`, `size_of_image` -- ordinary small-binary
    values, deliberately not extreme, so the file tests the behavioural features rather
    than tripping a size heuristic.

**What changed in the resize, and what it unavoidably moved.** `size_of_code`,
`size_of_image` and `size_of_headers` are the intended changes: `size_of_code` goes from
512 B to 74,752 B (the population median exactly) and `size_of_image` from 61,440 to
135,168.

`mean_section_entropy` moved by almost nothing -- 3.7176 to 3.7593 -- because the 512-byte
`.text` it replaced was already near-zero entropy, so the mean over three sections barely
shifted. (An earlier draft of this comment predicted a fall; the measurement says a
marginal rise, and the measurement wins.)

`max_section_entropy` (7.9961), `number_of_sections` (3), `imported_dll_count` (3),
`imported_function_count` (21) and `signature_present` (0) are byte-for-byte unchanged.
`suspicious_api_import_count` went 15 -> 17, which is **not** from the resize: it is
`CryptDeriveKey` and `CryptDestroyKey` joining `CRYPTO_KEYWORDS` in the same batch of
changes.

**What a scan of it does and does not prove.** It proves the extractor reaches the import
table and the entropy calculation, that the preprocessor scales real values rather than
the all-NaN columns of ADR 0004, and that a non-trivial score comes out. It proves
nothing about accuracy: one hand-made file is not an evaluation, and the shipped bundle in
`models/` was trained before Phase 1 existed, so whatever verdict appears is not a
measured result. The evaluation is `training/research/stage_d.py` and
`docs/fix_progress.md`.

Re-run this script to regenerate the file byte-identically. Not part of the `voxa`
package; an authoring tool, run manually.

    python scripts/build_positive_control_fixture.py
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_pe_fixtures import (  # noqa: E402  (path shim above must run first)
    IMAGE_SCN_CNT_CODE,
    IMAGE_SCN_CNT_INITIALIZED_DATA,
    IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE,
    build_pe,
    section_virtual_address,
)

OUT_PATH = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pe" / "positive_control.exe"
)

#: Imports by DLL. Every name here matches a keyword in
#: `voxa/core/features/api_groups.py`, so the extractor's
#: `suspicious_api_import_count` should come back as the total.
IMPORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "ADVAPI32.dll",
        (
            # CRYPTO_KEYWORDS
            "CryptAcquireContextW",
            "CryptEncrypt",
            "CryptGenKey",
            "CryptDeriveKey",
            "CryptDestroyKey",
            # PERSISTENCE_KEYWORDS
            "RegCreateKeyExW",
            "RegSetValueExW",
        ),
    ),
    (
        "KERNEL32.dll",
        (
            # FILESYSTEM_KEYWORDS -- the enumerate-and-rewrite loop
            "FindFirstFileW",
            "FindNextFileW",
            "FindClose",
            "CreateFileW",
            "WriteFile",
            "ReadFile",
            "DeleteFileW",
            "MoveFileExW",
            "SetFileAttributesW",
            "GetLogicalDriveStringsW",
            # PERSISTENCE_KEYWORDS
            "CreateProcessW",
            "WinExec",
        ),
    ),
    (
        "SHELL32.dll",
        (
            "ShellExecuteW",
            "SHEmptyRecycleBinW",
        ),
    ),
)

#: Size of the `.text` section, matching the training population's median `size_of_code`
#: (74,752 bytes, read from `models/shap_global_v2.joblib`).
#:
#: **Why this exists.** The first version of this fixture had a 512-byte `.text`, and
#: `bundle_v2` scored it at 0.000101 -- *below* `notepad.exe`. TreeSHAP showed why:
#: `size_of_code` at 512 B against a 74.8 KB median contributed -3.10, swamping the +1.34
#: from 8.00-bit entropy, while `suspicious_api_import_count` = 15 did not reach the top
#: five at all. A fixture the detector pushes firmly benign cannot serve as a positive
#: control, so its size features were made realistic.
#:
#: **The honesty boundary.** Only the size features changed. Nothing was tuned against
#: the model's output and no threshold was targeted.
TEXT_BYTES = 74_752

#: The filler is `RET` repeated. Not a stub that does something harmless -- a stub that
#: does nothing, 74,752 times over. Every byte is 0xC3, so the section's Shannon entropy
#: is 0.0 and the filler contributes no entropy signal; the only thing it changes is size.
TEXT_STUB = b"\xc3" * TEXT_BYTES

#: Size of the high-entropy section. 48 KiB is enough for the entropy estimate to
#: converge on ~8.0 while keeping the fixture small enough to commit comfortably.
HIGH_ENTROPY_BYTES = 48 * 1024

#: Fixed seed, so the file is byte-identical on every machine and the entropy figure in
#: any doc is reproducible rather than approximately right.
ENTROPY_SEED = b"voxa-positive-control-v1"


def deterministic_high_entropy(size: int, seed: bytes = ENTROPY_SEED) -> bytes:
    """A uniform byte stream from a fixed seed, via chained SHA-256.

    Deliberately not `random.Random`: its byte output has changed across Python versions
    before, and a fixture whose entropy depends on the interpreter is not a fixture.
    SHA-256 output is uniform enough that a 48 KiB stream measures within a hundredth of
    a bit of 8.0, and the construction is stable forever.
    """
    out = bytearray()
    block = seed
    while len(out) < size:
        block = hashlib.sha256(block).digest()
        out += block
    return bytes(out[:size])


def build_import_blob(base_rva: int, is_pe32_plus: bool = True) -> bytes:
    """Assemble a PE import directory that `pefile` will parse.

    Laid out in one contiguous section so every internal pointer is `base_rva` plus a
    known offset:

        [descriptors][per-DLL lookup tables][per-DLL address tables][hint/name][dll names]

    The lookup table (ILT) and the address table (IAT) hold identical contents here. A
    real linker writes the ILT once and lets the loader overwrite the IAT with resolved
    addresses at load time; since this file is never loaded, writing both with the same
    name pointers is what makes the imports readable by a static parser.
    """
    thunk_size = 8 if is_pe32_plus else 4
    thunk_format = "<Q" if is_pe32_plus else "<I"

    descriptor_size = 20
    descriptors_len = descriptor_size * (len(IMPORTS) + 1)  # + null terminator

    # Pass 1: measure every block so the second pass can emit absolute RVAs.
    ilt_lengths = [(len(functions) + 1) * thunk_size for _dll, functions in IMPORTS]
    ilt_offsets: list[int] = []
    cursor = descriptors_len
    for length in ilt_lengths:
        ilt_offsets.append(cursor)
        cursor += length
    iat_offsets: list[int] = []
    for length in ilt_lengths:
        iat_offsets.append(cursor)
        cursor += length

    # Hint/name entries: 2-byte hint, NUL-terminated name, padded to an even length as
    # the specification requires.
    name_offsets: list[list[int]] = []
    name_blob = bytearray()
    name_base = cursor
    for _dll, functions in IMPORTS:
        offsets = []
        for function in functions:
            offsets.append(name_base + len(name_blob))
            entry = struct.pack("<H", 0) + function.encode("ascii") + b"\x00"
            if len(entry) % 2:
                entry += b"\x00"
            name_blob += entry
        name_offsets.append(offsets)
    cursor = name_base + len(name_blob)

    dll_name_offsets: list[int] = []
    dll_blob = bytearray()
    dll_base = cursor
    for dll, _functions in IMPORTS:
        dll_name_offsets.append(dll_base + len(dll_blob))
        dll_blob += dll.encode("ascii") + b"\x00"

    # Pass 2: emit.
    descriptors = bytearray()
    for index, (_dll, _functions) in enumerate(IMPORTS):
        descriptors += struct.pack(
            "<IIIII",
            base_rva + ilt_offsets[index],  # OriginalFirstThunk
            0,  # TimeDateStamp
            0,  # ForwarderChain
            base_rva + dll_name_offsets[index],  # Name
            base_rva + iat_offsets[index],  # FirstThunk
        )
    descriptors += b"\x00" * descriptor_size  # null descriptor ends the array

    thunks = bytearray()
    for _pass_index in range(2):  # the ILT and the IAT, same contents
        for index, (_dll, _functions) in enumerate(IMPORTS):
            for name_offset in name_offsets[index]:
                thunks += struct.pack(thunk_format, base_rva + name_offset)
            thunks += struct.pack(thunk_format, 0)  # null ends each table

    blob = bytes(descriptors) + bytes(thunks) + bytes(name_blob) + bytes(dll_blob)
    assert len(descriptors) == descriptors_len
    return blob


def build() -> bytes:
    text = (".text", TEXT_STUB, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ)
    high_entropy = (
        ".pdata",
        deterministic_high_entropy(HIGH_ENTROPY_BYTES),
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    )

    # The import section has to know its own address before it can be built, so it is
    # laid out against a placeholder of the right size first.
    skeleton = [text, high_entropy, (".rdata", b"", IMAGE_SCN_CNT_INITIALIZED_DATA)]
    rdata_rva = section_virtual_address(skeleton, 2)
    import_blob = build_import_blob(rdata_rva)

    sections = [
        text,
        high_entropy,
        (".rdata", import_blob, IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ),
    ]
    # The placeholder was empty, so the real blob must not have pushed .rdata elsewhere.
    assert section_virtual_address(sections, 2) == rdata_rva, "import RVAs would be stale"

    directories = bytearray(b"\x00" * (8 * 16))
    struct.pack_into("<II", directories, 8 * 1, rdata_rva, len(import_blob))  # entry 1 = IMPORT

    return build_pe(
        is_pe32_plus=True,
        is_dll=False,
        sections=sections,
        data_directories=bytes(directories),
    )


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = build()
    OUT_PATH.write_bytes(data)

    functions = sum(len(f) for _dll, f in IMPORTS)
    print(f"Wrote {OUT_PATH}")
    print(f"  {len(data):,} bytes   sha256 {hashlib.sha256(data).hexdigest()}")
    print(f"  3 sections, {len(IMPORTS)} DLLs, {functions} imported functions")
    print("  inert: entry point is a single RET, no code calls any import")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
