"""Build an inert PE file that VOXA's shipped bundle classifies as ransomware.

**What this is for.** Demonstrating and testing the tool end to end needs a file that
actually produces a positive verdict. Until now the project had none: the committed
`positive_control.exe` scores *benign* under every bundle including `bundle_v3`
(Finding 9), because the verdict is dominated by size-related features and that fixture
is tiny. A demo that can only ever show "benign" cannot show that detection works, and
cannot show a false positive being investigated either.

**What this is not.** It is not malware and contains no malicious code. The entry point
is a single `RET`; nothing in the file calls anything. The import table is a table of
*names* -- the strings `CryptEncrypt`, `FindNextFileW` and so on -- with no code path
that reaches them. The high-entropy sections are deterministic pseudo-random bytes from
a seeded generator, not a packed payload. The file is harmless if executed and does
nothing at all, which is precisely why it is safe to hand to a tester.

It works because VOXA is a **static structural** classifier. It never executes a file; it
reads 23 header, section and import-table properties. A file whose *structure* sits where
the training data's ransomware sits will be classified as ransomware regardless of what
its code does, and that is a real and important property of the tool to be able to show.

**How the shape was chosen.** Not guessed. Each target below is the **median of that
feature over the 8,462 ransomware rows** of `data/processed/ember_ransomware_v1.0.0.parquet`,
the table `bundle_v3` was trained on, measured against the benign median for contrast:

| feature | ransomware median | benign median |
| --- | --- | --- |
| size_of_image | 1,855,488 | 249,856 |
| characteristics | 271 | 8,226 |
| dll_characteristics | 0 | 16,704 |
| max_section_entropy | 7.21 | 6.39 |
| mean_section_entropy | 5.43 | 4.08 |
| major_linker_version | 6 | 10 |
| suspicious_api_import_count | 2 | 0 |
| size_of_code | 84,224 | 77,824 |

The same profile, as a feature vector rather than a file, is the
`ransomware_median_profile` probe in `tests/regression/probe_vectors.py`.

Run:
    python -m scripts.build_demo_sample
    python -m scripts.build_demo_sample --verify     # also scores it with the real engine
"""

from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "samples" / "demo_ransomware_shaped.exe"

# --- header targets, from the ransomware medians quoted in the docstring -------
TIMESTAMP = 1_494_505_297  # 2017-05-11, the WannaCry era this corpus is centred on
MAJOR_LINKER_VERSION = 6
SUBSYSTEM_GUI = 2
# EXECUTABLE_IMAGE(0x2) and 32BIT_MACHINE(0x100) are set by build_pe for a PE32 exe.
# RELOCS_STRIPPED(0x1) | LINE_NUMS_STRIPPED(0x4) | LOCAL_SYMS_STRIPPED(0x8) make 271.
EXTRA_CHARACTERISTICS = 0x0001 | 0x0004 | 0x0008

#: Section raw sizes. `.text` is the `size_of_code` target; the rest exist to put
#: `size_of_image` near 1.86 MB, which is the single most important feature.
TEXT_BYTES = 84_224
PACKED_BYTES = 1_280 * 1024
DATA_BYTES = 420 * 1024

#: Shannon entropy targets, in bits per byte.
PACKED_ENTROPY = 7.21  # the max_section_entropy target
TEXT_ENTROPY = 6.05
DATA_ENTROPY = 4.60

#: Two DLLs, 13 functions, of which exactly 2 match the production keyword list --
#: the ransomware median for `suspicious_api_import_count` is 2, not a long list.
#: Overshooting it would place the file where the *training data is not*, which is the
#: mistake that made the old positive control unrepresentative.
IMPORTS: list[tuple[str, list[str]]] = [
    (
        "KERNEL32.dll",
        [
            "GetProcAddress",
            "LoadLibraryA",
            "GetModuleHandleA",
            "VirtualAlloc",
            "ExitProcess",
            "GetLastError",
            "CloseHandle",
            "Sleep",
            "CreateFileW",  # suspicious #1
            "FindFirstFileW",  # suspicious #2
        ],
    ),
    ("USER32.dll", ["MessageBoxA", "LoadIconA", "ShowWindow"]),
]


def entropy_bytes(size: int, target_bits: float, seed: bytes) -> bytes:
    """Deterministic bytes whose Shannon entropy is approximately `target_bits`.

    A uniform draw from an alphabet of 2**H distinct byte values has entropy H, so the
    alphabet size is the control. Deterministic because a fixture whose hash changes
    between runs cannot be referenced in a document or pinned in a test.

    SHA-256 is used as the stream source rather than `random` so the output does not
    depend on a Python version's PRNG implementation.
    """
    alphabet_size = max(2, min(256, round(2**target_bits)))
    alphabet = bytes(range(alphabet_size))

    out = bytearray()
    counter = 0
    while len(out) < size:
        block = hashlib.sha256(seed + counter.to_bytes(8, "little")).digest()
        out.extend(alphabet[b % alphabet_size] for b in block)
        counter += 1
    return bytes(out[:size])


def shannon_entropy(data: bytes) -> float:
    """Reported so the builder states what it actually produced, not what it aimed at."""
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    import math

    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts if c)


def build_import_blob(base_rva: int) -> bytes:
    """A PE32 import directory `pefile` will parse: descriptors, thunks, name table.

    Laid out in one pass with every offset computed from `base_rva`, because an import
    directory with a stale RVA parses as zero imports and the file would silently lose
    three of the 23 features.
    """
    descriptor_size = 20
    descriptor_table_size = descriptor_size * (len(IMPORTS) + 1)  # + null terminator

    # Reserve space for the thunk arrays (one 4-byte entry per function, plus a null).
    thunk_sizes = [(len(fns) + 1) * 4 for _dll, fns in IMPORTS]
    thunks_start = descriptor_table_size
    oft_offsets, ft_offsets = [], []
    cursor = thunks_start
    for size in thunk_sizes:
        oft_offsets.append(cursor)
        cursor += size
    for size in thunk_sizes:
        ft_offsets.append(cursor)
        cursor += size

    # Names come last: DLL names, then IMAGE_IMPORT_BY_NAME entries (2-byte hint + name).
    names = bytearray()
    dll_name_offsets, func_name_offsets = [], []
    for dll, fns in IMPORTS:
        dll_name_offsets.append(cursor + len(names))
        names.extend(dll.encode("ascii") + b"\x00")
        offsets = []
        for fn in fns:
            if len(names) % 2:
                names.append(0)  # IMAGE_IMPORT_BY_NAME must be word-aligned
            offsets.append(cursor + len(names))
            names.extend(b"\x00\x00" + fn.encode("ascii") + b"\x00")
        func_name_offsets.append(offsets)

    blob = bytearray(cursor + len(names))

    for i, (_dll, _fns) in enumerate(IMPORTS):
        struct.pack_into(
            "<IIIII",
            blob,
            i * descriptor_size,
            base_rva + oft_offsets[i],  # OriginalFirstThunk
            0,  # TimeDateStamp
            0,  # ForwarderChain
            base_rva + dll_name_offsets[i],  # Name
            base_rva + ft_offsets[i],  # FirstThunk
        )
    # The null descriptor terminating the table is already zeroed.

    for i, (_dll, fns) in enumerate(IMPORTS):
        for j, _fn in enumerate(fns):
            rva = base_rva + func_name_offsets[i][j]
            struct.pack_into("<I", blob, oft_offsets[i] + j * 4, rva)
            struct.pack_into("<I", blob, ft_offsets[i] + j * 4, rva)

    blob[cursor : cursor + len(names)] = names
    return bytes(blob)


def build() -> bytes:
    text = (
        ".text",
        entropy_bytes(TEXT_BYTES, TEXT_ENTROPY, b"voxa-demo-text"),
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    )
    packed = (
        ".rsrc",
        entropy_bytes(PACKED_BYTES, PACKED_ENTROPY, b"voxa-demo-packed"),
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    )
    data = (
        ".data",
        entropy_bytes(DATA_BYTES, DATA_ENTROPY, b"voxa-demo-data"),
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    )

    # The import section must know its own address before it can be built, so lay the
    # sections out against an empty placeholder first and assert the address held.
    skeleton = [text, packed, data, (".rdata", b"", IMAGE_SCN_CNT_INITIALIZED_DATA)]
    rdata_rva = section_virtual_address(skeleton, 3)
    import_blob = build_import_blob(rdata_rva)

    sections = [
        text,
        packed,
        data,
        (".rdata", import_blob, IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ),
    ]
    assert section_virtual_address(sections, 3) == rdata_rva, "import RVAs would be stale"

    directories = bytearray(b"\x00" * (8 * 16))
    struct.pack_into("<II", directories, 8 * 1, rdata_rva, len(import_blob))  # 1 = IMPORT

    return build_pe(
        is_pe32_plus=False,  # PE32: machine 332, matching the ransomware median
        is_dll=False,
        sections=sections,
        data_directories=bytes(directories),
        timestamp=TIMESTAMP,
        major_linker_version=MAJOR_LINKER_VERSION,
        subsystem=SUBSYSTEM_GUI,
        extra_characteristics=EXTRA_CHARACTERISTICS,
    )


def verify(path: Path) -> int:
    """Score the file with the real engine and print the verdict.

    Reported rather than asserted: if a future bundle calls this file benign, that is a
    fact about the bundle worth seeing, not a build failure.
    """
    from voxa.core.features import extract_features
    from voxa.core.inference.engine import get_engine

    features = extract_features(path)
    values = features if isinstance(features, dict) else features.values
    result = get_engine().predict(values)

    print("\n  --- scored with the loaded bundle ---")
    for name in ("size_of_image", "max_section_entropy", "mean_section_entropy"):
        if name in values:
            print(f"  {name:<28} {values[name]:,.2f}")
    for name in ("characteristics", "dll_characteristics", "major_linker_version"):
        if name in values:
            print(f"  {name:<28} {values[name]:,.0f}")
    print(f"  {'suspicious_api_import_count':<28} {values.get('suspicious_api_import_count'):,.0f}")
    print()
    print(f"  xgboost    {result.xgboost_calibrated:.6f}")
    print(f"  tabnet     {result.tabnet_calibrated:.6f}")
    print(f"  ensemble   {result.ensemble_probability:.6f}  (threshold {result.threshold})")
    print(f"  VERDICT    {result.verdict.upper()}")
    return 0 if result.verdict == "ransomware" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="score the built file with the loaded bundle and print the verdict",
    )
    args = parser.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = build()
    args.out.write_bytes(payload)

    functions = sum(len(f) for _dll, f in IMPORTS)
    print(f"Wrote {args.out}")
    print(f"  {len(payload):,} bytes   sha256 {hashlib.sha256(payload).hexdigest()}")
    print(f"  4 sections, {len(IMPORTS)} DLLs, {functions} imported functions")
    print("  INERT: the entry point is a single RET and no code calls any import.")

    if args.verify:
        return verify(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
