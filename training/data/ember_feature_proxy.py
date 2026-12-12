"""Reconstruct as many of the 23 frozen features as possible from EMBER's raw,
named (unvectorized) JSONL records. Roadmap Chunk 1.3 (EDA) and Chunk 3.3 (baseline
demonstration on real, if generic-malware, data).

This is NOT the Phase 2 production extractor (voxa/core/features/), which reads raw
PE bytes directly with pefile. It exists because BODMAS -- the dataset that actually
carries the ransomware label -- ships only its raw binaries' pre-vectorized, hashed
EMBER-format array (bodmas.npz), not named fields, and this download did not include
BODMAS's raw binaries. EMBER's raw JSONL is the only real-data resource available
that carries named, unhashed fields close to the 23-feature contract, so it is used
here as a proxy over EMBER's own malicious/benign label -- NOT the ransomware label,
which EMBER does not carry at all.

See docs/eda_report.md for which of the 23 fields this can and cannot reconstruct,
and why, and docs/baseline_results.md for what training/models/baseline.py does with
`to_feature_frame` below.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from voxa.core.features.api_groups import is_suspicious
from voxa.core.features.spec import FEATURE_NAMES

# IMAGE_FILE_MACHINE_* constants, mapped from the string names LIEF (and therefore
# EMBER's raw dump) emits back to the numeric values pefile would read directly.
MACHINE_NAME_TO_CODE = {
    "UNKNOWN": 0x0,
    "I386": 0x14C,
    "R3000": 0x162,
    "R4000": 0x166,
    "R10000": 0x168,
    "WCEMIPSV2": 0x169,
    "ALPHA": 0x184,
    "SH3": 0x1A2,
    "SH3DSP": 0x1A3,
    "SH4": 0x1A6,
    "SH5": 0x1A8,
    "ARM": 0x1C0,
    "THUMB": 0x1C2,
    "ARMNT": 0x1C4,
    "AM33": 0x1D3,
    "POWERPC": 0x1F0,
    "POWERPCFP": 0x1F1,
    "IA64": 0x200,
    "MIPS16": 0x266,
    "ALPHA64": 0x284,
    "MIPSFPU": 0x366,
    "MIPSFPU16": 0x466,
    "TRICORE": 0x520,
    "CEF": 0xCEF,
    "EBC": 0xEBC,
    "AMD64": 0x8664,
    "M32R": 0x9041,
    "ARM64": 0xAA64,
    "CEE": 0xC0EE,
}

# IMAGE_SUBSYSTEM_* constants, mapped from LIEF's string names back to the
# numeric values pefile's OPTIONAL_HEADER.Subsystem would give directly.
SUBSYSTEM_NAME_TO_CODE = {
    "UNKNOWN": 0,
    "NATIVE": 1,
    "WINDOWS_GUI": 2,
    "WINDOWS_CUI": 3,
    "OS2_CUI": 5,
    "POSIX_CUI": 7,
    "NATIVE_WINDOWS": 8,
    "WINDOWS_CE_GUI": 9,
    "EFI_APPLICATION": 10,
    "EFI_BOOT_SERVICE_DRIVER": 11,
    "EFI_RUNTIME_DRIVER": 12,
    "EFI_ROM": 13,
    "XBOX": 14,
    "WINDOWS_BOOT_APPLICATION": 16,
}

# IMAGE_FILE_* characteristics bitmask, mapped from LIEF's flag-name strings.
CHARACTERISTICS_NAME_TO_BIT = {
    "RELOCS_STRIPPED": 0x0001,
    "EXECUTABLE_IMAGE": 0x0002,
    "LINE_NUMS_STRIPPED": 0x0004,
    "LOCAL_SYMS_STRIPPED": 0x0008,
    "AGGRESSIVE_WS_TRIM": 0x0010,
    "LARGE_ADDRESS_AWARE": 0x0020,
    "BYTES_REVERSED_LO": 0x0080,
    "CHARA_32BIT_MACHINE": 0x0100,
    "DEBUG_STRIPPED": 0x0200,
    "REMOVABLE_RUN_FROM_SWAP": 0x0400,
    "NET_RUN_FROM_SWAP": 0x0800,
    "SYSTEM": 0x1000,
    "DLL": 0x2000,
    "UP_SYSTEM_ONLY": 0x4000,
    "BYTES_REVERSED_HI": 0x8000,
}

# IMAGE_DLLCHARACTERISTICS_* bitmask, mapped from LIEF's flag-name strings.
DLL_CHARACTERISTICS_NAME_TO_BIT = {
    "HIGH_ENTROPY_VA": 0x0020,
    "DYNAMIC_BASE": 0x0040,
    "FORCE_INTEGRITY": 0x0080,
    "NX_COMPAT": 0x0100,
    "NO_ISOLATION": 0x0200,
    "NO_SEH": 0x0400,
    "NO_BIND": 0x0800,
    "APPCONTAINER": 0x1000,
    "WDM_DRIVER": 0x2000,
    "GUARD_CF": 0x4000,
    "TERMINAL_SERVER_AWARE": 0x8000,
}

# The production keyword list, imported rather than mirrored. This file used to carry
# its own 11-entry copy "kept in sync manually", which it never was: the copy collapsed
# all 15 crypto names into one broad `"crypt"` substring and omitted the recovery-sabotage
# group entirely, so `suspicious_api_import_count` was *trained* under a different rule
# than the one that produces it at scan time -- a train/serve skew in a frozen feature.
#
# The stated reason for the duplication was to avoid a training-on-voxa dependency. That
# reason no longer holds: `training/data/parity_audit.py` already imports
# `voxa.core.features.spec`, and `training/research/models.py` imports
# `voxa.core.preprocess`. One definition is now the only way the two can agree.

# Fields reconstructable exactly (same field, same formula/units as the frozen spec).
EXACT_FIELDS = (
    "number_of_sections",
    "timedatestamp",
    "major_linker_version",
    "size_of_code",
    "size_of_headers",
    "mean_section_entropy",
    "max_section_entropy",
    "imported_dll_count",
    "imported_function_count",
    "exported_function_count",
    "suspicious_api_import_count",
    "signature_present",
    "machine",
    "characteristics",
    "dll_characteristics",
    "subsystem",  # mapped from LIEF's string name via SUBSYSTEM_NAME_TO_CODE
)

# Fields available only as an approximation/proxy for the true frozen definition.
APPROXIMATE_FIELDS = (
    "size_of_optional_header",  # inferred from optional.magic (PE32=224, PE32+=240)
    "size_of_image",  # proxy: general.vsize (virtual_size), same concept, not identical field
    "resource_count",  # proxy: general.has_resources (0/1), not the true leaf count
)

# Fields with no reconstruction path from EMBER's raw JSONL at all.
MISSING_FIELDS = (
    "address_of_entry_point",
    "image_base",
    "size_of_initialized_data",
    "size_of_uninitialized_data",
)


def reconstruct(record: dict[str, Any]) -> dict[str, Any]:
    """Best-effort reconstruction of the frozen 23-feature contract from one EMBER
    raw JSONL record. Returns a flat dict; fields in MISSING_FIELDS are always None.
    """
    general = record.get("general", {})
    header = record.get("header", {})
    coff = header.get("coff", {})
    optional = header.get("optional", {})
    section = record.get("section", {"sections": []})
    imports = record.get("imports", {})
    exports = record.get("exports", [])

    entropies = [s.get("entropy", 0.0) for s in section.get("sections", [])]
    mean_entropy = sum(entropies) / len(entropies) if entropies else -1.0
    max_entropy = max(entropies) if entropies else -1.0

    imported_function_count = sum(len(fns) for fns in imports.values())
    suspicious_api_import_count = sum(
        1 for fns in imports.values() for fn in fns if is_suspicious(fn)
    )

    characteristics_bits = sum(
        CHARACTERISTICS_NAME_TO_BIT.get(name, 0) for name in coff.get("characteristics", [])
    )
    dll_characteristics_bits = sum(
        DLL_CHARACTERISTICS_NAME_TO_BIT.get(name, 0)
        for name in optional.get("dll_characteristics", [])
    )

    magic = optional.get("magic", "")
    size_of_optional_header = {"PE32": 224, "PE32_PLUS": 240}.get(magic)

    return {
        "number_of_sections": len(section.get("sections", [])),
        "timedatestamp": coff.get("timestamp"),
        "major_linker_version": optional.get("major_linker_version"),
        "size_of_code": optional.get("sizeof_code"),
        "size_of_headers": optional.get("sizeof_headers"),
        "mean_section_entropy": round(mean_entropy, 4),
        "max_section_entropy": round(max_entropy, 4),
        "imported_dll_count": len(imports),
        "imported_function_count": imported_function_count,
        "exported_function_count": len(exports),
        "suspicious_api_import_count": suspicious_api_import_count,
        "signature_present": general.get("has_signature", 0),
        "machine": MACHINE_NAME_TO_CODE.get(coff.get("machine", ""), None),
        "characteristics": characteristics_bits,
        "dll_characteristics": dll_characteristics_bits,
        "subsystem_name": optional.get("subsystem"),
        "subsystem": SUBSYSTEM_NAME_TO_CODE.get(optional.get("subsystem", ""), None),
        "size_of_optional_header": size_of_optional_header,
        "size_of_image": general.get("vsize"),
        "resource_count": general.get("has_resources"),
        "address_of_entry_point": None,
        "image_base": None,
        "size_of_initialized_data": None,
        "size_of_uninitialized_data": None,
        "label": record.get("label"),
        "sha256": record.get("sha256"),
        "avclass": record.get("avclass"),
    }


def to_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Adapts a DataFrame of `reconstruct()` outputs (e.g.
    training.data.eda.sample_ember_records()'s return value) into exactly the 23
    FEATURE_NAMES columns plus label/sha256, so it can be fed to the real
    `voxa.core.preprocess.Preprocessor` and `training.models.baseline` unchanged.

    The 4 MISSING_FIELDS columns are entirely NaN by construction -- real gaps,
    not zeros -- and Preprocessor.fit's median-imputation fallback (0.0 for an
    entirely-missing training column) is what makes fitting on this proxy frame
    possible at all. Documented, not hidden: see docs/baseline_results.md.
    """
    ordered = frame[[*FEATURE_NAMES, "label", "sha256"]].copy()
    for col in FEATURE_NAMES:
        ordered[col] = pd.to_numeric(ordered[col], errors="coerce")
    return ordered
