"""One extractor function per feature group, per docs/feature_spec.md. Roadmap
Chunk 2.1, task 2, and Chunk 2.2 (a malformed directory must fail safely, not crash).

Every function here is defensive around one specific, well-understood failure mode:
a structurally-plausible PE (passed voxa.core.validator.validate_pe) whose directory
tables point at garbage RVAs, a common trait of malformed and adversarially-crafted
files (roadmap Chunk 2.2's hostile fixture set). Unexpected failures are re-raised as
CorruptPEFile so the caller always sees the typed exception hierarchy, never a raw
pefile/struct exception.
"""

from __future__ import annotations

import pefile

from voxa.core.exceptions import CorruptPEFile
from voxa.core.features.api_groups import is_suspicious
from voxa.core.features.entropy import shannon_entropy

# Sentinel for entropy features when a PE has zero sections -- never a silent 0.0,
# which would collide with a real, minimum-entropy (all-zero-bytes) section.
ENTROPY_SENTINEL = -1.0


def extract_header_fields(pe: pefile.PE) -> dict[str, float]:
    """COFF file header: machine, number_of_sections, timedatestamp,
    size_of_optional_header, characteristics. Always present on any file that
    passed validate_pe, since a PE without a parseable COFF header raises
    CorruptPEFile at parse time (voxa.core.features.parser.PEParser)."""
    fh = pe.FILE_HEADER
    return {
        "machine": float(fh.Machine),
        "number_of_sections": float(fh.NumberOfSections),
        "timedatestamp": float(fh.TimeDateStamp),
        "size_of_optional_header": float(fh.SizeOfOptionalHeader),
        "characteristics": float(fh.Characteristics),
    }


def extract_optional_header_fields(pe: pefile.PE) -> dict[str, float]:
    """Optional header: major_linker_version, size_of_code,
    size_of_initialized_data, size_of_uninitialized_data, address_of_entry_point,
    image_base, size_of_image, size_of_headers, subsystem, dll_characteristics."""
    oh = pe.OPTIONAL_HEADER
    return {
        "major_linker_version": float(oh.MajorLinkerVersion),
        "size_of_code": float(oh.SizeOfCode),
        "size_of_initialized_data": float(oh.SizeOfInitializedData),
        "size_of_uninitialized_data": float(oh.SizeOfUninitializedData),
        "address_of_entry_point": float(oh.AddressOfEntryPoint),
        "image_base": float(oh.ImageBase),
        "size_of_image": float(oh.SizeOfImage),
        "size_of_headers": float(oh.SizeOfHeaders),
        "subsystem": float(oh.Subsystem),
        "dll_characteristics": float(oh.DllCharacteristics),
    }


def extract_section_entropy(pe: pefile.PE) -> dict[str, float]:
    """mean_section_entropy, max_section_entropy: Shannon entropy in bits over
    each section's raw bytes. Sentinel ENTROPY_SENTINEL if there are zero sections
    -- a legitimate, if unusual, PE state that a hostile fixture can construct."""
    try:
        entropies = [shannon_entropy(section.get_data()) for section in pe.sections]
    except Exception as exc:  # noqa: BLE001 -- any malformed section table -> typed error
        raise CorruptPEFile(f"Failed to read section data: {exc}") from exc

    if not entropies:
        return {
            "mean_section_entropy": ENTROPY_SENTINEL,
            "max_section_entropy": ENTROPY_SENTINEL,
        }
    return {
        "mean_section_entropy": sum(entropies) / len(entropies),
        "max_section_entropy": max(entropies),
    }


def extract_import_export_stats(pe: pefile.PE) -> dict[str, float]:
    """imported_dll_count, imported_function_count, suspicious_api_import_count,
    exported_function_count. 0 if the corresponding directory is absent -- a real,
    meaningful zero for a PE with no imports/exports, not a missing value."""
    imported_dll_count = 0
    imported_function_count = 0
    suspicious_api_import_count = 0
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        try:
            imported_dll_count = len(pe.DIRECTORY_ENTRY_IMPORT)
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                imported_function_count += len(entry.imports)
                for imp in entry.imports:
                    name = (imp.name or b"").decode("ascii", errors="ignore")
                    if name and is_suspicious(name):
                        suspicious_api_import_count += 1
        except Exception as exc:  # noqa: BLE001
            raise CorruptPEFile(f"Failed to read import table: {exc}") from exc

    exported_function_count = 0
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        try:
            exported_function_count = len(pe.DIRECTORY_ENTRY_EXPORT.symbols)
        except Exception as exc:  # noqa: BLE001
            raise CorruptPEFile(f"Failed to read export table: {exc}") from exc

    return {
        "imported_dll_count": float(imported_dll_count),
        "imported_function_count": float(imported_function_count),
        "exported_function_count": float(exported_function_count),
        "suspicious_api_import_count": float(suspicious_api_import_count),
    }


def _count_resource_leaves(entries: list) -> int:
    total = 0
    for entry in entries:
        if hasattr(entry, "directory"):
            total += _count_resource_leaves(entry.directory.entries)
        else:
            total += 1
    return total


def extract_resource_and_signature(pe: pefile.PE) -> dict[str, float]:
    """resource_count (recursive leaf count under the resource directory, 0 if
    absent) and signature_present (1 if the security data directory has a non-zero
    size, else 0)."""
    resource_count = 0
    if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
        try:
            resource_count = _count_resource_leaves(pe.DIRECTORY_ENTRY_RESOURCE.entries)
        except Exception as exc:  # noqa: BLE001
            raise CorruptPEFile(f"Failed to read resource directory: {exc}") from exc

    try:
        security_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_SECURITY"]
        ]
        signature_present = 1.0 if security_dir.Size > 0 else 0.0
    except (IndexError, AttributeError) as exc:
        raise CorruptPEFile(f"Failed to read security directory: {exc}") from exc

    return {
        "resource_count": float(resource_count),
        "signature_present": signature_present,
    }
