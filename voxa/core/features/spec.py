"""Frozen 23-feature contract. Roadmap Chunk 1.2 (A-1).

This is the single source of truth for feature order. `docs/feature_spec.md` is the
human-readable companion table with pefile source paths, units, ranges and rationale
for each field -- if the two ever disagree, this module wins and the doc is stale.

Frozen 2026-09-23. Do not reorder, rename, add, or remove entries here once training
(Phase 3) begins -- every trained model artifact assumes this exact order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Stamped into every batch-extracted row (training/data/build_dataset.py) and every
# trained model artifact, per roadmap Chunk 2.3 task 5: a feature table built under
# one spec version must never be mixed with rows built under another.
FEATURE_SPEC_VERSION = "1.0.0"

FEATURE_NAMES: tuple[str, ...] = (
    "machine",
    "number_of_sections",
    "timedatestamp",
    "size_of_optional_header",
    "characteristics",
    "major_linker_version",
    "size_of_code",
    "size_of_initialized_data",
    "size_of_uninitialized_data",
    "address_of_entry_point",
    "image_base",
    "size_of_image",
    "size_of_headers",
    "subsystem",
    "dll_characteristics",
    "mean_section_entropy",
    "max_section_entropy",
    "imported_dll_count",
    "imported_function_count",
    "exported_function_count",
    "suspicious_api_import_count",
    "resource_count",
    "signature_present",
)

FEATURE_COUNT = 23

MissingPolicy = Literal["always_present", "zero_if_absent", "sentinel_negative_one"]


@dataclass(frozen=True)
class FeatureMeta:
    """Per-feature metadata mirroring the table in docs/feature_spec.md."""

    name: str
    dtype: str
    missing_policy: MissingPolicy


FEATURE_METADATA: tuple[FeatureMeta, ...] = (
    FeatureMeta("machine", "uint16", "always_present"),
    FeatureMeta("number_of_sections", "uint16", "always_present"),
    FeatureMeta("timedatestamp", "uint32", "always_present"),
    FeatureMeta("size_of_optional_header", "uint16", "always_present"),
    FeatureMeta("characteristics", "uint16", "always_present"),
    FeatureMeta("major_linker_version", "uint8", "always_present"),
    FeatureMeta("size_of_code", "uint32", "always_present"),
    FeatureMeta("size_of_initialized_data", "uint32", "always_present"),
    FeatureMeta("size_of_uninitialized_data", "uint32", "always_present"),
    FeatureMeta("address_of_entry_point", "uint32", "always_present"),
    FeatureMeta("image_base", "uint64", "always_present"),
    FeatureMeta("size_of_image", "uint32", "always_present"),
    FeatureMeta("size_of_headers", "uint32", "always_present"),
    FeatureMeta("subsystem", "uint16", "always_present"),
    FeatureMeta("dll_characteristics", "uint16", "always_present"),
    FeatureMeta("mean_section_entropy", "float32", "sentinel_negative_one"),
    FeatureMeta("max_section_entropy", "float32", "sentinel_negative_one"),
    FeatureMeta("imported_dll_count", "uint32", "zero_if_absent"),
    FeatureMeta("imported_function_count", "uint32", "zero_if_absent"),
    FeatureMeta("exported_function_count", "uint32", "zero_if_absent"),
    FeatureMeta("suspicious_api_import_count", "uint32", "zero_if_absent"),
    FeatureMeta("resource_count", "uint32", "zero_if_absent"),
    FeatureMeta("signature_present", "uint8", "always_present"),
)

assert len(FEATURE_NAMES) == FEATURE_COUNT
assert tuple(m.name for m in FEATURE_METADATA) == FEATURE_NAMES
