"""Public entry point: extract_features(path) -> FeatureVector. Roadmap Chunk 2.1.

The one module shared by training and inference (per roadmap §2's architecture
decision) -- whatever code produces training rows must be this code, or the model
learns a definition of the 23 features that inference doesn't reproduce.
"""

from __future__ import annotations

from pathlib import Path

from voxa.core.features.extractors import (
    extract_header_fields,
    extract_import_export_stats,
    extract_optional_header_fields,
    extract_resource_and_signature,
    extract_section_entropy,
)
from voxa.core.features.parser import PEParser
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.feature_vector import FeatureVector
from voxa.core.validator import (
    DEFAULT_EXTRACTION_TIMEOUT_SECONDS,
    run_with_timeout,
    validate_pe,
)

__all__ = ["extract_features"]


def _extract_inner(path: Path, file_hash: str) -> FeatureVector:
    with PEParser(path) as pe:
        values: dict[str, float] = {}
        values.update(extract_header_fields(pe))
        values.update(extract_optional_header_fields(pe))
        values.update(extract_section_entropy(pe))
        values.update(extract_import_export_stats(pe))
        values.update(extract_resource_and_signature(pe))

    ordered = {name: values[name] for name in FEATURE_NAMES}
    return FeatureVector(sha256=file_hash, values=ordered)


def extract_features(
    path: Path, timeout: float = DEFAULT_EXTRACTION_TIMEOUT_SECONDS
) -> FeatureVector:
    """Validate and extract the frozen 23-feature vector for the PE at `path`.

    Raises NotAPEFile, UnsupportedPEFile, CorruptPEFile, or ExtractionTimeout
    (voxa.core.exceptions) -- never a raw pefile/struct/OS exception. The file is
    opened read-only and is never executed, loaded, or mapped as executable code.
    """
    file_hash = validate_pe(path)
    return run_with_timeout(_extract_inner, path, file_hash, timeout=timeout)
