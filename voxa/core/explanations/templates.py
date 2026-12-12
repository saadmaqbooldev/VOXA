"""Plain-English sentence templates for each of the 23 frozen features.
Roadmap Chunk 5.2, task 5.

Each template turns a raw feature value, the SHAP-attributed direction, and
a population-median reference point into one sentence an analyst can act on
without needing to know what a raw PE header field means -- e.g. high mean
section entropy rendered as a note about likely packing or encryption.
"""

from __future__ import annotations

from voxa.core.features.spec import FEATURE_NAMES

_SIZE_UNITS: tuple[tuple[str, float], ...] = (("GB", 1e9), ("MB", 1e6), ("KB", 1e3))


def _fmt_size(value: float) -> str:
    value = float(value)
    for unit, divisor in _SIZE_UNITS:
        if abs(value) >= divisor:
            return f"{value / divisor:.1f} {unit}"
    return f"{value:.0f} bytes"


# label: human name. kind: how to format sample_value/population_median.
# note: an optional extra sentence giving domain context (ransomware-relevant
# reasoning), appended after the value comparison.
FEATURE_DISPLAY: dict[str, dict[str, str]] = {
    "machine": {
        "label": "target CPU architecture code",
        "kind": "categorical",
        "note": "an unusual or spoofed machine type can indicate a crafted or malformed header",
    },
    "number_of_sections": {
        "label": "number of PE sections",
        "kind": "count",
        "note": "an unusually low or high section count can indicate custom packing",
    },
    "timedatestamp": {
        "label": "linker timestamp",
        "kind": "raw",
        "note": "a timestamp far in the future, or zero, is a common sign of a forged header",
    },
    "size_of_optional_header": {"label": "size of the optional header", "kind": "size", "note": ""},
    "characteristics": {
        "label": "file characteristics flags",
        "kind": "flags",
        "note": "",
    },
    "major_linker_version": {"label": "linker version", "kind": "raw", "note": ""},
    "size_of_code": {"label": "code section size", "kind": "size", "note": ""},
    "size_of_initialized_data": {
        "label": "initialized data section size",
        "kind": "size",
        "note": "",
    },
    "size_of_uninitialized_data": {
        "label": "uninitialized data section size",
        "kind": "size",
        "note": "",
    },
    "address_of_entry_point": {"label": "entry point address", "kind": "raw", "note": ""},
    "image_base": {"label": "preferred image base address", "kind": "raw", "note": ""},
    "size_of_image": {"label": "total mapped image size", "kind": "size", "note": ""},
    "size_of_headers": {"label": "size of all headers", "kind": "size", "note": ""},
    "subsystem": {"label": "target subsystem", "kind": "categorical", "note": ""},
    "dll_characteristics": {
        "label": "DLL characteristics flags",
        "kind": "flags",
        "note": "flags like ASLR/DEP opt-out are atypical for well-behaved modern software",
    },
    "mean_section_entropy": {
        "label": "average section entropy",
        "kind": "entropy",
        "note": "",
    },
    "max_section_entropy": {
        "label": "highest single-section entropy",
        "kind": "entropy",
        "note": "high section entropy is consistent with packed or encrypted code,"
        " a common ransomware trait",
    },
    "imported_dll_count": {"label": "number of imported DLLs", "kind": "count", "note": ""},
    "imported_function_count": {
        "label": "number of imported functions",
        "kind": "count",
        "note": "",
    },
    "exported_function_count": {
        "label": "number of exported functions",
        "kind": "count",
        "note": "",
    },
    "suspicious_api_import_count": {
        "label": "count of suspicious API imports",
        "kind": "count",
        "note": "drawn from a curated crypto/filesystem/recovery-sabotage/persistence keyword list",
    },
    "resource_count": {"label": "number of embedded resources", "kind": "count", "note": ""},
    "signature_present": {
        "label": "digital signature presence",
        "kind": "boolean",
        "note": "an unsigned binary is not inherently malicious, but legitimate software"
        " is more often signed",
    },
}

assert set(FEATURE_DISPLAY.keys()) == set(FEATURE_NAMES)


def build_sentence(name: str, value: float, direction: str, median: float) -> str:
    """`direction` is "increases" or "decreases" -- the model's ransomware
    score, per the SHAP sign for this feature on this sample."""
    display = FEATURE_DISPLAY[name]
    label = display["label"]
    kind = display["kind"]
    note = display["note"]

    if kind == "entropy" and value < 0:
        return (
            f"The {label} could not be computed (the file has no sections) --"
            " treated as a missing reading, not a real zero-entropy value."
        )

    if kind == "boolean":
        state = "present" if value >= 0.5 else "absent"
        median_state = "usually present" if median >= 0.5 else "usually absent"
        body = f"The {label} is {state} ({median_state} in the comparison population)"
    elif kind == "entropy":
        body = f"The {label} is {value:.2f} bits (population median {median:.2f} bits)"
    elif kind == "size":
        body = f"The {label} is {_fmt_size(value)} (population median {_fmt_size(median)})"
    else:  # count, flags, categorical, raw
        body = f"The {label} is {value:.0f} (population median {median:.0f})"

    sentence = f"{body}, which {direction} the model's ransomware score."
    if note:
        sentence += f" {note[0].upper()}{note[1:]}."
    return sentence
