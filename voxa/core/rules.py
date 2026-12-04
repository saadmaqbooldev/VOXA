"""Rule-based suspicious-characteristic checks over the extracted features.
Roadmap Chunk 6.3 task 3.

These are deliberately simple, transparent heuristics over the frozen 23
features -- not a second classifier. They are presented **alongside, never
instead of**, the model output (task 3's wording): a rule firing does not make
a file ransomware, and no rule firing does not make it safe. Their value is
that an analyst can check them by hand against the PE, which is not true of a
gradient-boosted score.

Every threshold here is a stated heuristic, not a fitted parameter. Nothing in
this module was tuned on the test set, so these cannot leak into any reported
metric.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# Same 7.0-bit line the Chunk 4.3 error analysis used as its packing proxy
# (training/evaluation/error_analysis.py::HIGH_ENTROPY_THRESHOLD) and the
# Chunk 5.2 sentence templates use for "high" entropy. Kept as a literal here
# rather than imported, because voxa/core must not depend on training/ -- if
# one moves, the other must move with it.
HIGH_ENTROPY_THRESHOLD = 7.0

# A working executable normally imports more than a handful of functions; a
# very short import table is a classic sign that the real imports are resolved
# at runtime by a packer stub.
SMALL_IMPORT_TABLE_MAX = 10

# PE files in the wild cluster around 3-8 sections. Zero is malformed or
# resource-only; a large count is often a custom packer's layout.
MANY_SECTIONS_THRESHOLD = 10


@dataclass(frozen=True)
class Rule:
    name: str
    applies: Callable[[dict[str, float]], bool]
    describe: Callable[[dict[str, float]], str]


def _high_entropy(values: dict[str, float]) -> bool:
    # -1.0 is the documented "no sections" sentinel (docs/feature_spec.md), not
    # a real low-entropy reading -- the anomalous-section-count rule covers it.
    return values["max_section_entropy"] >= HIGH_ENTROPY_THRESHOLD


def _no_imports(values: dict[str, float]) -> bool:
    return values["imported_function_count"] == 0


def _small_import_table(values: dict[str, float]) -> bool:
    return 0 < values["imported_function_count"] <= SMALL_IMPORT_TABLE_MAX


def _unsigned(values: dict[str, float]) -> bool:
    # `signature_present` reads the PE's SECURITY data directory, so it means
    # "has an *embedded* Authenticode signature" -- not "is signed". Measured on
    # real Microsoft binaries, only 3 of the first 12 System32 executables
    # report 1, because Windows catalog-signs most of them and the signature
    # lives in a .cat file rather than in the PE. This rule is therefore a weak
    # signal by construction, and its description says so.
    return values["signature_present"] == 0


def _anomalous_section_count(values: dict[str, float]) -> bool:
    count = values["number_of_sections"]
    return count == 0 or count > MANY_SECTIONS_THRESHOLD


def _suspicious_apis(values: dict[str, float]) -> bool:
    return values["suspicious_api_import_count"] > 0


RULES: tuple[Rule, ...] = (
    Rule(
        name="very_high_section_entropy",
        applies=_high_entropy,
        describe=lambda v: (
            f"Very high section entropy ({v['max_section_entropy']:.2f} bits) -- "
            "consistent with packed or encrypted code."
        ),
    ),
    Rule(
        name="no_imported_functions",
        applies=_no_imports,
        describe=lambda v: (
            "No imported functions at all -- unusual for a working executable "
            "and typical of packed or obfuscated code."
        ),
    ),
    Rule(
        name="small_import_table",
        applies=_small_import_table,
        describe=lambda v: (
            f"Unusually small import table ({int(v['imported_function_count'])} "
            "functions) -- imports may be resolved at runtime by a packer stub."
        ),
    ),
    Rule(
        name="no_digital_signature",
        applies=_unsigned,
        describe=lambda v: (
            "No embedded digital signature. Weak signal on its own: this checks "
            "the PE's own certificate directory, and catalog-signed files -- "
            "which includes most Windows system binaries -- legitimately show "
            "nothing here."
        ),
    ),
    Rule(
        name="anomalous_section_count",
        applies=_anomalous_section_count,
        describe=lambda v: (
            f"Unusual section count ({int(v['number_of_sections'])}) -- most PE "
            "files have between 3 and 8."
        ),
    ),
    Rule(
        name="suspicious_api_imports",
        applies=_suspicious_apis,
        describe=lambda v: (
            f"{int(v['suspicious_api_import_count'])} import(s) matched the "
            "crypto / filesystem / recovery-sabotage / persistence keyword list."
        ),
    ),
)


def evaluate_rules(values: dict[str, float]) -> tuple[str, ...]:
    """Human-readable descriptions of every rule that fired, in RULES order.
    An empty result means no heuristic flagged anything -- which is not the
    same as "benign", and the UI must not present it that way."""
    return tuple(rule.describe(values) for rule in RULES if rule.applies(values))


def fired_rule_names(values: dict[str, float]) -> tuple[str, ...]:
    """The stable rule identifiers, for tests and any later aggregation that
    should not depend on wording."""
    return tuple(rule.name for rule in RULES if rule.applies(values))
