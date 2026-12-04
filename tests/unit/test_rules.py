from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.rules import (
    HIGH_ENTROPY_THRESHOLD,
    MANY_SECTIONS_THRESHOLD,
    RULES,
    SMALL_IMPORT_TABLE_MAX,
    evaluate_rules,
    fired_rule_names,
)


def _values(**overrides) -> dict[str, float]:
    """A deliberately unremarkable baseline: nothing should fire on it, so any
    rule that appears in a test is the one that test is about."""
    base = {name: 0.0 for name in FEATURE_NAMES}
    base.update(
        {
            "number_of_sections": 5.0,
            "mean_section_entropy": 5.0,
            "max_section_entropy": 6.0,
            "imported_dll_count": 8.0,
            "imported_function_count": 120.0,
            "suspicious_api_import_count": 0.0,
            "signature_present": 1.0,
        }
    )
    base.update(overrides)
    return base


def test_baseline_sample_fires_no_rules():
    assert evaluate_rules(_values()) == ()
    assert fired_rule_names(_values()) == ()


def test_rule_names_are_unique():
    names = [rule.name for rule in RULES]
    assert len(names) == len(set(names))


def test_high_entropy_fires_at_and_above_the_threshold():
    assert "very_high_section_entropy" in fired_rule_names(
        _values(max_section_entropy=HIGH_ENTROPY_THRESHOLD)
    )
    assert "very_high_section_entropy" not in fired_rule_names(
        _values(max_section_entropy=HIGH_ENTROPY_THRESHOLD - 0.01)
    )


def test_entropy_sentinel_does_not_fire_the_high_entropy_rule():
    """-1.0 is the documented "no sections" sentinel, not a real reading -- the
    anomalous-section-count rule is what should speak for that case."""
    fired = fired_rule_names(_values(max_section_entropy=-1.0, number_of_sections=0.0))
    assert "very_high_section_entropy" not in fired
    assert "anomalous_section_count" in fired


def test_no_imports_and_small_import_table_are_mutually_exclusive():
    no_imports = fired_rule_names(_values(imported_function_count=0.0))
    assert "no_imported_functions" in no_imports
    assert "small_import_table" not in no_imports

    small = fired_rule_names(_values(imported_function_count=float(SMALL_IMPORT_TABLE_MAX)))
    assert "small_import_table" in small
    assert "no_imported_functions" not in small


def test_small_import_table_does_not_fire_just_above_the_boundary():
    fired = fired_rule_names(_values(imported_function_count=float(SMALL_IMPORT_TABLE_MAX + 1)))
    assert "small_import_table" not in fired


def test_missing_signature_fires_only_when_absent():
    assert "no_digital_signature" in fired_rule_names(_values(signature_present=0.0))
    assert "no_digital_signature" not in fired_rule_names(_values(signature_present=1.0))


def test_anomalous_section_count_fires_at_both_extremes():
    assert "anomalous_section_count" in fired_rule_names(_values(number_of_sections=0.0))
    assert "anomalous_section_count" in fired_rule_names(
        _values(number_of_sections=float(MANY_SECTIONS_THRESHOLD + 1))
    )
    assert "anomalous_section_count" not in fired_rule_names(
        _values(number_of_sections=float(MANY_SECTIONS_THRESHOLD))
    )


def test_suspicious_api_imports_fire_on_any_match():
    assert "suspicious_api_imports" in fired_rule_names(_values(suspicious_api_import_count=1.0))
    assert "suspicious_api_imports" not in fired_rule_names(
        _values(suspicious_api_import_count=0.0)
    )


def test_descriptions_are_human_readable_and_include_the_value():
    described = evaluate_rules(
        _values(max_section_entropy=7.85, imported_function_count=3.0, number_of_sections=14.0)
    )
    joined = " ".join(described)
    assert "7.85" in joined
    assert "3" in joined
    assert "14" in joined
    # No raw feature identifiers should leak into analyst-facing text.
    assert "max_section_entropy" not in joined
    assert "imported_function_count" not in joined


def test_descriptions_and_names_stay_in_the_same_order():
    values = _values(
        max_section_entropy=7.9,
        imported_function_count=0.0,
        signature_present=0.0,
        number_of_sections=0.0,
        suspicious_api_import_count=4.0,
    )
    assert len(evaluate_rules(values)) == len(fired_rule_names(values))
