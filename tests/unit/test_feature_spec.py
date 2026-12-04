from voxa.core.features.spec import FEATURE_COUNT, FEATURE_METADATA, FEATURE_NAMES


def test_feature_count_is_23():
    assert len(FEATURE_NAMES) == 23
    assert FEATURE_COUNT == 23


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_metadata_order_matches_names():
    assert tuple(m.name for m in FEATURE_METADATA) == FEATURE_NAMES


def test_frozen_order_matches_feature_spec_doc():
    # This is the exact order documented in docs/feature_spec.md's table.
    # If this test needs to change, feature_spec.md must change with it,
    # and only before Phase 3 training begins.
    expected = (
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
    assert FEATURE_NAMES == expected
