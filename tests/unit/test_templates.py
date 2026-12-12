from voxa.core.explanations.templates import FEATURE_DISPLAY, build_sentence
from voxa.core.features.spec import FEATURE_NAMES


def test_feature_display_covers_all_23_features():
    assert set(FEATURE_DISPLAY.keys()) == set(FEATURE_NAMES)


def test_build_sentence_covers_every_feature_without_crashing():
    for name in FEATURE_NAMES:
        sentence = build_sentence(name, value=10.0, direction="increases", median=5.0)
        assert isinstance(sentence, str)
        assert len(sentence) > 0


def test_entropy_sentinel_negative_value_is_flagged_as_missing():
    sentence = build_sentence("max_section_entropy", value=-1.0, direction="decreases", median=3.0)
    assert "could not be computed" in sentence


def test_boolean_feature_present_vs_absent_wording():
    present = build_sentence("signature_present", value=1.0, direction="decreases", median=1.0)
    absent = build_sentence("signature_present", value=0.0, direction="increases", median=1.0)
    assert "is present" in present
    assert "is absent" in absent


def test_size_feature_uses_human_readable_units():
    sentence = build_sentence("size_of_code", value=5_000_000, direction="increases", median=1_000)
    assert "MB" in sentence
