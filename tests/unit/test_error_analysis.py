import numpy as np
import pandas as pd

from training.evaluation.error_analysis import (
    build_error_meta,
    entropy_bucket,
    error_rate_by_group,
    find_weakest_segment,
    label_errors,
    segment_mask,
    size_bucket,
)


def _synthetic_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "avclass": rng.choice(["fam_a", "fam_b", "fam_c"], size=n),
            "number_of_sections": rng.integers(1, 8, size=n),
            "size_of_code": rng.uniform(1_000, 2_000_000, size=n),
            "max_section_entropy": rng.uniform(0, 8, size=n),
        }
    )


def test_build_error_meta_selects_expected_columns():
    frame = _synthetic_frame()
    meta = build_error_meta(frame)
    assert list(meta.columns) == [
        "avclass",
        "number_of_sections",
        "size_of_code",
        "max_section_entropy",
    ]


def test_label_errors_classifies_all_four_confusion_cells():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    labels = label_errors(y_true, y_pred)
    assert list(labels) == ["correct", "false_positive", "false_negative", "correct"]


def test_size_bucket_and_entropy_bucket_are_deterministic():
    sizes = pd.Series([10_000, 100_000, 500_000, 5_000_000])
    buckets = size_bucket(sizes)
    assert list(buckets) == ["<50KB", "50-200KB", "200KB-1MB", ">1MB"]

    entropies = pd.Series([2.0, 7.5])
    ent_buckets = entropy_bucket(entropies)
    assert list(ent_buckets) == ["low_entropy(<7.0)", "high_entropy(>=7.0)"]


def test_error_rate_by_group_drops_small_groups():
    meta = _synthetic_frame(n=50)
    error_type = np.array(["false_negative"] * 5 + ["correct"] * 45)
    table = error_rate_by_group(meta, error_type, "packing_proxy", min_group_size=100)
    assert table.empty


def test_find_weakest_segment_flags_a_deliberately_bad_group():
    # Build data where every "fam_x" row is a false negative and every other
    # row is correct -- fam_x's group should surface as the weakest segment.
    n_bad, n_good = 20, 200
    meta = pd.DataFrame(
        {
            "avclass": ["fam_x"] * n_bad + ["fam_y"] * n_good,
            "number_of_sections": [3] * (n_bad + n_good),
            "size_of_code": [100_000] * (n_bad + n_good),
            "max_section_entropy": [5.0] * (n_bad + n_good),
        }
    )
    error_type = np.array(["false_negative"] * n_bad + ["correct"] * n_good)

    segment = find_weakest_segment(meta, error_type, min_group_size=10)
    assert segment is not None
    assert segment["dimension"] == "avclass"
    assert segment["value"] == "fam_x"
    assert segment["error_rate"] == 1.0


def test_segment_mask_matches_the_same_grouping_definition():
    meta = _synthetic_frame()
    mask = segment_mask(meta, "packing_proxy", f"high_entropy(>={7.0})")
    expected = meta["max_section_entropy"] >= 7.0
    assert (mask == expected.to_numpy()).all()
