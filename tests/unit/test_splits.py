import pandas as pd
import pytest

from training.data.splits import (
    family_disjoint_split,
    five_fold_cv,
    random_split,
    temporal_split,
)


def _synthetic_dataset(
    n_benign: int = 400, n_ransomware: int = 100, n_families: int = 5
) -> pd.DataFrame:
    """A small, fast synthetic stand-in for the real BODMAS-derived dataframe,
    with the same columns splits.py actually reads: sha256, label, family,
    timestamp."""
    rows = []
    for i in range(n_benign):
        rows.append(
            {
                "sha256": f"benign_{i:04d}",
                "label": 0,
                "family": None,
                "timestamp": pd.Timestamp("2019-01-01") + pd.Timedelta(days=i),
            }
        )
    families = [f"family_{j}" for j in range(n_families)]
    for i in range(n_ransomware):
        rows.append(
            {
                "sha256": f"ransomware_{i:04d}",
                "label": 1,
                "family": families[i % n_families],
                "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
            }
        )
    return pd.DataFrame(rows)


def test_random_split_has_zero_hash_overlap():
    df = _synthetic_dataset()
    result = random_split(df, seed=1)
    train, val, test = (set(result["splits"][k]) for k in ("train", "val", "test"))
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_random_split_covers_every_row_exactly_once():
    df = _synthetic_dataset()
    result = random_split(df, seed=1)
    all_sha = result["splits"]["train"] + result["splits"]["val"] + result["splits"]["test"]
    assert sorted(all_sha) == sorted(df["sha256"].tolist())


def test_random_split_class_proportions_within_one_point_of_overall():
    df = _synthetic_dataset()
    result = random_split(df, seed=1)
    overall_ratio = df["label"].mean()
    for name in ("train", "val", "test"):
        assert abs(result["class_proportions"][name]["ransomware"] - overall_ratio) <= 0.01


def test_random_split_is_reproducible_from_seed():
    df = _synthetic_dataset()
    r1 = random_split(df, seed=7)
    r2 = random_split(df, seed=7)
    assert r1["splits"] == r2["splits"]


def test_random_split_different_seeds_produce_different_splits():
    df = _synthetic_dataset()
    r1 = random_split(df, seed=1)
    r2 = random_split(df, seed=2)
    assert r1["splits"]["test"] != r2["splits"]["test"]


def test_family_split_has_zero_family_overlap():
    df = _synthetic_dataset()
    result = family_disjoint_split(df, seed=1)
    df_indexed = df.set_index("sha256")

    families_by_split = {}
    for name in ("train", "val", "test"):
        shas = result["splits"][name]
        families = set(df_indexed.loc[shas, "family"].dropna())
        families_by_split[name] = families

    assert not (families_by_split["train"] & families_by_split["val"])
    assert not (families_by_split["train"] & families_by_split["test"])
    assert not (families_by_split["val"] & families_by_split["test"])


def test_family_split_has_zero_hash_overlap():
    df = _synthetic_dataset()
    result = family_disjoint_split(df, seed=1)
    train, val, test = (set(result["splits"][k]) for k in ("train", "val", "test"))
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_family_split_covers_every_row_exactly_once():
    df = _synthetic_dataset()
    result = family_disjoint_split(df, seed=1)
    all_sha = result["splits"]["train"] + result["splits"]["val"] + result["splits"]["test"]
    assert sorted(all_sha) == sorted(df["sha256"].tolist())


def test_family_split_dominant_family_isolated_to_one_split():
    # One family holding 80% of all ransomware rows -- mirrors BODMAS's real
    # gandcrab dominance (83%). It must land in exactly one split.
    rows = []
    for i in range(400):
        rows.append(
            {"sha256": f"b{i}", "label": 0, "family": None, "timestamp": pd.Timestamp("2019-01-01")}
        )
    for i in range(80):
        rows.append(
            {
                "sha256": f"dom{i}",
                "label": 1,
                "family": "dominant",
                "timestamp": pd.Timestamp("2020-01-01"),
            }
        )
    for i in range(20):
        rows.append(
            {
                "sha256": f"small{i}",
                "label": 1,
                "family": f"small_{i}",
                "timestamp": pd.Timestamp("2020-01-01"),
            }
        )
    df = pd.DataFrame(rows)

    result = family_disjoint_split(df, seed=1)
    dominant_split = result["family_assignment"]["dominant"]
    # Every "dom*" row must be in that same split, none in the others.
    for name in ("train", "val", "test"):
        dom_in_split = sum(1 for sha in result["splits"][name] if sha.startswith("dom"))
        if name == dominant_split:
            assert dom_in_split == 80
        else:
            assert dom_in_split == 0


def test_temporal_split_has_zero_hash_overlap():
    df = _synthetic_dataset()
    result = temporal_split(df)
    train, val, test = (set(result["splits"][k]) for k in ("train", "val", "test"))
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_temporal_split_train_is_strictly_older_than_test():
    df = _synthetic_dataset()
    result = temporal_split(df)
    df_indexed = df.set_index("sha256")
    max_train_ts = df_indexed.loc[result["splits"]["train"], "timestamp"].max()
    min_test_ts = df_indexed.loc[result["splits"]["test"], "timestamp"].min()
    assert max_train_ts <= min_test_ts


def test_temporal_split_covers_every_row_exactly_once():
    df = _synthetic_dataset()
    result = temporal_split(df)
    all_sha = result["splits"]["train"] + result["splits"]["val"] + result["splits"]["test"]
    assert sorted(all_sha) == sorted(df["sha256"].tolist())


def test_five_fold_cv_covers_training_rows_exactly_once():
    df = _synthetic_dataset()
    random_result = random_split(df, seed=1)
    train_sha = random_result["splits"]["train"]

    cv = five_fold_cv(train_sha, df, seed=1)
    assert set(cv["fold_assignment"].keys()) == set(train_sha)
    assert set(cv["fold_assignment"].values()) == {0, 1, 2, 3, 4}


def test_five_fold_cv_is_reproducible_from_seed():
    df = _synthetic_dataset()
    random_result = random_split(df, seed=1)
    train_sha = random_result["splits"]["train"]

    cv1 = five_fold_cv(train_sha, df, seed=3)
    cv2 = five_fold_cv(train_sha, df, seed=3)
    assert cv1["fold_assignment"] == cv2["fold_assignment"]


def test_random_split_raises_on_insufficient_rows_for_stratification():
    # Too few ransomware rows to stratify into three non-empty splits.
    df = _synthetic_dataset(n_benign=400, n_ransomware=1, n_families=1)
    with pytest.raises(ValueError):
        random_split(df, seed=1)
