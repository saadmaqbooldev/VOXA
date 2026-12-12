"""Train/validation/test split strategy. Roadmap Chunk 3.1.

Three independent split scenarios over the same labelled row set (BODMAS
ransomware-vs-benign, per A-4 -- other_malware rows are excluded here, same as
training/data/inventory.py and docs/family_mapping.md):

  - random: stratified 70/15/15 on the binary label. The easy scenario; every
    other scenario is judged relative to it.
  - family: entire ransomware families held out to one split each, never split
    across train/val/test. The hard scenario -- measures generalisation to
    unseen ransomware families, which is what the roadmap actually claims (A-4).
  - temporal: globally sorted by timestamp, oldest 70% / next 15% / newest 15%.
    Reflects real deployment (train on the past, evaluate on the future) and is
    deliberately NOT stratified -- a real deployment isn't class-balanced either.

All three split on identity (SHA-256), not on features, so this runs from BODMAS's
metadata alone and does not need the raw binaries Phase 3 training will eventually
need (see docs/eda_report.md's documented gap). Dedup by SHA-256 happens before any
split is computed, so a row can never appear in more than one split by construction.

Run: python -m training.data.splits
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from training.data.inventory import load_bodmas

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "processed" / "splits"

# Recorded here, once, as the canonical seed for every split and fold in this
# project (roadmap Chunk 3.1 task 1: "a fixed seed recorded in config").
SPLIT_SEED = 42
N_CV_FOLDS = 5

TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15


def load_labeled_rows() -> pd.DataFrame:
    """BODMAS rows labelled ransomware (1) or benign (0), other_malware excluded,
    deduplicated by SHA-256."""
    df = load_bodmas()
    labeled = df[df["bodmas_label"].isin(["benign", "ransomware"])].copy()
    labeled["label"] = (labeled["bodmas_label"] == "ransomware").astype(int)

    before = len(labeled)
    labeled = labeled.drop_duplicates(subset="sha256", keep="first")
    dropped = before - len(labeled)
    if dropped:
        print(f"Dropped {dropped} duplicate SHA-256 rows before splitting.")

    return labeled.reset_index(drop=True)


def _class_proportions(df: pd.DataFrame, sha_list: list[str]) -> dict[str, float]:
    subset = df[df["sha256"].isin(sha_list)]
    if len(subset) == 0:
        return {"ransomware": 0.0, "benign": 0.0}
    counts = subset["label"].value_counts(normalize=True)
    return {
        "ransomware": float(counts.get(1, 0.0)),
        "benign": float(counts.get(0, 0.0)),
    }


def random_split(df: pd.DataFrame, seed: int = SPLIT_SEED) -> dict:
    """Stratified 70/15/15 on the binary label."""
    train_val, test = train_test_split(
        df, test_size=TEST_FRAC, stratify=df["label"], random_state=seed
    )
    val_frac_of_train_val = VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)
    train, val = train_test_split(
        train_val,
        test_size=val_frac_of_train_val,
        stratify=train_val["label"],
        random_state=seed,
    )

    splits = {
        "train": train["sha256"].tolist(),
        "val": val["sha256"].tolist(),
        "test": test["sha256"].tolist(),
    }

    # Validation criteria, asserted here rather than left to a caller: zero hash
    # overlap by construction (train_test_split partitions, never duplicates),
    # and class proportions within 1 percentage point of the full dataset across
    # every split -- this scenario is specifically the one that must hold that
    # tightly; family and temporal are expected to deviate.
    assert not (set(splits["train"]) & set(splits["val"]) & set(splits["test"]))
    overall = _class_proportions(df, df["sha256"].tolist())
    for name, sha_list in splits.items():
        prop = _class_proportions(df, sha_list)
        deviation = abs(prop["ransomware"] - overall["ransomware"])
        assert deviation <= 0.01, (
            f"random split '{name}' ransomware proportion {prop['ransomware']:.4f} "
            f"deviates from overall {overall['ransomware']:.4f} by more than 1pp"
        )

    return {
        "scenario": "random",
        "seed": seed,
        "splits": splits,
        "class_proportions": {name: _class_proportions(df, s) for name, s in splits.items()},
    }


def _greedy_family_assignment(family_sizes: dict[str, int]) -> dict[str, str]:
    """Assigns each family to train/val/test via a greedy largest-first heuristic:
    process families largest-to-smallest, each time placing the family in
    whichever split is currently furthest below its target share. This is a bin-
    packing approximation, not an exact solution -- with one family (gandcrab)
    holding 83% of all ransomware rows, no assignment of whole families to three
    splits can hit 70/15/15 exactly, and the actual achieved proportions are
    recorded in the output rather than silently assumed."""
    targets = {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC}
    total = sum(family_sizes.values())
    assigned_count = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}

    for family, size in sorted(family_sizes.items(), key=lambda kv: kv[1], reverse=True):
        # Deficit = how far below target (in absolute row count) each split
        # currently sits; assign to the split with the largest deficit.
        deficits = {split: targets[split] * total - assigned_count[split] for split in targets}
        chosen = max(deficits, key=lambda s: deficits[s])
        assignment[family] = chosen
        assigned_count[chosen] += size

    return assignment


def family_disjoint_split(df: pd.DataFrame, seed: int = SPLIT_SEED) -> dict:
    """Ransomware rows assigned by whole family (greedy bin-packing toward
    70/15/15); benign rows split by ordinary stratified random 70/15/15 (benign
    has no family concept to leak across splits)."""
    ransomware = df[df["label"] == 1]
    benign = df[df["label"] == 0]

    family_sizes = ransomware.groupby("family").size().to_dict()
    family_assignment = _greedy_family_assignment(family_sizes)

    ransomware_splits: dict[str, list[str]] = defaultdict(list)
    for _, row in ransomware.iterrows():
        split_name = family_assignment[row["family"]]
        ransomware_splits[split_name].append(row["sha256"])

    benign_train_val, benign_test = train_test_split(benign, test_size=TEST_FRAC, random_state=seed)
    benign_train, benign_val = train_test_split(
        benign_train_val, test_size=VAL_FRAC / (TRAIN_FRAC + VAL_FRAC), random_state=seed
    )
    benign_splits = {
        "train": benign_train["sha256"].tolist(),
        "val": benign_val["sha256"].tolist(),
        "test": benign_test["sha256"].tolist(),
    }

    splits = {
        name: list(ransomware_splits.get(name, [])) + benign_splits[name]
        for name in ("train", "val", "test")
    }

    # Zero hash overlap (disjoint by construction) and zero family overlap
    # (each family assigned to exactly one split) -- both asserted, not assumed.
    assert not (set(splits["train"]) & set(splits["val"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["val"]) & set(splits["test"]))
    families_by_split = {
        name: {f for f, assigned in family_assignment.items() if assigned == name}
        for name in ("train", "val", "test")
    }
    assert not (families_by_split["train"] & families_by_split["val"])
    assert not (families_by_split["train"] & families_by_split["test"])
    assert not (families_by_split["val"] & families_by_split["test"])

    return {
        "scenario": "family",
        "seed": seed,
        "splits": splits,
        "class_proportions": {name: _class_proportions(df, s) for name, s in splits.items()},
        "family_assignment": family_assignment,
        "note": (
            "Ransomware rows assigned by whole family via greedy bin-packing, not "
            "stratified random sampling -- gandcrab alone is 83% of all ransomware "
            "rows, so achieved proportions deviate substantially from 70/15/15. "
            "See class_proportions and family_assignment for the actual result."
        ),
    }


def temporal_split(df: pd.DataFrame) -> dict:
    """Globally sorted by timestamp: oldest 70% / next 15% / newest 15%.
    Deliberately not stratified by class -- a real deployment scenario isn't
    class-balanced across time either, and BODMAS's two classes have very
    different date ranges (see docs/eda_report.md), so this split's class
    proportions are expected to differ from the random split's and that
    difference is itself part of what it measures."""
    sorted_df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(sorted_df)
    train_end = int(n * TRAIN_FRAC)
    val_end = train_end + int(n * VAL_FRAC)

    splits = {
        "train": sorted_df.iloc[:train_end]["sha256"].tolist(),
        "val": sorted_df.iloc[train_end:val_end]["sha256"].tolist(),
        "test": sorted_df.iloc[val_end:]["sha256"].tolist(),
    }

    assert not (set(splits["train"]) & set(splits["val"]) & set(splits["test"]))

    boundaries = {
        "train_end_timestamp": str(sorted_df.iloc[train_end - 1]["timestamp"]),
        "val_end_timestamp": str(sorted_df.iloc[val_end - 1]["timestamp"]),
    }

    return {
        "scenario": "temporal",
        "splits": splits,
        "class_proportions": {name: _class_proportions(df, s) for name, s in splits.items()},
        "boundaries": boundaries,
    }


def five_fold_cv(train_sha_list: list[str], df: pd.DataFrame, seed: int = SPLIT_SEED) -> dict:
    """StratifiedKFold over the random split's training portion, for
    hyperparameter search and out-of-fold probabilities (Chunk 5.1's stacking
    ensemble). Returns sha256 -> fold index (0..N_CV_FOLDS-1)."""
    train_df = df[df["sha256"].isin(train_sha_list)].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)

    fold_assignment: dict[str, int] = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(train_df, train_df["label"])):
        for sha in train_df.iloc[val_idx]["sha256"]:
            fold_assignment[sha] = fold_idx

    fold_sizes = pd.Series(list(fold_assignment.values())).value_counts().sort_index()
    return {
        "n_folds": N_CV_FOLDS,
        "seed": seed,
        "fold_assignment": fold_assignment,
        "fold_sizes": {int(k): int(v) for k, v in fold_sizes.items()},
    }


def main() -> None:
    df = load_labeled_rows()
    n_ransomware = int(df["label"].sum())
    n_benign = int((df["label"] == 0).sum())
    print(f"Labeled rows: {len(df)} ({n_ransomware} ransomware, {n_benign} benign)")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat()

    random_result = random_split(df)
    random_result["created_at"] = created_at
    random_result["cv"] = five_fold_cv(random_result["splits"]["train"], df)
    (SPLITS_DIR / "random.json").write_text(json.dumps(random_result, indent=2))
    print("random split:", random_result["class_proportions"])

    family_result = family_disjoint_split(df)
    family_result["created_at"] = created_at
    (SPLITS_DIR / "family.json").write_text(json.dumps(family_result, indent=2))
    print("family split:", family_result["class_proportions"])

    temporal_result = temporal_split(df)
    temporal_result["created_at"] = created_at
    (SPLITS_DIR / "temporal.json").write_text(json.dumps(temporal_result, indent=2))
    print("temporal split:", temporal_result["class_proportions"])

    print(f"\nWrote 3 split files to {SPLITS_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
