"""Unit tests for training/research/dataset.py (fix-plan Phase 3, splits).

Synthetic frames only. The properties under test are the ones that cannot be checked by
looking at a result later: that partitions are disjoint, that no scenario quietly stops
being what its name says, and that the test partition is never involved in a choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.research import dataset as mod
from training.research.dataset import SplitNotPossible
from voxa.core.features.spec import FEATURE_NAMES


def make_frame(
    benign: int = 600,
    families: dict[str, int] | None = None,
    months: list[str] | None = None,
    holdout: tuple[str, ...] = (),
) -> pd.DataFrame:
    # `is None`, not `or`: an empty dict is a legitimate request for a frame with no
    # ransomware rows, which is exactly what the refusal tests need.
    families = {"big": 120, "mid": 40, "small": 12, "tiny": 4} if families is None else families
    rows = []
    rng = np.random.default_rng(0)
    for _ in range(benign):
        rows.append({"label": 0, "avclass": None, "appeared": "2018-01"})
    for family, count in families.items():
        for _ in range(count):
            rows.append({"label": 1, "avclass": family, "appeared": "2018-01"})
    frame = pd.DataFrame(rows)
    for name in FEATURE_NAMES:
        frame[name] = rng.uniform(0, 100, size=len(frame))
    if months:
        frame["appeared"] = [months[i % len(months)] for i in range(len(frame))]
    frame["partition_role"] = np.where(
        (frame["label"] == 1) & frame["avclass"].isin(holdout),
        "unseen_family_test",
        "pool",
    )
    return frame


# -------------------------------------------------------------- disjointness


@pytest.mark.parametrize("scenario", ["random", "family", "unseen_family"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_scenario_and_seed_partitions_without_overlap(scenario, seed):
    frame = make_frame(holdout=("small", "tiny"))
    partition = mod.build(frame, scenario, seed)
    everything = np.concatenate([partition.train, partition.val_a, partition.val_b, partition.test])
    assert len(everything) == len(np.unique(everything))


def test_a_partition_with_an_overlap_is_rejected_on_construction():
    """The one error that cannot be caught downstream: a leaked row shows up as a better
    number, not as a failure."""
    with pytest.raises(SplitNotPossible, match="appear in both"):
        mod.Partition("bad", 0, np.array([0, 1]), np.array([1]), np.array([2]), np.array([3]))


def test_random_split_covers_every_row_exactly_once():
    frame = make_frame()
    partition = mod.build(frame, "random", 0)
    everything = np.sort(
        np.concatenate([partition.train, partition.val_a, partition.val_b, partition.test])
    )
    assert np.array_equal(everything, np.arange(len(frame)))


# --------------------------------------------------- the two validation halves


@pytest.mark.parametrize("scenario", ["random", "family", "unseen_family"])
def test_the_validation_halves_are_disjoint_and_roughly_equal(scenario):
    frame = make_frame(holdout=("small", "tiny"))
    partition = mod.build(frame, scenario, 0)
    assert np.intersect1d(partition.val_a, partition.val_b).size == 0
    assert abs(len(partition.val_a) - len(partition.val_b)) <= 1
    assert len(partition.val) == len(partition.val_a) + len(partition.val_b)


def test_both_validation_halves_carry_positives_so_calibration_is_possible():
    frame = make_frame()
    partition = mod.build(frame, "random", 0)
    labels = frame["label"].to_numpy()
    assert labels[partition.val_a].sum() > 0
    assert labels[partition.val_b].sum() > 0


# ------------------------------------------------------- stratification / 60-20-20


def test_random_split_is_stratified_and_sixty_twenty_twenty():
    frame = make_frame(benign=1000, families={"a": 100})
    partition = mod.build(frame, "random", 0)
    labels = frame["label"].to_numpy()
    rate = labels.mean()
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        assert labels[index].mean() == pytest.approx(rate, abs=0.02), name
    assert len(partition.train) / len(frame) == pytest.approx(0.60, abs=0.01)
    assert len(partition.test) / len(frame) == pytest.approx(0.20, abs=0.01)
    assert len(partition.val) / len(frame) == pytest.approx(0.20, abs=0.01)


# ------------------------------------------------------------- family disjointness


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_no_ransomware_family_spans_two_partitions(seed):
    frame = make_frame(families={"a": 100, "b": 60, "c": 30, "d": 20, "e": 10, "f": 5})
    partition = mod.build(frame, "family", seed)
    families = frame["avclass"].to_numpy()
    labels = frame["label"].to_numpy()
    seen: dict[str, str] = {}
    for name in ("train", "val_a", "val_b", "test"):
        index = getattr(partition, name)
        where = "val" if name.startswith("val") else name
        for family in set(families[index][labels[index] == 1]):
            assert seen.setdefault(family, where) == where, f"{family} spans partitions"


def test_the_largest_family_is_placed_seed_independently():
    """With 92% of this corpus in three families, letting the biggest one move with the
    seed would make five seeds measure the position of one family rather than five
    samples of one experiment."""
    sizes = pd.Series({"huge": 3370, "big": 1037, "mid": 519, "small": 20, "tiny": 5})
    placements = {mod.assign_families(sizes, seed)[0]["huge"] for seed in range(5)}
    assert placements == {"train"}


def test_small_families_do_vary_with_the_seed():
    sizes = pd.Series({f"f{i}": 10 for i in range(12)})
    assignments = {tuple(sorted(mod.assign_families(sizes, seed)[0].items())) for seed in range(5)}
    assert len(assignments) > 1


def test_families_vary_with_the_seed_even_when_no_two_sizes_are_equal():
    """The regression test for a real bug. The first version of `assign_families` took
    families in descending size and broke only *ties* with the seed -- so on a corpus
    where every family has a distinct row count, all five seeds produced identical
    splits. "Mean +/- SD over five seeds" would then have reported one number five times
    with SD exactly 0: the appearance of replication with none of the substance.

    The real counts from `docs/ransomware_dataset.md`, where exactly one pair ties.
    """
    sizes = pd.Series(
        {
            "wannacry": 3370,
            "gandcrab": 1037,
            "cerber": 519,
            "gandcrypt": 217,
            "petya": 118,
            "crysis": 21,
            "jigsaw": 16,
            "xorist": 15,
            "ryuk": 12,
            "locky": 11,
            "reveton": 4,
            "tescrypt": 2,
            "stop": 2,
        }
    )
    assignments = {tuple(sorted(mod.assign_families(sizes, seed)[0].items())) for seed in range(5)}
    assert len(assignments) > 1, "all five seeds produced the same family assignment"


def test_the_family_split_itself_differs_across_seeds():
    """Checked at the partition level, not just the assignment: the sizes of a
    stratified split are deterministic, so identical sizes across seeds prove nothing
    either way and only membership settles it."""
    frame = make_frame(families={"a": 300, "b": 90, "c": 40, "d": 20, "e": 9, "f": 3})
    members = {tuple(mod.build(frame, "family", seed).test.tolist()) for seed in range(5)}
    assert len(members) > 1


def test_the_random_split_differs_across_seeds_despite_identical_sizes():
    """Stratification fixes every partition's size and class count regardless of seed,
    so the five random seeds are only genuine replication if the *membership* moves."""
    frame = make_frame(benign=500, families={"a": 100})
    trains = {tuple(mod.build(frame, "random", seed).train.tolist()) for seed in range(5)}
    assert len(trains) == 5


def test_a_dominant_family_cannot_monopolise_the_training_partition():
    """The second regression test for a real bug. `wannacry` holds 3,370 of 5,344
    ransomware rows -- more than train's 60% target by itself -- so pure row-balancing
    placed it in train and never chose train again: the family-disjoint scenario trained
    on exactly one family, which measures nothing about generalisation across families.
    """
    sizes = pd.Series(
        {
            "wannacry": 3370,
            "gandcrab": 1037,
            "cerber": 519,
            "gandcrypt": 217,
            "petya": 118,
            "crysis": 21,
            "jigsaw": 16,
            "xorist": 15,
            "ryuk": 12,
            "locky": 11,
            "reveton": 4,
            "tescrypt": 2,
            "stop": 2,
        }
    )
    for seed in range(5):
        _, notes = mod.assign_families(sizes, seed)
        for part, count in notes["families_per_partition"].items():
            assert count >= mod.MIN_FAMILIES_PER_PARTITION, f"seed {seed} {part}: {count}"


def test_the_family_count_floor_yields_to_a_corpus_with_too_few_families():
    """Four families cannot give three partitions three each. The floor must degrade,
    not deadlock or lose a family."""
    sizes = pd.Series({"a": 100, "b": 50, "c": 20, "d": 10})
    assignment, notes = mod.assign_families(sizes, 0)
    assert len(assignment) == 4
    assert sum(notes["families_per_partition"].values()) == 4


def test_notes_report_the_dominant_family_share_per_partition():
    """A family count of 3 means little when one of the three is 99% of the rows, so the
    share is reported alongside the count."""
    sizes = pd.Series({"huge": 3370, "tiny1": 2, "tiny2": 2, "big": 1037, "mid": 519})
    _, notes = mod.assign_families(sizes, 0)
    shares = notes["dominant_family_share"]
    assert set(shares) == {"train", "val", "test"}
    assert all(0.0 <= v <= 1.0 for v in shares.values())
    assert max(shares.values()) > 0.5


def test_family_notes_record_how_many_families_each_partition_got():
    """Reported because on this corpus it is the finding: the dominant family takes a
    whole partition by itself, so a partition can hold exactly one family."""
    sizes = pd.Series({"huge": 3370, "big": 1037, "mid": 519})
    _, notes = mod.assign_families(sizes, 0)
    assert sum(notes["families_per_partition"].values()) == 3
    assert notes["deterministically_placed"] == ["huge"]


def test_family_assignment_records_the_realised_shares():
    """Exact 60/20/20 is impossible with whole families, so the imbalance is reported
    rather than hidden."""
    sizes = pd.Series({"huge": 3370, "big": 1037, "mid": 519})
    _, notes = mod.assign_families(sizes, 0)
    assert set(notes["realised_shares"]) == {"train", "val", "test"}
    assert sum(notes["ransomware_rows_per_partition"].values()) == int(sizes.sum())
    assert notes["largest_family"] == "huge"


def test_family_split_without_positives_is_refused():
    frame = make_frame(benign=50, families={})
    with pytest.raises(SplitNotPossible, match="needs ransomware rows"):
        mod.build(frame, "family", 0)


# ----------------------------------------------------------------- temporal


def test_temporal_uses_only_months_carrying_both_classes():
    frame = make_frame(benign=60, families={"a": 60})
    # 2006-01 benign only; 2018-01..2018-04 both classes
    frame["appeared"] = "2018-01"
    frame.loc[frame.index[:30], "appeared"] = "2006-01"  # benign-only month
    both = ["2018-01", "2018-02", "2018-03", "2018-04"]
    mixed = frame.index[frame["appeared"] == "2018-01"]
    for offset, idx in enumerate(mixed):
        frame.loc[idx, "appeared"] = both[offset % len(both)]

    assert mod.usable_months(frame) == both
    partition = mod.build(frame, "temporal", 0)
    appeared = frame["appeared"].to_numpy()
    assert "2006-01" not in set(appeared[partition.train])
    assert partition.notes["months_dropped_single_class"] >= 1


def test_temporal_train_months_all_precede_test_months():
    frame = make_frame(
        benign=400, families={"a": 400}, months=[f"2018-{m:02d}" for m in range(1, 11)]
    )
    partition = mod.build(frame, "temporal", 0)
    notes = partition.notes
    assert max(notes["train_months"]) < min(notes["val_months"])
    assert max(notes["val_months"]) < min(notes["test_months"])


def test_temporal_refuses_when_too_few_months_have_both_classes():
    frame = make_frame(benign=50, families={"a": 50}, months=["2018-01", "2018-02"])
    with pytest.raises(SplitNotPossible, match="at least 3 months"):
        mod.build(frame, "temporal", 0)


def test_temporal_is_built_once_rather_than_five_times():
    """It has no random component beyond the validation halving, so five runs would
    report one number five times as if they were five measurements."""
    frame = make_frame(
        benign=400, families={"a": 400}, months=[f"2018-{m:02d}" for m in range(1, 11)]
    )
    scenarios = [p.scenario for p in mod.iter_partitions(frame, ("temporal",), (0, 1, 2, 3, 4))]
    assert scenarios == ["temporal"]


# ------------------------------------------------------------ unseen families


def test_unseen_family_test_contains_only_the_held_out_families():
    frame = make_frame(holdout=("small", "tiny"))
    partition = mod.build(frame, "unseen_family", 0)
    labels = frame["label"].to_numpy()
    families = frame["avclass"].to_numpy()
    test_families = set(families[partition.test][labels[partition.test] == 1])
    assert test_families == {"small", "tiny"}
    for name in ("train", "val_a", "val_b"):
        index = getattr(partition, name)
        trained_on = set(families[index][labels[index] == 1])
        assert trained_on.isdisjoint({"small", "tiny"})


def test_unseen_family_test_also_carries_benign_rows():
    """The fix plan: held-out families "scored together with the benign test rows" -- a
    test set of positives only cannot produce a false-positive rate."""
    frame = make_frame(holdout=("small",))
    partition = mod.build(frame, "unseen_family", 0)
    labels = frame["label"].to_numpy()
    assert (labels[partition.test] == 0).sum() > 0
    assert partition.notes["benign_test_rows"] > 0


def test_unseen_family_held_out_set_does_not_move_with_the_seed():
    frame = make_frame(holdout=("small", "tiny"))
    sets = []
    for seed in range(5):
        partition = mod.build(frame, "unseen_family", seed)
        labels = frame["label"].to_numpy()
        families = frame["avclass"].to_numpy()
        sets.append(frozenset(families[partition.test][labels[partition.test] == 1]))
    assert len(set(sets)) == 1


def test_unseen_family_without_a_tagged_holdout_is_refused():
    frame = make_frame(holdout=())
    with pytest.raises(SplitNotPossible, match="unseen_family_test"):
        mod.build(frame, "unseen_family", 0)


# --------------------------------------------------------------- loading / sample


def test_load_table_rejects_a_table_missing_columns(tmp_path):
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"label": [0, 1]}).to_parquet(path, index=False)
    with pytest.raises(SplitNotPossible, match="missing expected columns"):
        mod.load_table(path)


def test_sampling_keeps_both_classes_and_every_family(tmp_path):
    """A prefix sample of this table would be almost entirely benign, so a sampled run
    has to still exercise the family scenarios."""
    frame = make_frame(benign=5000, families={"a": 300, "b": 50, "c": 10, "d": 2})
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False)
    sampled = mod.load_table(path, sample=500)
    assert len(sampled) <= 600
    assert (sampled["label"] == 1).sum() > 0
    assert set(sampled.loc[sampled["label"] == 1, "avclass"]) == {"a", "b", "c", "d"}


def test_sampling_is_a_no_op_when_the_table_is_already_small(tmp_path):
    frame = make_frame(benign=20, families={"a": 5})
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False)
    assert len(mod.load_table(path, sample=10_000)) == len(frame)


# ------------------------------------------------------------------ reporting


def test_summarise_records_sizes_class_counts_and_families():
    frame = make_frame(holdout=("tiny",))
    summary = mod.summarise(frame, ("random", "family"), (0, 1))
    assert summary["table_class_counts"]["ransomware"] == int((frame["label"] == 1).sum())
    assert len(summary["partitions"]) == 4
    first = summary["partitions"][0]
    for name in ("train", "val_a", "val_b", "test"):
        assert first[name]["rows"] == first[name]["benign"] + first[name]["ransomware"]
    assert "families" in first["train"]


def test_summarise_records_a_failure_instead_of_raising():
    frame = make_frame(holdout=())
    summary = mod.summarise(frame, ("unseen_family",), (0,))
    assert summary["partitions"] == []
    assert summary["failures"][0]["scenario"] == "unseen_family"


def test_unknown_scenario_is_refused():
    with pytest.raises(SplitNotPossible, match="unknown scenario"):
        mod.build(make_frame(), "nonsense", 0)
