"""The four split scenarios for fix-plan Phase 3, over the Phase 1 ransomware table.

Every scenario yields the **same four partitions**, and the reason there are four rather
than three is the fix plan's hardest constraint:

> The test partition must never influence any choice: no hyperparameter choice, no
> calibration, no threshold, no ensemble weight, no feature decision. Use the validation
> split for these. Use separate validation halves where one step's output feeds another.

Calibration fits a calibrator *on* data; threshold tuning and ensemble-weight selection
then consume the calibrated scores. Doing both on one validation set means the threshold
is tuned on scores from a calibrator that has already seen those exact rows, which
flatters the operating point. So validation is split once into disjoint halves:

  - **val_a** — fit the calibrators, and choose isotonic vs sigmoid by Brier score.
  - **val_b** — tune the ensemble weight, the stacking meta-model, and every threshold.
  - **test** — scored once, never consulted.

`training/evaluation/evaluate.py::evaluate_model` does *not* do this (it calibrates and
tunes the threshold on the same `X_val`), which is why this package exists rather than
extending it.

The four scenarios:

  - **random** — stratified 60/20/20 on the label. The easy case; everything else is read
    relative to it.
  - **family** — no ransomware family appears in more than one partition. Benign rows have
    no family, so they are split at random. Measures generalisation to families the model
    has never seen.
  - **temporal** — train on earlier `appeared` months, test on later ones, restricted to
    months carrying **both** classes. `docs/limitations.md` §4 documents why that
    restriction is necessary rather than optional: EMBER's `train_features_0` prefix is
    entirely benign and dated 2006-2010, so most months hold one class only and a naive
    chronological cut produces a test set that is mostly positives.
  - **unseen_family** — trains on the pool only (the families Phase 1 tagged
    `partition_role == "pool"`) and tests on the held-out families together with benign
    test rows. This is the one scenario where the test partition is fixed in advance by
    the data rather than by a seed.

Run:
    python -m training.research.dataset
    python -m training.research.dataset --seeds 0 --sample 20000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from voxa.core.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_PATH = REPO_ROOT / "data" / "processed" / f"ember_ransomware_v{FEATURE_SPEC_VERSION}.parquet"
REPORT_DIR = REPO_ROOT / "reports" / "research"

#: 60/20/20, with validation halved into the two disjoint roles described above.
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20

SCENARIOS = ("random", "family", "temporal", "unseen_family")

#: Seeds the fix plan fixes for the random and family scenarios.
SEEDS = (0, 1, 2, 3, 4)


class SplitNotPossible(RuntimeError):
    """Raised when a scenario cannot be built from the data at hand -- a sample too
    small to contain both classes, or a temporal split with fewer than three usable
    months. Raised rather than silently degraded: a split that quietly stopped being
    what its name says is exactly how an unearned result gets published.
    """


@dataclass
class Partition:
    """Row positions (not labels) for one scenario at one seed.

    Positional indices into the frame the split was built from, so the caller controls
    materialisation and nothing here holds a copy of a 340,000-row table.
    """

    scenario: str
    seed: int
    train: np.ndarray
    val_a: np.ndarray
    val_b: np.ndarray
    test: np.ndarray
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verify_disjoint()

    def verify_disjoint(self) -> None:
        """No row may appear in two partitions. Checked on construction, for every
        scenario and every seed, because this is the one error that cannot be detected
        downstream -- a leaked row shows up as a better number, not as a failure.
        """
        parts = {
            "train": self.train,
            "val_a": self.val_a,
            "val_b": self.val_b,
            "test": self.test,
        }
        names = list(parts)
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                overlap = np.intersect1d(parts[left], parts[right])
                if overlap.size:
                    raise SplitNotPossible(
                        f"{self.scenario} seed {self.seed}: {overlap.size} row(s) appear in "
                        f"both {left} and {right}. A split must partition, not sample."
                    )

    @property
    def val(self) -> np.ndarray:
        """Both halves together, for reporting only. Never fit anything on this."""
        return np.concatenate([self.val_a, self.val_b])

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "val_a": len(self.val_a),
            "val_b": len(self.val_b),
            "test": len(self.test),
        }

    def describe(self, frame: pd.DataFrame) -> dict:
        """Exact sizes and class counts per partition, which the fix plan requires be
        recorded for every scenario."""
        out: dict = {"scenario": self.scenario, "seed": self.seed, "notes": self.notes}
        for name in ("train", "val_a", "val_b", "test"):
            index = getattr(self, name)
            labels = frame["label"].to_numpy()[index]
            positives = int((labels == 1).sum())
            out[name] = {
                "rows": int(len(index)),
                "ransomware": positives,
                "benign": int((labels == 0).sum()),
                "positive_rate": float(positives / len(index)) if len(index) else 0.0,
                "families": sorted(
                    str(f)
                    for f in pd.unique(frame["avclass"].to_numpy()[index])
                    if isinstance(f, str) and f
                ),
            }
        return out


# ------------------------------------------------------------------------ loading


def load_table(path: Path = TABLE_PATH, sample: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Load the Phase 1 table, optionally down-sampled for a quick check.

    `sample` keeps class *and* family structure rather than taking a prefix: it draws a
    stratified sample, and keeps at least one row of every ransomware family it can, so
    a sampled run still exercises the family and unseen-family scenarios. A prefix
    sample of this table would be almost entirely benign.
    """
    frame = pd.read_parquet(path)
    missing = [c for c in (*FEATURE_NAMES, "label", "avclass", "appeared") if c not in frame]
    if missing:
        raise SplitNotPossible(f"{path} is missing expected columns: {missing}")
    if "partition_role" not in frame:
        frame = frame.assign(partition_role="pool")

    if sample is not None and sample < len(frame):
        rng = np.random.default_rng(seed)
        positives = frame.index[frame["label"] == 1].to_numpy()
        negatives = frame.index[frame["label"] == 0].to_numpy()
        # Preserve the natural prevalence, but never let the positive class vanish.
        n_pos = max(1, min(len(positives), int(round(sample * len(positives) / len(frame)))))
        n_neg = max(1, min(len(negatives), sample - n_pos))
        keep_pos = set(rng.choice(positives, size=n_pos, replace=False).tolist())
        # One row per family first, so a small sample still spans families.
        for _, group in frame.loc[positives].groupby("avclass", dropna=True):
            keep_pos.add(int(group.index[0]))
        keep = np.array(
            sorted(keep_pos | set(rng.choice(negatives, size=n_neg, replace=False).tolist()))
        )
        frame = frame.loc[keep]

    return frame.reset_index(drop=True)


def _halve(rng: np.random.Generator, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split validation into the two disjoint roles. Shuffled, so the halves are
    exchangeable -- `val_a` must not be systematically different from `val_b`, or
    "calibrate on A, tune on B" would introduce a bias of its own."""
    shuffled = rng.permutation(index)
    cut = len(shuffled) // 2
    return np.sort(shuffled[:cut]), np.sort(shuffled[cut:])


def _stratified_three_way(
    rng: np.random.Generator, labels: np.ndarray, index: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60/20/20 within each class, so every partition keeps the natural prevalence."""
    train: list[np.ndarray] = []
    val: list[np.ndarray] = []
    test: list[np.ndarray] = []
    for value in (0, 1):
        members = index[labels[index] == value]
        shuffled = rng.permutation(members)
        n = len(shuffled)
        n_train = int(round(n * TRAIN_FRAC))
        n_val = int(round(n * VAL_FRAC))
        train.append(shuffled[:n_train])
        val.append(shuffled[n_train : n_train + n_val])
        test.append(shuffled[n_train + n_val :])
    return (
        np.sort(np.concatenate(train)),
        np.sort(np.concatenate(val)),
        np.sort(np.concatenate(test)),
    )


# ----------------------------------------------------------------------- scenarios


def random_split(frame: pd.DataFrame, seed: int) -> Partition:
    rng = np.random.default_rng(seed)
    labels = frame["label"].to_numpy()
    index = np.arange(len(frame))
    if len(np.unique(labels)) < 2:
        raise SplitNotPossible("random split needs both classes present")
    train, val, test = _stratified_three_way(rng, labels, index)
    val_a, val_b = _halve(rng, val)
    return Partition("random", seed, train, val_a, val_b, test)


#: How many of the largest families are placed before the seed has any say. The fix
#: plan's wording is "large families such as the biggest one are placed first; small
#: families vary with the seed", so exactly one is placed deterministically and
#: everything else is shuffled.
#:
#: Measured reason for keeping this at 1 rather than 3: with the top three families
#: placed in descending order, the greedy rule below is *fully* deterministic whenever
#: no two families share a row count -- and on this corpus only `tescrypt` and `stop`
#: tie (2 rows each), both landing in the same partition anyway. All five seeds then
#: produced byte-identical splits, so "mean +/- SD over five seeds" would have reported
#: one number five times with SD exactly 0: the appearance of replication with none of
#: the substance.
N_DETERMINISTIC_FAMILIES = 1

#: Minimum number of ransomware families each partition must receive, where enough
#: families exist to give it to them.
#:
#: Measured reason this floor exists: `wannacry` holds 3,370 of the 5,344 ransomware
#: rows, which on its own exceeds train's 60% row target of 3,206. Pure row-balancing
#: therefore places it in train and never returns to train again, so the family-disjoint
#: scenario trained on **exactly one family** -- which does not measure generalisation
#: across families, the only thing that scenario exists to measure. The floor costs row
#: balance and buys validity, and the realised shares are reported so the cost is visible.
MIN_FAMILIES_PER_PARTITION = 3


def assign_families(
    family_sizes: pd.Series,
    seed: int,
    n_deterministic: int = N_DETERMINISTIC_FAMILIES,
    min_families: int = MIN_FAMILIES_PER_PARTITION,
) -> tuple[dict[str, str], dict]:
    """Assign whole ransomware families to train / val / test.

    The rule, which is the fix plan's wording made precise:

      1. The `n_deterministic` largest families are placed first, in descending row
         count, independently of the seed. With one family holding 63% of this corpus's
         ransomware rows (`docs/ransomware_dataset.md`), letting *it* move with the seed
         would make the five seeds measure the position of one family rather than five
         samples of one experiment.
      2. Every remaining family is shuffled by the seed, then placed. This is where the
         across-seed variation comes from, and without it there is none at all.
      3. While any partition holds fewer than `min_families` families, only those
         partitions are eligible. This is what stops the dominant family from
         monopolising train -- see `MIN_FAMILIES_PER_PARTITION`.
      4. Among the eligible partitions, each family goes to whichever is furthest below
         its target share of ransomware rows, so sizes stay as close to 60/20/20 as
         whole families allow. Ties break in train, val, test order.

    Exact 60/20/20 is impossible here and is not attempted. The returned notes record
    the realised shares, the per-partition family counts, and each partition's
    **dominant-family share** so the lumpiness is reported rather than hidden. On this
    corpus it is severe, and the dominant-family share is the number that says how
    severe: a training partition that is 93% one family is measuring generalisation from
    one family plus a few tiny ones, whatever its family count says.
    """
    rng = np.random.default_rng(seed)
    total = int(family_sizes.sum())
    targets = {"train": TRAIN_FRAC * total, "val": VAL_FRAC * total, "test": TEST_FRAC * total}
    held = {"train": 0, "val": 0, "test": 0}
    counts = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}

    descending = family_sizes.sort_index().sort_values(ascending=False, kind="mergesort")
    fixed = list(descending.index[:n_deterministic])
    rest = list(descending.index[n_deterministic:])
    order = fixed + [rest[i] for i in rng.permutation(len(rest))]

    largest_in: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for family in order:
        size = int(family_sizes[family])
        short = [p for p in ("train", "val", "test") if counts[p] < min_families]
        eligible = short or ["train", "val", "test"]
        target = max(eligible, key=lambda part: targets[part] - held[part])
        assignment[str(family)] = target
        held[target] += size
        counts[target] += 1
        largest_in[target] = max(largest_in[target], size)

    notes = {
        "family_assignment": assignment,
        "ransomware_rows_per_partition": dict(held),
        "families_per_partition": dict(counts),
        "min_families_per_partition": min_families,
        # How much of each partition's positive class is its single biggest family. The
        # number that says whether a family count of 3 means anything.
        "dominant_family_share": {
            part: (largest_in[part] / held[part] if held[part] else 0.0) for part in held
        },
        "realised_shares": {k: (v / total if total else 0.0) for k, v in held.items()},
        "target_shares": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
        "largest_family": str(descending.index[0]) if len(descending) else None,
        "deterministically_placed": [str(f) for f in fixed],
        "family_count": int(len(family_sizes)),
    }
    return assignment, notes


def family_split(frame: pd.DataFrame, seed: int) -> Partition:
    rng = np.random.default_rng(seed + 1000)
    labels = frame["label"].to_numpy()
    families = frame["avclass"].to_numpy()
    positives = np.arange(len(frame))[labels == 1]
    negatives = np.arange(len(frame))[labels == 0]
    if not len(positives):
        raise SplitNotPossible("family split needs ransomware rows")

    family_sizes = frame.loc[positives, "avclass"].value_counts()
    assignment, notes = assign_families(family_sizes, seed)

    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for part in parts:
        members = np.array(
            [i for i in positives if assignment.get(str(families[i])) == part], dtype=int
        )
        parts[part].append(members)

    # Benign rows carry no family (`avclass` is null for them by construction in Phase 1),
    # so there is nothing to hold out: they are split at random, at the same 60/20/20.
    shuffled = rng.permutation(negatives)
    n_train = int(round(len(shuffled) * TRAIN_FRAC))
    n_val = int(round(len(shuffled) * VAL_FRAC))
    parts["train"].append(shuffled[:n_train])
    parts["val"].append(shuffled[n_train : n_train + n_val])
    parts["test"].append(shuffled[n_train + n_val :])

    train = np.sort(np.concatenate(parts["train"]))
    val = np.sort(np.concatenate(parts["val"]))
    test = np.sort(np.concatenate(parts["test"]))
    val_a, val_b = _halve(rng, val)
    return Partition("family", seed, train, val_a, val_b, test, notes)


def usable_months(frame: pd.DataFrame) -> list[str]:
    """Months whose rows contain **both** classes, in chronological order.

    `docs/limitations.md` §4: EMBER's benign rows run 2006-2010 and its malicious rows
    are 2018, so most months hold one class only. A chronological cut across all months
    produces a test set that is mostly positives and an AUC that looks better than the
    honest split -- §4 reports exactly that and warns against quoting it. Restricting to
    two-class months is the honest version, and the restriction is reported.
    """
    counts = (
        frame.dropna(subset=["appeared"])
        .groupby("appeared")["label"]
        .agg(["nunique", "count"])
        .sort_index()
    )
    return [str(month) for month, row in counts.iterrows() if int(row["nunique"]) == 2]


def temporal_split(frame: pd.DataFrame, seed: int = 0) -> Partition:
    rng = np.random.default_rng(seed + 2000)
    months = usable_months(frame)
    if len(months) < 3:
        raise SplitNotPossible(
            f"temporal split needs at least 3 months containing both classes; found "
            f"{len(months)}: {months}. See docs/limitations.md §4."
        )
    n_train = max(1, int(round(len(months) * TRAIN_FRAC)))
    n_val = max(1, int(round(len(months) * VAL_FRAC)))
    if n_train + n_val >= len(months):  # keep at least one month for test
        n_train, n_val = len(months) - 2, 1
    train_months = months[:n_train]
    val_months = months[n_train : n_train + n_val]
    test_months = months[n_train + n_val :]

    appeared = frame["appeared"].astype("object").to_numpy()
    index = np.arange(len(frame))
    pick = lambda want: np.sort(index[np.isin(appeared, list(want))])  # noqa: E731

    train, val, test = pick(train_months), pick(val_months), pick(test_months)
    val_a, val_b = _halve(rng, val)
    notes = {
        "months_total": int(frame["appeared"].nunique(dropna=True)),
        "months_with_both_classes": len(months),
        "months_dropped_single_class": int(frame["appeared"].nunique(dropna=True)) - len(months),
        "train_months": train_months,
        "val_months": val_months,
        "test_months": test_months,
        "restriction": (
            "Only months containing both classes are used. See docs/limitations.md §4: a "
            "naive cut across all months gives a mostly-positive test set and a "
            "misleadingly higher AUC."
        ),
    }
    return Partition("temporal", seed, train, val_a, val_b, test, notes)


def unseen_family_split(frame: pd.DataFrame, seed: int) -> Partition:
    """Train and validate on the pool; test on the Phase 1 held-out families plus a
    benign test slice.

    The held-out set is fixed by the data, not the seed, so across seeds only the benign
    rows and the pool's train/val division move. That is the point: the question is how a
    model does on families it has never seen, and that question has one answer per
    corpus, not one per seed.
    """
    rng = np.random.default_rng(seed + 3000)
    labels = frame["label"].to_numpy()
    role = frame["partition_role"].astype("object").to_numpy()
    index = np.arange(len(frame))

    held_out = index[(labels == 1) & (role == "unseen_family_test")]
    pool_pos = index[(labels == 1) & (role != "unseen_family_test")]
    negatives = index[labels == 0]
    if not len(held_out):
        raise SplitNotPossible(
            "unseen_family split needs rows tagged partition_role == 'unseen_family_test' "
            "(set by training/data/ember_ransomware.py --stage curate)."
        )
    if not len(pool_pos):
        raise SplitNotPossible("unseen_family split needs ransomware rows left in the pool")

    shuffled_neg = rng.permutation(negatives)
    n_train = int(round(len(shuffled_neg) * TRAIN_FRAC))
    n_val = int(round(len(shuffled_neg) * VAL_FRAC))
    neg_train = shuffled_neg[:n_train]
    neg_val = shuffled_neg[n_train : n_train + n_val]
    neg_test = shuffled_neg[n_train + n_val :]

    shuffled_pos = rng.permutation(pool_pos)
    cut = int(round(len(shuffled_pos) * (TRAIN_FRAC / (TRAIN_FRAC + VAL_FRAC))))
    pos_train, pos_val = shuffled_pos[:cut], shuffled_pos[cut:]

    train = np.sort(np.concatenate([pos_train, neg_train]))
    val = np.sort(np.concatenate([pos_val, neg_val]))
    test = np.sort(np.concatenate([held_out, neg_test]))
    val_a, val_b = _halve(rng, val)
    notes = {
        "held_out_families": sorted(
            str(f) for f in pd.unique(frame["avclass"].to_numpy()[held_out]) if isinstance(f, str)
        ),
        "held_out_rows": int(len(held_out)),
        "pool_ransomware_rows": int(len(pool_pos)),
        "benign_test_rows": int(len(neg_test)),
        "note": (
            "The held-out families are fixed by the data, so across seeds only the benign "
            "rows and the pool's train/val division vary."
        ),
    }
    return Partition("unseen_family", seed, train, val_a, val_b, test, notes)


BUILDERS = {
    "random": random_split,
    "family": family_split,
    "temporal": temporal_split,
    "unseen_family": unseen_family_split,
}


def build(frame: pd.DataFrame, scenario: str, seed: int) -> Partition:
    if scenario not in BUILDERS:
        raise SplitNotPossible(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    return BUILDERS[scenario](frame, seed)


def iter_partitions(
    frame: pd.DataFrame,
    scenarios: Sequence[str] = SCENARIOS,
    seeds: Sequence[int] = SEEDS,
) -> Iterator[Partition]:
    """Every (scenario, seed) pair, skipping nothing silently.

    `temporal` is built once: it has no random component beyond the validation halving,
    so running it five times would report five copies of one number as if they were five
    measurements.
    """
    for scenario in scenarios:
        used_seeds = (seeds[0],) if scenario == "temporal" else seeds
        for seed in used_seeds:
            yield build(frame, scenario, seed)


# ----------------------------------------------------------------------- reporting


def summarise(frame: pd.DataFrame, scenarios=SCENARIOS, seeds=SEEDS) -> dict:
    summary: dict = {
        "table_rows": int(len(frame)),
        "table_class_counts": {
            "benign": int((frame["label"] == 0).sum()),
            "ransomware": int((frame["label"] == 1).sum()),
        },
        "ransomware_families": int(frame.loc[frame["label"] == 1, "avclass"].nunique()),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "partitions": [],
        "failures": [],
    }
    for scenario in scenarios:
        used_seeds = (seeds[0],) if scenario == "temporal" else seeds
        for seed in used_seeds:
            try:
                partition = build(frame, scenario, seed)
            except SplitNotPossible as exc:
                summary["failures"].append({"scenario": scenario, "seed": seed, "error": str(exc)})
                continue
            summary["partitions"].append(partition.describe(frame))
    return summary


def _print(summary: dict) -> None:
    counts = summary["table_class_counts"]
    print(
        f"\nTable: {summary['table_rows']:,} rows "
        f"({counts['benign']:,} benign / {counts['ransomware']:,} ransomware), "
        f"{summary['ransomware_families']} families\n"
    )
    header = (
        f"{'scenario':<15}{'seed':>5}{'train':>12}{'val_a':>10}"
        f"{'val_b':>10}{'test':>12}{'test pos':>10}"
    )
    print(header)
    print("-" * len(header))
    for part in summary["partitions"]:
        print(
            f"{part['scenario']:<15}{part['seed']:>5}"
            f"{part['train']['rows']:>12,}{part['val_a']['rows']:>10,}"
            f"{part['val_b']['rows']:>10,}{part['test']['rows']:>12,}"
            f"{part['test']['ransomware']:>10,}"
        )
    print()
    for part in summary["partitions"]:
        label = f"{part['scenario']}/seed {part['seed']}"
        print(
            f"{label:<24} train {part['train']['ransomware']:>5,} pos "
            f"({part['train']['positive_rate']:.4%})   "
            f"test {part['test']['ransomware']:>5,} pos "
            f"({part['test']['positive_rate']:.4%})"
        )
    for failure in summary["failures"]:
        print(
            f"\n!! {failure['scenario']} seed {failure['seed']} could not be built:\n"
            f"   {failure['error']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and describe the Phase 3 split scenarios.")
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--sample", type=int, default=None, help="down-sample the table first")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--out", type=Path, default=REPORT_DIR / "splits.json")
    args = parser.parse_args(argv)

    frame = load_table(args.table, sample=args.sample)
    summary = summarise(frame, args.scenarios, tuple(args.seeds))
    _print(summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.out}")
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
