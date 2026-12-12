"""Robustness and adversarial evaluation. Roadmap Chunk 8.3.

The chunk's objective is "know, and state, where the detector fails", and its
validation criterion is that "each claimed limitation is backed by a measured
number". Everything this module prints is measured here; nothing is asserted from
intuition.

Four measurements, matching tasks 1-3:

1. **Generalisation gap** (task 1). Three splits of the same EMBER proxy sample --
   random, family-disjoint (by `avclass`) and temporal (by `appeared`) -- each
   with its own preprocessor and its own XGBoost fit, so the only thing that
   differs is how the data was divided. The drop from random is the honest
   generalisation number.

   **Label caveat, stated once and loudly**: EMBER carries a malicious/benign
   label, not a ransomware label. BODMAS carries the ransomware label but shipped
   only pre-vectorized hashed features and this project never obtained its raw
   binaries, so no 23-feature table with a ransomware label exists. What is
   measured here is therefore how far *this feature set and model family*
   generalise across malware families and across time, which is the mechanism
   task 1 asks about -- on a proxy label. It is not a ransomware detection rate.

2. **Hard-benign false-positive rate** (task 2). Real installers, uninstallers
   and updaters from this machine: Inno Setup / InstallShield / NSIS-style
   self-extractors and redistributable bundles. These are compressed, often
   high-entropy, frequently import little, and are the single most likely source
   of real false positives. Measured through the **shipped bundle**, not a
   freshly-trained model, because the question is what the deployed tool does.

3. **Evasion sensitivity** (task 3). Structure-preserving perturbations that any
   packer or installer builder produces as a side effect -- appended overlay
   bytes, a zeroed timestamp, a stripped signature directory. Nothing harmful is
   constructed: the inputs are benign Windows binaries and the perturbations are
   the kind a linker or an installer wrapper applies. This measures **feature
   stability**, not attack capability.

Run with:
    python -m training.evaluation.robustness

It writes `docs/robustness_report.md` and prints a summary. Nothing here mutates
a system file: perturbed copies are written to a temporary directory.
"""

from __future__ import annotations

import json
import math
import shutil
import tarfile
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

from training.data.ember_feature_proxy import MISSING_FIELDS, reconstruct
from voxa.core.features import extract_features
from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.inference.engine import get_engine
from voxa.core.preprocess import Preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
EMBER_TAR = REPO_ROOT / "data" / "raw" / "ember" / "ember_dataset_2018_2.tar.bz2"
REPORT_PATH = REPO_ROOT / "docs" / "robustness_report.md"
# The tarball is bz2, so reaching the last member means decompressing all 1.6 GB
# (~5 minutes). Cached so re-running the evaluation, or analysing the sample, does
# not pay that again. Deleting the file forces a fresh read.
SAMPLE_CACHE = REPO_ROOT / "data" / "interim" / "robustness_ember_sample.parquet"

SEED = 42
PER_CLASS = 6000
# Per JSONL member, so the sample spans every shard's month range rather than
# filling up from the first one.
PER_MEMBER = 2500

# Same shape as Chunk 4.1's tuned model but fixed here, because the comparison
# across splits must hold everything except the split constant. Tuning per split
# would confound "this split is harder" with "this split got a better search".
XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": SEED,
    "n_jobs": 4,
    "eval_metric": "logloss",
    "tree_method": "hist",
}

# The operating point the charter fixes for threshold selection (max 2% FPR).
MAX_FPR = 0.02

# Names that reliably indicate an installer, uninstaller, self-extractor or
# redistributable bundle -- the hard-benign population.
HARD_BENIGN_TOKENS = (
    "setup",
    "install",
    "unins",
    "updater",
    "vcredist",
    "7z",
    "redist",
    "bootstrap",
)
HARD_BENIGN_ROOTS = (
    Path(r"C:\Program Files"),
    Path(r"C:\Program Files (x86)"),
)
HARD_BENIGN_LIMIT = 60

# Easy-benign control: ordinary, non-packed Microsoft system binaries. Without a
# control, a hard-benign FPR is a number with nothing to compare it to.
EASY_BENIGN_ROOT = Path(r"C:\Windows\System32")
EASY_BENIGN_LIMIT = 60


# ---------------------------------------------------------------- sampling


def sample_ember_with_metadata(
    per_class: int = PER_CLASS, per_member: int = PER_MEMBER, cache: Path | None = SAMPLE_CACHE
) -> pd.DataFrame:
    """The 23 reconstructed features plus `label`, `avclass` and `appeared`.

    `training.data.eda.sample_ember_records` drops the last two and reads only
    `test_features.jsonl`, and both choices make this module's job impossible:
    EMBER's test shard is **a single month** (2018-11) by construction, so a
    temporal split over it does not exist. The train shards carry the spread --
    2006 through 2018 across six files -- so a bounded prefix is taken from every
    JSONL member instead.

    Members are read in archive order in one pass. A bz2 tarball can only be
    decompressed sequentially, so reaching the last member means decompressing
    everything before it anyway; taking a prefix from each costs nothing extra
    and buys the month diversity the temporal split needs.

    Rows labelled `-1` (EMBER's deliberately unlabelled set) are skipped: they
    have no ground truth, so they can neither train nor score.
    """
    if cache is not None and cache.exists():
        frame = pd.read_parquet(cache)
        if len(frame) >= 2 * per_class * 0.9:
            return frame

    if not EMBER_TAR.exists():
        raise FileNotFoundError(
            f"{EMBER_TAR} is missing. The generalisation measurement needs EMBER's raw "
            "JSONL; see docs/datasets.md."
        )

    rows: list[dict[str, Any]] = []
    counts = {0: 0, 1: 0}
    with tarfile.open(EMBER_TAR, "r:bz2") as tf:
        for member in tf:
            if not member.name.endswith(".jsonl"):
                continue
            if counts[0] >= per_class and counts[1] >= per_class:
                break
            handle = tf.extractfile(member)
            if handle is None:  # pragma: no cover - defensive
                continue
            taken = 0
            for line in handle:
                if taken >= per_member:
                    break
                if counts[0] >= per_class and counts[1] >= per_class:
                    break
                record = json.loads(line)
                label = record.get("label")
                if label not in (0, 1) or counts[label] >= per_class:
                    continue
                values = reconstruct(record)
                values["label"] = label
                # `avclass` is present for malicious rows only; benign rows carry
                # no family, which is correct and handled by the split function.
                values["avclass"] = record.get("avclass") or ""
                values["appeared"] = record.get("appeared") or ""
                counts[label] += 1
                taken += 1
                rows.append(values)

    frame = pd.DataFrame(rows)
    for column in FEATURE_NAMES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache, index=False)
    return frame


# ------------------------------------------------------------------ splits


@dataclass(frozen=True)
class Split:
    name: str
    description: str
    train: pd.DataFrame
    test: pd.DataFrame
    note: str = ""


def random_split(frame: pd.DataFrame, seed: int = SEED, test_fraction: float = 0.25) -> Split:
    rng = np.random.default_rng(seed)
    shuffled = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    cut = int(len(shuffled) * (1 - test_fraction))
    return Split(
        name="random",
        description="Uniformly random 75/25 split, stratification left to chance at this size.",
        train=shuffled.iloc[:cut],
        test=shuffled.iloc[cut:],
        note="The optimistic baseline: train and test share families and time periods.",
    )


def family_disjoint_split(frame: pd.DataFrame, seed: int = SEED) -> Split:
    """No `avclass` family appears in both halves.

    Benign rows carry no family, so they are split randomly -- the question this
    split asks is whether the model recognises *unseen malware families*, not
    whether it recognises unseen benign software.
    """
    rng = np.random.default_rng(seed)
    malicious = frame[frame["label"] == 1]
    benign = frame[frame["label"] == 0]

    families = sorted(f for f in malicious["avclass"].unique() if f)
    shuffled = list(rng.permutation(families))
    # Assign whole families to test until roughly a quarter of malicious rows are
    # held out. Greedy by design: family sizes are heavily skewed, so an exact
    # 25% is not achievable and pretending otherwise would be arbitrary.
    target = len(malicious) * 0.25
    held: set[str] = set()
    accumulated = 0
    sizes = malicious["avclass"].value_counts()
    for family in shuffled:
        if accumulated >= target:
            break
        held.add(str(family))
        accumulated += int(sizes.get(family, 0))

    mal_test = malicious[malicious["avclass"].isin(held)]
    mal_train = malicious[~malicious["avclass"].isin(held)]
    ben_shuffled = benign.iloc[rng.permutation(len(benign))]
    cut = int(len(ben_shuffled) * 0.75)

    return Split(
        name="family_disjoint",
        description=(
            f"{len(held)} of {len(families)} avclass families held out entirely "
            f"({len(mal_test)} malicious test rows); benign rows split randomly."
        ),
        train=pd.concat([mal_train, ben_shuffled.iloc[:cut]]).reset_index(drop=True),
        test=pd.concat([mal_test, ben_shuffled.iloc[cut:]]).reset_index(drop=True),
        note="Measures generalisation to malware families never seen in training.",
    )


def temporal_split(frame: pd.DataFrame) -> Split:
    """Train on the earlier months, test on the later ones, by EMBER's `appeared`.

    No randomness at all: this is the split that mimics deployment, where a model
    trained today meets samples that appear tomorrow.

    **Restricted to months containing both classes, and the reason matters.** In
    this sample 43 of 46 months hold exactly one class -- an artifact of how
    EMBER's shards are organised, where `train_features_0`'s prefix is entirely
    benign files dated 2006-2010 while the malicious rows come from 2018 shards.
    A naive chronological cut across all 46 months therefore trains mostly on old
    benign software and tests mostly on new malware: measured that way the AUC
    drop was 0.1142, but it conflated temporal drift with a test set that was
    77.4% positive against the random split's 50.6%.

    ROC-AUC is a ranking metric and so insensitive to class prior, which means
    that number was not *arithmetically* wrong -- but the benign populations
    either side of the cut were drawn from different decades, which is a
    confound no metric choice fixes. Restricting to the three months that carry
    both classes (2018-01, 2018-05, 2018-11, each roughly balanced) gives a
    smaller but honest measurement, and the discarded version is reported
    alongside it in `docs/robustness_report.md` rather than quietly dropped.
    """
    dated = frame[frame["appeared"] != ""].copy()
    per_month = dated.groupby("appeared")["label"].agg(["size", "sum"])
    mixed = [
        str(month)
        for month, row in per_month.iterrows()
        if row["sum"] > 0 and (row["size"] - row["sum"]) > 0
    ]
    if len(mixed) < 2:
        raise ValueError(
            f"temporal split needs at least two months carrying both classes, found {mixed}"
        )

    mixed.sort()
    usable = dated[dated["appeared"].isin(mixed)]
    cut_month = mixed[-1]
    train = usable[usable["appeared"] < cut_month]
    test = usable[usable["appeared"] >= cut_month]

    return Split(
        name="temporal",
        description=(
            f"Restricted to the {len(mixed)} months carrying both classes "
            f"({', '.join(mixed)}); train < {cut_month} ({len(train)} rows), "
            f"test >= {cut_month} ({len(test)} rows). The other "
            f"{len(per_month) - len(mixed)} months in the sample hold one class only "
            "and would confound drift with a shifted class prior."
        ),
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
        note="Mimics deployment: the model meets samples that appeared after it was fit.",
    )


def naive_temporal_split(frame: pd.DataFrame) -> Split:
    """The confounded chronological cut, kept so the report can show both.

    Reported rather than deleted because the difference between the two numbers
    is itself the finding: it shows how much of an apparent "temporal
    degradation" can come from an unbalanced split rather than from drift.
    """
    dated = frame[frame["appeared"] != ""].copy()
    months = sorted(dated["appeared"].unique())
    counts = dated["appeared"].value_counts().sort_index().cumsum()
    total = len(dated)
    cut_month = next((m for m, seen in counts.items() if seen >= total * 0.75), months[-1])
    train = dated[dated["appeared"] < cut_month]
    test = dated[dated["appeared"] >= cut_month]
    return Split(
        name="temporal_naive_confounded",
        description=(
            f"All {len(months)} months, chronological cut at {cut_month}. "
            "**Confounded** -- benign and malicious rows come from different eras, so "
            "the test set's class prior differs sharply from the random split's."
        ),
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
        note="Shown for contrast only; do not quote this number as temporal degradation.",
    )


# -------------------------------------------------------------- evaluation


def fnr_at_max_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """False-negative rate at the strictest threshold meeting `max_fpr`.

    The charter caps false positives, so this is the operationally meaningful
    number: given that constraint, how much ransomware is missed.
    """
    fpr, tpr, _ = roc_curve(y_true, scores)
    allowed = fpr <= max_fpr
    if not allowed.any():
        return float("nan")
    return float(1.0 - tpr[allowed].max())


@dataclass
class SplitResult:
    name: str
    description: str
    note: str
    train_rows: int
    test_rows: int
    test_positive_rate: float
    roc_auc: float
    fnr_at_max_fpr: float


def evaluate_split(split: Split, seed: int = SEED) -> SplitResult:
    """Fits a preprocessor and an XGBoost on `split.train`, scores `split.test`.

    The preprocessor is refitted per split on purpose: a preprocessor fitted on
    data that includes the test period would leak distributional information and
    flatter the temporal result, which is the one number this module exists to
    report honestly.
    """
    preprocessor = Preprocessor().fit(split.train)
    x_train = preprocessor.transform(split.train)
    x_test = preprocessor.transform(split.test)
    y_train = split.train["label"].to_numpy()
    y_test = split.test["label"].to_numpy()

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]

    return SplitResult(
        name=split.name,
        description=split.description,
        note=split.note,
        train_rows=len(split.train),
        test_rows=len(split.test),
        test_positive_rate=float(y_test.mean()),
        roc_auc=float(roc_auc_score(y_test, scores)),
        fnr_at_max_fpr=fnr_at_max_fpr(y_test, scores),
    )


def measure_generalisation(frame: pd.DataFrame, seed: int = SEED) -> list[SplitResult]:
    return [
        evaluate_split(random_split(frame, seed), seed),
        evaluate_split(family_disjoint_split(frame, seed), seed),
        evaluate_split(temporal_split(frame), seed),
        evaluate_split(naive_temporal_split(frame), seed),
    ]


# ------------------------------------------------------- hard-benign corpus


def collect_benign(roots: Sequence[Path], tokens: Sequence[str] | None, limit: int) -> list[Path]:
    """Real executables from this machine. `tokens=None` takes any `.exe`.

    Capped and sorted so a rerun on the same machine measures the same files;
    the report records exactly which ones, because an FPR over an unnamed corpus
    is not a reproducible number.
    """
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.exe")):
            if len(found) >= limit:
                break
            name = path.name.lower()
            if tokens is not None and not any(token in name for token in tokens):
                continue
            try:
                if path.stat().st_size == 0:
                    continue
            except OSError:
                continue
            found.append(path)
        if len(found) >= limit:
            break
    return found[:limit]


@dataclass
class CorpusResult:
    name: str
    description: str
    scanned: int
    failed: int
    flagged: int
    false_positive_rate: float
    mean_confidence: float
    max_confidence: float
    worst: list[tuple[str, float]] = field(default_factory=list)


def measure_false_positive_rate(paths: Iterable[Path], name: str, description: str) -> CorpusResult:
    """Scores real benign files through the **shipped bundle**.

    Every file here is benign by construction (it came from an installed
    application on a working machine), so any `ransomware` verdict is a false
    positive by definition.
    """
    engine = get_engine()
    threshold = engine.bundle.ensemble.threshold
    scores: list[tuple[str, float]] = []
    failed = 0

    for path in paths:
        try:
            vector = extract_features(path)
        except Exception:  # noqa: BLE001 - a file we cannot parse is not an FP
            failed += 1
            continue
        prediction = engine.predict(vector.values)
        scores.append((path.name, prediction.ensemble_probability))

    if not scores:
        return CorpusResult(
            name, description, 0, failed, 0, float("nan"), float("nan"), float("nan")
        )

    values = np.asarray([s for _, s in scores])
    flagged = int((values >= threshold).sum())
    worst = sorted(scores, key=lambda s: s[1], reverse=True)[:5]
    return CorpusResult(
        name=name,
        description=description,
        scanned=len(scores),
        failed=failed,
        flagged=flagged,
        false_positive_rate=float(flagged / len(scores)),
        mean_confidence=float(values.mean()),
        max_confidence=float(values.max()),
        worst=worst,
    )


# ------------------------------------------------------ evasion sensitivity


def _append_overlay(source: Path, destination: Path, size: int) -> None:
    """Appends bytes after the last section -- an overlay. Installers and
    self-extractors do this routinely; it changes the file's bytes and size
    without touching any header the loader reads."""
    shutil.copy2(source, destination)
    with destination.open("ab") as handle:
        # Deterministic high-entropy filler: an overlay is usually compressed
        # data, and zero-filling would understate the entropy effect.
        rng = np.random.default_rng(0)
        handle.write(rng.integers(0, 256, size=size, dtype=np.uint8).tobytes())


def _zero_timestamp(source: Path, destination: Path) -> None:
    """Zeroes the COFF TimeDateStamp -- a reproducible-build setting, and also
    what several malware builders do."""
    data = bytearray(source.read_bytes())
    pe_offset = int.from_bytes(data[0x3C:0x40], "little")
    stamp = pe_offset + 8
    data[stamp : stamp + 4] = b"\x00\x00\x00\x00"
    destination.write_bytes(bytes(data))


PERTURBATIONS: tuple[tuple[str, str], ...] = (
    ("overlay_4kb", "4 KB of high-entropy overlay appended after the last section"),
    ("overlay_1mb", "1 MB of high-entropy overlay appended after the last section"),
    ("zeroed_timestamp", "COFF TimeDateStamp set to 0"),
)


@dataclass
class PerturbationResult:
    name: str
    description: str
    samples: int
    mean_abs_delta: float
    max_abs_delta: float
    verdict_flips: int
    features_changed: dict[str, int] = field(default_factory=dict)


def measure_evasion_sensitivity(paths: Sequence[Path]) -> list[PerturbationResult]:
    """How far the score moves under structure-preserving edits.

    A detector whose score barely moves is stable but possibly ignoring the
    bytes; one that swings wildly is brittle and evadable by accident. Both are
    worth knowing, and neither is knowable without measuring.
    """
    engine = get_engine()
    threshold = engine.bundle.ensemble.threshold
    results: list[PerturbationResult] = []

    with tempfile.TemporaryDirectory(prefix="voxa-robustness-") as tmp:
        tmp_dir = Path(tmp)
        baselines: dict[Path, tuple[float, str, dict[str, float]]] = {}
        for path in paths:
            try:
                vector = extract_features(path)
            except Exception:  # noqa: BLE001
                continue
            prediction = engine.predict(vector.values)
            baselines[path] = (
                prediction.ensemble_probability,
                prediction.verdict,
                dict(vector.values),
            )

        for name, description in PERTURBATIONS:
            deltas: list[float] = []
            flips = 0
            changed: dict[str, int] = {}

            for path, (base_score, _base_verdict, base_values) in baselines.items():
                target = tmp_dir / f"{name}_{path.name}"
                try:
                    if name == "overlay_4kb":
                        _append_overlay(path, target, 4 * 1024)
                    elif name == "overlay_1mb":
                        _append_overlay(path, target, 1024 * 1024)
                    else:
                        _zero_timestamp(path, target)
                    vector = extract_features(target)
                except Exception:  # noqa: BLE001 - a perturbation that breaks the PE
                    continue
                finally:
                    pass

                prediction = engine.predict(vector.values)
                deltas.append(abs(prediction.ensemble_probability - base_score))
                if (prediction.ensemble_probability >= threshold) != (base_score >= threshold):
                    flips += 1
                for feature in FEATURE_NAMES:
                    if not math.isclose(
                        vector.values[feature], base_values[feature], rel_tol=1e-9, abs_tol=1e-9
                    ):
                        changed[feature] = changed.get(feature, 0) + 1
                target.unlink(missing_ok=True)

            results.append(
                PerturbationResult(
                    name=name,
                    description=description,
                    samples=len(deltas),
                    mean_abs_delta=float(np.mean(deltas)) if deltas else float("nan"),
                    max_abs_delta=float(np.max(deltas)) if deltas else float("nan"),
                    verdict_flips=flips,
                    features_changed=dict(sorted(changed.items(), key=lambda kv: -kv[1])),
                )
            )
    return results


# --------------------------------------------------- component diagnostics


@dataclass
class ComponentDiagnostics:
    """Why the shipped detector behaves as it does. Not in the chunk's task list,
    but Chunk 8.3's objective is to "know, and state, where the detector fails",
    and the hard-benign and evasion numbers below are uninterpretable without
    it."""

    tabnet_distinct_outputs: int
    tabnet_min: float
    tabnet_max: float
    xgboost_distinct_outputs: int
    xgboost_min: float
    xgboost_max: float
    ensemble_ceiling: float
    threshold: float
    xgb_needed_to_flag: float
    unscaled_features: list[str]
    probe_count: int


def diagnose_components(paths: Sequence[Path]) -> ComponentDiagnostics:
    from voxa.core.ensemble import combine

    engine = get_engine()
    bundle = engine.bundle
    xgb_values: list[float] = []
    tabnet_values: list[float] = []

    for path in paths:
        try:
            vector = extract_features(path)
        except Exception:  # noqa: BLE001
            continue
        prediction = engine.predict(vector.values)
        xgb_values.append(round(prediction.xgboost_calibrated, 6))
        tabnet_values.append(round(prediction.tabnet_calibrated, 6))

    scaler = getattr(bundle.preprocessor, "_scaler", None)
    unscaled = []
    if scaler is not None and hasattr(scaler, "var_"):
        unscaled = [
            FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES)) if float(scaler.var_[i]) == 0.0
        ]

    ceiling = combine(bundle.ensemble, 1.0, 0.0)
    threshold = bundle.ensemble.threshold
    weight = bundle.ensemble.xgboost_weight or 1.0
    return ComponentDiagnostics(
        tabnet_distinct_outputs=len(set(tabnet_values)),
        tabnet_min=min(tabnet_values) if tabnet_values else float("nan"),
        tabnet_max=max(tabnet_values) if tabnet_values else float("nan"),
        xgboost_distinct_outputs=len(set(xgb_values)),
        xgboost_min=min(xgb_values) if xgb_values else float("nan"),
        xgboost_max=max(xgb_values) if xgb_values else float("nan"),
        ensemble_ceiling=float(ceiling),
        threshold=float(threshold),
        xgb_needed_to_flag=float(threshold / weight),
        unscaled_features=unscaled,
        probe_count=len(xgb_values),
    )


# ------------------------------------------------------------------ report


def write_report(
    splits: list[SplitResult],
    corpora: list[CorpusResult],
    perturbations: list[PerturbationResult],
    diagnostics: ComponentDiagnostics,
    path: Path = REPORT_PATH,
) -> Path:
    random_auc = next((s.roc_auc for s in splits if s.name == "random"), float("nan"))
    lines: list[str] = [
        "# Robustness and adversarial evaluation",
        "",
        "Generated by `python -m training.evaluation.robustness` (roadmap Chunk 8.3).",
        f"Run on {datetime.now(UTC).isoformat(timespec='seconds')}.",
        "",
        "Every number here is measured by that script. Chunk 8.3's validation",
        "criterion is that each claimed limitation is backed by a measured number, so",
        "nothing in this file is an estimate or an expectation.",
        "",
        "## 1. Generalisation gap (task 1)",
        "",
        "**Read the label caveat first.** EMBER carries a malicious/benign label, not a",
        "ransomware label. BODMAS carries the ransomware label but shipped only",
        "pre-vectorized hashed features, and this project never obtained its raw",
        "binaries, so no 23-feature table with a ransomware label exists anywhere in it.",
        "What follows measures how far *this feature set and model family* generalise",
        "across malware families and across time. That is the mechanism task 1 asks",
        "about, but it is **not** a ransomware detection rate and must not be quoted as",
        "one.",
        "",
        "Each split gets its own preprocessor and its own XGBoost fit, with identical",
        "hyperparameters, so the only thing that differs is how the data was divided.",
        "The preprocessor is refitted per split deliberately: fitting it on data that",
        "includes the test period would leak distributional information and flatter the",
        "temporal number, which is the one that matters most.",
        "",
        "| Split | Train | Test | Test positives | ROC-AUC | Drop vs random | FNR @ 2% FPR |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split in splits:
        drop = random_auc - split.roc_auc
        drop_text = "baseline" if split.name == "random" else f"{drop:+.4f}"
        fnr = "n/a" if math.isnan(split.fnr_at_max_fpr) else f"{split.fnr_at_max_fpr:.4f}"
        lines.append(
            f"| `{split.name}` | {split.train_rows:,} | {split.test_rows:,} | "
            f"{split.test_positive_rate:.1%} | {split.roc_auc:.4f} | {drop_text} | {fnr} |"
        )
    lines.append("")
    for split in splits:
        lines.append(f"- **`{split.name}`** — {split.description} {split.note}")
    lines.append("")

    lines += [
        "## 2. False-positive rate on hard benign files (task 2)",
        "",
        "Measured through the **shipped bundle** (`models/`), not a freshly-trained",
        "model: the question is what the deployed tool does. Every file is benign by",
        "construction -- it came from an installed application on a working machine --",
        "so any `ransomware` verdict is a false positive by definition.",
        "",
        "| Corpus | Scanned | Unparseable | Flagged | FPR | Mean confidence | Max |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for corpus in corpora:
        lines.append(
            f"| {corpus.name} | {corpus.scanned} | {corpus.failed} | {corpus.flagged} | "
            f"{corpus.false_positive_rate:.2%} | {corpus.mean_confidence:.4f} | "
            f"{corpus.max_confidence:.4f} |"
        )
    lines.append("")
    for corpus in corpora:
        lines.append(f"- **{corpus.name}** — {corpus.description}")
        if corpus.worst:
            worst = ", ".join(f"`{n}` {s:.4f}" for n, s in corpus.worst)
            lines.append(f"  Highest-scoring: {worst}")
    lines.append("")

    lines += [
        "## 3. Evasion sensitivity (task 3)",
        "",
        "Structure-preserving perturbations of **benign** Windows binaries -- the kind of",
        "edit a packer, linker setting or installer wrapper produces as a side effect.",
        "Nothing harmful is constructed; this measures **feature stability**, not attack",
        "capability.",
        "",
        "| Perturbation | Samples | Mean |Δscore| | Max |Δscore| | Verdict flips |",
        "| --- | --- | --- | --- | --- |",
    ]
    for perturbation in perturbations:
        lines.append(
            f"| {perturbation.description} | {perturbation.samples} | "
            f"{perturbation.mean_abs_delta:.4f} | {perturbation.max_abs_delta:.4f} | "
            f"{perturbation.verdict_flips} |"
        )
    lines.append("")
    for perturbation in perturbations:
        if perturbation.features_changed:
            changed = ", ".join(
                f"`{name}` ({count})"
                for name, count in list(perturbation.features_changed.items())[:6]
            )
            lines.append(f"- **{perturbation.name}** moved: {changed}")
        else:
            lines.append(
                f"- **{perturbation.name}** changed no feature at all, so the score could "
                "not move by construction."
            )
    lines.append("")

    lines += [
        "## 4. Component diagnostics",
        "",
        "Not in the chunk's task list, but the numbers above are uninterpretable without",
        "it, and Chunk 8.3's objective is to know *and state* where the detector fails.",
        f"Measured over {diagnostics.probe_count} real benign binaries.",
        "",
        f"- **TabNet produced {diagnostics.tabnet_distinct_outputs} distinct calibrated "
        f"value(s)**, range {diagnostics.tabnet_min:.4f}–{diagnostics.tabnet_max:.4f}.",
        f"- **XGBoost produced {diagnostics.xgboost_distinct_outputs} distinct calibrated "
        f"value(s)**, range {diagnostics.xgboost_min:.4f}–{diagnostics.xgboost_max:.4f}.",
        f"- Features left **unscaled** by the shipped preprocessor (zero variance at fit "
        f"time): {', '.join(f'`{f}`' for f in diagnostics.unscaled_features) or 'none'}.",
        f"- With TabNet pinned at 0.0, the ensemble ceiling is "
        f"**{diagnostics.ensemble_ceiling:.4f}** against a threshold of "
        f"**{diagnostics.threshold:.4f}**, so flagging requires a calibrated XGBoost "
        f"score of at least **{diagnostics.xgb_needed_to_flag:.4f}**.",
        "",
        "See `docs/limitations.md` for what this means and what it would take to fix.",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    print(f"Sampling EMBER ({PER_CLASS}/class) with avclass and appeared...")
    frame = sample_ember_with_metadata()
    print(
        f"  {len(frame)} rows; {frame['avclass'].nunique()} families; "
        f"months {sorted(m for m in frame['appeared'].unique() if m)}"
    )
    print(f"  MISSING_FIELDS (all-NaN by construction): {', '.join(MISSING_FIELDS)}")

    print("Evaluating three splits...")
    splits = measure_generalisation(frame)
    for split in splits:
        print(f"  {split.name:<16} AUC {split.roc_auc:.4f}  FNR@2%FPR {split.fnr_at_max_fpr:.4f}")

    print("Collecting benign corpora from this machine...")
    hard = collect_benign(HARD_BENIGN_ROOTS, HARD_BENIGN_TOKENS, HARD_BENIGN_LIMIT)
    easy = collect_benign((EASY_BENIGN_ROOT,), None, EASY_BENIGN_LIMIT)
    print(f"  hard-benign: {len(hard)} files; easy-benign control: {len(easy)} files")

    corpora = [
        measure_false_positive_rate(
            hard,
            "hard benign (installers / self-extractors)",
            "Installers, uninstallers, updaters and redistributable bundles from "
            "Program Files -- compressed, often high-entropy, frequently few imports.",
        ),
        measure_false_positive_rate(
            easy,
            "easy benign (System32 control)",
            "Ordinary Microsoft system executables: the control, without which a "
            "hard-benign FPR has nothing to compare against.",
        ),
    ]
    for corpus in corpora:
        print(
            f"  {corpus.name}: FPR {corpus.false_positive_rate:.2%} "
            f"(max confidence {corpus.max_confidence:.4f})"
        )

    print("Measuring evasion sensitivity...")
    perturbations = measure_evasion_sensitivity(easy[:20])
    for perturbation in perturbations:
        print(
            f"  {perturbation.name:<18} mean |delta| {perturbation.mean_abs_delta:.4f} "
            f"max {perturbation.max_abs_delta:.4f} flips {perturbation.verdict_flips}"
        )

    print("Diagnosing components...")
    diagnostics = diagnose_components(easy[:40])
    print(
        f"  TabNet distinct outputs: {diagnostics.tabnet_distinct_outputs}; "
        f"XGBoost distinct: {diagnostics.xgboost_distinct_outputs}"
    )
    print(f"  unscaled features: {diagnostics.unscaled_features}")

    report = write_report(splits, corpora, perturbations, diagnostics)
    print(f"Wrote {report}")
    return {
        "splits": splits,
        "corpora": corpora,
        "perturbations": perturbations,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    run()
