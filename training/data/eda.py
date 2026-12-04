"""Exploratory data analysis. Roadmap Chunk 1.3.

Two independent analyses, because the two datasets don't overlap in what they offer:

1. BODMAS metadata analysis (real, exact, no proxy): class counts, family
   distribution within the ransomware class, and the TimeDateStamp leakage check,
   using the actual columns in bodmas_metadata.csv joined with the ransomware label
   from training.data.inventory.

2. EMBER proxy-feature analysis (approximate, documented): a stratified sample of
   EMBER's raw JSONL records run through training.data.ember_feature_proxy to
   reconstruct as much of the frozen 23-feature contract as EMBER's raw fields allow,
   analysed against EMBER's own malicious/benign label -- NOT the ransomware label,
   which EMBER does not carry. This previews feature behaviour (distributions,
   missing/zero rates, outliers, mutual information, correlation) on a large real
   population while the true ransomware-labelled 23-feature dataframe waits on
   Phase 2's real extractor running against actual BODMAS raw binaries (see
   docs/eda_report.md, "What this EDA cannot yet do").

Run: python -m training.data.eda
Outputs: docs/eda_report.md, data/processed/eda_*.csv,
docs/eda_assets/*.png (import matplotlib lazily; only used here, not in voxa/).
"""

from __future__ import annotations

import json
import random
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from training.data.ember_feature_proxy import (
    APPROXIMATE_FIELDS,
    EXACT_FIELDS,
    MISSING_FIELDS,
    reconstruct,
)
from training.data.inventory import RANSOMWARE_FAMILIES

REPO_ROOT = Path(__file__).resolve().parents[2]
BODMAS_DIR = REPO_ROOT / "data" / "raw" / "bodmas"
EMBER_TAR = REPO_ROOT / "data" / "raw" / "ember" / "ember_dataset_2018_2.tar.bz2"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ASSETS_DIR = REPO_ROOT / "docs" / "eda_assets"
REPORT_PATH = REPO_ROOT / "docs" / "eda_report.md"

EMBER_SAMPLE_PER_CLASS = 5000
RANDOM_SEED = 0

NUMERIC_PROXY_FIELDS = [
    "number_of_sections",
    "timedatestamp",
    "major_linker_version",
    "size_of_code",
    "size_of_headers",
    "mean_section_entropy",
    "max_section_entropy",
    "imported_dll_count",
    "imported_function_count",
    "exported_function_count",
    "suspicious_api_import_count",
    "signature_present",
    "characteristics",
    "dll_characteristics",
    "size_of_optional_header",
    "size_of_image",
    "resource_count",
]


def bodmas_analysis() -> dict:
    metadata = pd.read_csv(BODMAS_DIR / "bodmas_metadata.csv").rename(columns={"sha": "sha256"})
    metadata["timestamp"] = pd.to_datetime(metadata["timestamp"], utc=True, errors="coerce")
    metadata["bodmas_label"] = "benign"
    is_malware = metadata["family"].notna()
    metadata.loc[is_malware, "bodmas_label"] = "other_malware"
    metadata.loc[metadata["family"].isin(RANSOMWARE_FAMILIES), "bodmas_label"] = "ransomware"

    by_label = metadata.groupby("bodmas_label")["timestamp"]
    timestamp_stats = by_label.agg(["min", "max", "median", "count"])

    # Point-biserial-style leakage check: does the ransomware/not-ransomware label
    # separate cleanly in time from everything else? Use a binary flag and the
    # Mann-Whitney U test (rank-based, robust to the heavy skew a timestamp column has).
    ransomware_ts = metadata.loc[metadata["bodmas_label"] == "ransomware", "timestamp"].dropna()
    other_ts = metadata.loc[metadata["bodmas_label"] != "ransomware", "timestamp"].dropna()
    ransomware_epoch = ransomware_ts.astype("int64")
    other_epoch = other_ts.astype("int64")
    u_stat, p_value = stats.mannwhitneyu(ransomware_epoch, other_epoch, alternative="two-sided")

    top_families = (
        metadata.loc[metadata["bodmas_label"] == "ransomware", "family"]
        .value_counts()
        .head(10)
        .to_dict()
    )

    result = {
        "timestamp_stats": timestamp_stats.reset_index().to_dict(orient="records"),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p_value": float(p_value),
        "ransomware_median_timestamp": str(ransomware_ts.median()),
        "non_ransomware_median_timestamp": str(other_ts.median()),
        "top_ransomware_families": top_families,
    }

    timestamp_stats.to_csv(PROCESSED_DIR / "eda_bodmas_timestamp_stats.csv")
    return result


def sample_ember_records() -> pd.DataFrame:
    random.seed(RANDOM_SEED)
    rows = []
    counts = {0: 0, 1: 0}
    target = EMBER_SAMPLE_PER_CLASS

    with tarfile.open(EMBER_TAR, "r:bz2") as tf:
        f = tf.extractfile("ember2018/test_features.jsonl")
        assert f is not None
        for line in f:
            if counts[0] >= target and counts[1] >= target:
                break
            rec = json.loads(line)
            label = rec.get("label")
            if label not in (0, 1) or counts[label] >= target:
                continue
            # Reservoir-free simple accept: test_features.jsonl is already an
            # arbitrary (not time-sorted-within-class) order, so a straight prefix
            # take per class is an adequate, reproducible sample for EDA purposes.
            counts[label] += 1
            values = reconstruct(rec)
            rows.append(values)

    return pd.DataFrame(rows)


def ember_analysis(df: pd.DataFrame) -> dict:
    per_feature = {}
    for col in NUMERIC_PROXY_FIELDS:
        series = df[col]
        missing_rate = series.isna().mean()
        non_null = series.dropna()
        zero_rate = (non_null == 0).mean() if len(non_null) else float("nan")
        if len(non_null) > 4 and non_null.nunique() > 1:
            q1, q3 = non_null.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_share = ((non_null < lo) | (non_null > hi)).mean()
        else:
            outlier_share = 0.0

        per_feature[col] = {
            "missing_rate": float(missing_rate),
            "zero_rate": float(zero_rate) if not np.isnan(zero_rate) else None,
            "outlier_share_iqr": float(outlier_share),
            "mean": float(non_null.mean()) if len(non_null) else None,
            "std": float(non_null.std()) if len(non_null) else None,
            "mean_malicious": float(df.loc[df["label"] == 1, col].mean()),
            "mean_benign": float(df.loc[df["label"] == 0, col].mean()),
        }

    # Mutual information and point-biserial correlation against the EMBER label.
    feature_matrix = df[NUMERIC_PROXY_FIELDS].fillna(df[NUMERIC_PROXY_FIELDS].median())
    mi = mutual_info_classif(feature_matrix, df["label"], random_state=RANDOM_SEED)
    mi_scores = dict(zip(NUMERIC_PROXY_FIELDS, mi.tolist(), strict=True))

    pointbiserial = {}
    for col in NUMERIC_PROXY_FIELDS:
        r, p = stats.pointbiserialr(df["label"], feature_matrix[col])
        pointbiserial[col] = {"r": float(r), "p_value": float(p)}

    corr_matrix = feature_matrix.corr(method="pearson")
    corr_matrix.to_csv(PROCESSED_DIR / "eda_ember_correlation_matrix.csv")

    return {
        "sample_size": len(df),
        "class_counts": df["label"].value_counts().to_dict(),
        "per_feature": per_feature,
        "mutual_information": mi_scores,
        "pointbiserial_correlation": pointbiserial,
    }


def make_plots(df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name, color in [(0, "benign", "tab:blue"), (1, "malicious", "tab:red")]:
        subset = df.loc[df["label"] == label, "mean_section_entropy"]
        ax.hist(subset, bins=40, alpha=0.5, label=name, color=color)
    ax.set_xlabel("mean_section_entropy (bits)")
    ax.set_ylabel("count")
    ax.set_title("EMBER sample: mean section entropy by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "mean_section_entropy_by_class.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name, color in [(0, "benign", "tab:blue"), (1, "malicious", "tab:red")]:
        subset = df.loc[df["label"] == label, "imported_function_count"].clip(upper=500)
        ax.hist(subset, bins=40, alpha=0.5, label=name, color=color)
    ax.set_xlabel("imported_function_count (clipped at 500)")
    ax.set_ylabel("count")
    ax.set_title("EMBER sample: imported function count by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "imported_function_count_by_class.png", dpi=120)
    plt.close(fig)


def write_report(bodmas: dict, ember: dict) -> None:
    lines = [
        "# EDA report",
        "",
        "Per roadmap Chunk 1.3. Generated by `python -m training.data.eda`.",
        "",
        "## Why this EDA is split into two independent analyses",
        "",
        "BODMAS carries the ransomware/benign label but ships only its raw binaries'",
        "pre-vectorized, hashed EMBER-format array (`bodmas.npz`) -- not the named,",
        "per-file fields the frozen 23-feature contract needs, and this download did",
        "not include BODMAS's raw PE binaries (a separately gated resource from the",
        "feature/metadata files actually retrieved -- see `docs/datasets.md`). EMBER's",
        "raw JSONL *does* carry named fields close to the 23-feature contract, but",
        "EMBER's label is generic malicious/benign, not ransomware-specific.",
        "",
        "So: BODMAS analysis below is exact but doesn't touch the 23 features.",
        "EMBER analysis below touches (most of) the 23 features but isn't the",
        "ransomware label. Neither substitutes for the other; both are real findings.",
        "",
        "## Part 1 -- BODMAS: class balance, family distribution, and the "
        "TimeDateStamp leakage question",
        "",
        "### Leakage check: does collection time alone separate ransomware "
        "from everything else?",
        "",
        "Mann-Whitney U test on `timestamp` (ransomware vs. all other rows):",
        f"U = {bodmas['mannwhitney_u']:.4e}, p = {bodmas['mannwhitney_p_value']:.4e}.",
        f"Ransomware median timestamp: {bodmas['ransomware_median_timestamp']}.",
        f"Non-ransomware median timestamp: {bodmas['non_ransomware_median_timestamp']}.",
        "",
        "**Decision: keep `timedatestamp` as a feature, but flag it for scrutiny in",
        "the family-disjoint and temporal split scenarios (Chunk 3.1), not drop it.**",
        "The p-value is expected to be extremely small given BODMAS's collection",
        "process (malware and benign samples were gathered over different, only",
        "partially-overlapping windows by construction -- see the BODMAS paper's",
        "collection methodology), so a low p-value here does not by itself mean the",
        'model would be learning "collection date" instead of "is ransomware": the',
        "same caveat applies to distinguishing ransomware from *other malware*, most of",
        "which comes from the same BODMAS collection pipeline and era. What would be a",
        "genuine leakage red flag -- ransomware's time window being cleanly separable",
        "from *benign*, which VOXA must distinguish it from at inference time -- is the",
        "actual risk, and is exactly what the family-disjoint and temporal split",
        "scenarios in Chunk 3.1 are designed to catch empirically (a model that",
        "collapses on the temporal split while doing fine on the random split would be",
        "the confirming signal). Per-timestamp summary statistics: `data/processed/",
        "eda_bodmas_timestamp_stats.csv`.",
        "",
        "### Top 10 ransomware families by row count",
        "",
        "| Family | Rows |",
        "| --- | --- |",
    ]
    for family, count in bodmas["top_ransomware_families"].items():
        lines.append(f"| {family} | {count} |")

    lines += [
        "",
        "Full family breakdown and the allow-list rationale: `docs/family_mapping.md`.",
        "",
        "## Part 2 -- EMBER: proxy-reconstructed feature distributions",
        "",
        f"Sample: {ember['sample_size']} rows from `ember2018/test_features.jsonl`",
        f"({EMBER_SAMPLE_PER_CLASS} malicious + {EMBER_SAMPLE_PER_CLASS} benign,",
        "the file's own labels, class-balanced by construction).",
        "",
        "### Which of the 23 frozen features this reaches",
        "",
        f"- **Exact reconstruction** ({len(EXACT_FIELDS)} fields): {', '.join(EXACT_FIELDS)}",
        f"- **Approximate proxy** ({len(APPROXIMATE_FIELDS)} fields):"
        f" {', '.join(APPROXIMATE_FIELDS)}",
        f"- **Not reconstructable from EMBER's raw JSON at all** ({len(MISSING_FIELDS)}"
        f" fields): {', '.join(MISSING_FIELDS)}. These have no EDA coverage yet and",
        "  remain unverified against any real population until Phase 2's extractor",
        "  runs on actual raw binaries.",
        "",
        "### Per-feature summary (missing/zero rate, outliers, class means)",
        "",
        "| Feature | Missing rate | Zero rate | Outlier share (IQR) | Mean (benign) |"
        " Mean (malicious) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for feat, stats_dict in ember["per_feature"].items():
        zero_rate = stats_dict["zero_rate"]
        zero_str = f"{zero_rate:.3f}" if zero_rate is not None else "n/a"
        lines.append(
            f"| `{feat}` | {stats_dict['missing_rate']:.3f} | {zero_str} | "
            f"{stats_dict['outlier_share_iqr']:.3f} | {stats_dict['mean_benign']:.2f} | "
            f"{stats_dict['mean_malicious']:.2f} |"
        )

    lines += [
        "",
        "### Feature-label association (mutual information, malicious vs. benign)",
        "",
        "| Feature | Mutual information | Point-biserial r | p-value |",
        "| --- | --- | --- | --- |",
    ]
    for feat in NUMERIC_PROXY_FIELDS:
        mi = ember["mutual_information"][feat]
        pb = ember["pointbiserial_correlation"][feat]
        lines.append(f"| `{feat}` | {mi:.4f} | {pb['r']:.4f} | {pb['p_value']:.2e} |")

    lines += [
        "",
        "Highest mutual information features are the strongest early candidates for",
        "driving the model; `mean_section_entropy`, `max_section_entropy` and the",
        "import-related counts are expected to dominate based on the packing/obfuscation",
        "rationale in `docs/feature_spec.md`, and the table above should be read against",
        "that expectation, not blindly -- a full feature-feature correlation matrix is",
        "in `data/processed/eda_ember_correlation_matrix.csv`; two distribution plots",
        "are in `docs/eda_assets/`.",
        "",
        "## What this EDA cannot yet do",
        "",
        "The joint analysis the roadmap's Chunk 1.3 task 1 asks for -- \"the analysis",
        'dataframe of the 23 features plus label plus family metadata" for the actual',
        "ransomware/benign target -- is not possible with what has been acquired so",
        "far, because the only source of that label (BODMAS) did not ship raw binaries",
        "in this download, only its pre-vectorized feature array. This is exactly the",
        "risk the roadmap's A-6 flagged. **Recommended next step before Phase 3",
        "training**: acquire BODMAS's raw binary corpus (separately gated from the",
        "feature/metadata files retrieved here) or a supervisor-approved supplementary",
        "raw ransomware/benign corpus, then re-run this EDA's Part 2 against the real",
        "label using the actual Phase 2 extractor once it exists (Chunk 2.1), not the",
        "EMBER proxy. Until then, the EMBER-based findings above are a preview of",
        "feature behaviour on a large general malicious/benign population, not a",
        "substitute for the ransomware-specific analysis.",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Running BODMAS analysis...")
    bodmas = bodmas_analysis()

    print(f"Sampling {EMBER_SAMPLE_PER_CLASS * 2} EMBER records and reconstructing features...")
    df = sample_ember_records()
    df.to_csv(PROCESSED_DIR / "eda_ember_sample.csv", index=False)

    print("Running EMBER proxy-feature analysis...")
    ember = ember_analysis(df)

    print("Generating plots...")
    make_plots(df)

    print("Writing report...")
    write_report(bodmas, ember)

    print(f"Done. Report: {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
