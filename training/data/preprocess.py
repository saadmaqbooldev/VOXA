"""Fits the preprocessing pipeline on a real feature table and serializes it.
Roadmap Chunk 3.2.

Fits `voxa.core.preprocess.Preprocessor` on the training portion of a features
Parquet table (training/data/build_dataset.py's output format) and serializes the
result to models/preprocessor_v1.joblib for voxa/core/preprocess.py to load at
inference time. Fitting itself needs no labels -- it is unsupervised -- so this
script can run on any real feature table, not only a labelled one.

Run: python -m training.data.preprocess <features.parquet> [--train-frac 0.7]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.preprocess import Preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "models" / "preprocessor_v1.joblib"


def run(features_path: Path, output_path: Path, train_frac: float = 0.7, seed: int = 42) -> dict:
    df = pd.read_parquet(features_path)
    train_df, holdout_df = train_test_split(df, train_size=train_frac, random_state=seed)

    pre = Preprocessor().fit(train_df)
    pre.save(output_path)

    train_transformed = pre.transform(train_df)
    holdout_transformed = pre.transform(holdout_df) if len(holdout_df) else None

    # Training-path / inference-path parity spot-check on one real row, per
    # Chunk 3.2's own validation criterion -- not a substitute for the pytest
    # parity test (tests/unit/test_preprocess.py), which is the one that must
    # stay in CI, but a concrete confirmation on this actual fitted artifact.
    sample_row = train_df.iloc[0]
    via_dataframe = pre.transform(train_df.iloc[[0]])[0]
    via_dict = pre.transform_single(sample_row[list(FEATURE_NAMES)].to_dict())
    parity_ok = bool((via_dataframe == via_dict).all())

    return {
        "features_path": str(features_path),
        "output_path": str(output_path),
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "train_transformed_shape": list(train_transformed.shape),
        "holdout_transformed_shape": (
            list(holdout_transformed.shape) if holdout_transformed is not None else None
        ),
        "single_row_parity_check_passed": parity_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-frac", type=float, default=0.7)
    args = parser.parse_args()

    summary = run(args.features, args.output, train_frac=args.train_frac)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
