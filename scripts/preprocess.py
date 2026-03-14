"""Preprocess data: load, clean, split, and save artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running this script from the repo root without installing the package.
# This adds `src/` to sys.path so that `import car_price` works.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from car_price.data import load_data, train_val_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess car price data.")

    parser.add_argument(
        "--data",
        type=str,
        default="data.csv",
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Directory to save preprocessed artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2,
        help="Random seed for dataset splitting.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load and preprocess data
    df = load_data(args.data)

    # Split into train/val/test
    df_train, df_val, df_test = train_val_test_split(df, random_state=args.seed)

    # Prepare targets (log-transformed)
    y_train = np.log1p(df_train["msrp"].values)
    y_val = np.log1p(df_val["msrp"].values)
    y_test = np.log1p(df_test["msrp"].values)

    # Remove target from features
    df_train = df_train.drop(columns=["msrp"])
    df_val = df_val.drop(columns=["msrp"])
    df_test = df_test.drop(columns=["msrp"])

    # Save artifacts as .csv for dataframes, .npy for arrays
    artifacts_dir = Path(args.artifacts)
    artifacts_dir.mkdir(exist_ok=True)

    df_train.to_csv(artifacts_dir / "df_train.csv", index=False)
    df_val.to_csv(artifacts_dir / "df_val.csv", index=False)
    df_test.to_csv(artifacts_dir / "df_test.csv", index=False)
    np.save(artifacts_dir / "y_train.npy", y_train)
    np.save(artifacts_dir / "y_val.npy", y_val)
    np.save(artifacts_dir / "y_test.npy", y_test)

    print(f"Preprocessed data saved to {artifacts_dir}")


if __name__ == "__main__":
    main()
