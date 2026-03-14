"""Feature engineering: load preprocessed data, create features, save artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running this script from the repo root without installing the package.
# This adds `src/` to sys.path so that `import car_price` works.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from car_price.features import prepare_X


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engineer features from preprocessed data.")

    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Directory containing preprocessed artifacts and where to save features.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts)

    # Load preprocessed data
    df_train = pd.read_csv(artifacts_dir / "df_train.csv")
    df_val = pd.read_csv(artifacts_dir / "df_val.csv")
    df_test = pd.read_csv(artifacts_dir / "df_test.csv")

    # Engineer features
    X_train = prepare_X(df_train)
    X_val = prepare_X(df_val)
    X_test = prepare_X(df_test)

    # Save feature matrices as .npy
    np.save(artifacts_dir / "X_train.npy", X_train)
    np.save(artifacts_dir / "X_val.npy", X_val)
    np.save(artifacts_dir / "X_test.npy", X_test)

    print(f"Features saved to {artifacts_dir}")


if __name__ == "__main__":
    main()
