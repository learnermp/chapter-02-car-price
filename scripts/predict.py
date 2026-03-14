"""Run inference with the trained model."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running this script from the repo root without installing the package.
# This adds `src/` to sys.path so that `import car_price` works.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from car_price.data import load_data
from car_price.features import prepare_X
from car_price.model import predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained car price model.")

    parser.add_argument(
        "--data",
        type=str,
        default="data.csv",
        help="Path to the raw CSV file to predict on.",
    )
    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Directory containing the trained model.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/model.pkl",
        help="Path to the trained model.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load model
    with open(args.model_path, "rb") as f:
        model = pickle.load(f)
    w_0 = model["w_0"]
    w = model["w"]

    # Load and prepare data for prediction
    df = load_data(args.data)
    df = df.sample(5, random_state=2).reset_index(drop=True)
    X = prepare_X(df)

    # Predict
    y_pred = predict(X, w_0, w)

    # Convert back to original scale
    df = df.copy()
    df["price_pred"] = pd.Series(y_pred, index=df.index).apply(lambda x: np.expm1(x))

    print(df[["make", "model", "year", "price_pred"]].head())


if __name__ == "__main__":
    main()
