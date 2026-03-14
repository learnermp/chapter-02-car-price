"""Train the car price regression model."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

# Allow running this script from the repo root without installing the package.
# This adds `src/` to sys.path so that `import car_price` works.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from car_price.model import train_linear_regression_reg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a car price regression model.")

    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Directory containing preprocessed data and features.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/model.pkl",
        help="Path to save the trained model.",
    )
    parser.add_argument(
        "--regularization",
        type=float,
        default=0.01,
        help="L2 regularization strength (ridge).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts)

    # Load features and targets
    X_train = np.load(artifacts_dir / "X_train.npy")
    y_train = np.load(artifacts_dir / "y_train.npy")

    # Train model
    w_0, w = train_linear_regression_reg(X_train, y_train, r=args.regularization)

    # Save model as .pkl
    model = {"w_0": w_0, "w": w}
    with open(args.model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Model trained and saved to {args.model_path}")


if __name__ == "__main__":
    main()
