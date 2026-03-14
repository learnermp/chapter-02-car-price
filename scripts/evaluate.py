"""Evaluate the trained model on validation and test sets."""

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

from car_price.model import predict, rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained car price model.")

    parser.add_argument(
        "--artifacts",
        type=str,
        default="artifacts",
        help="Directory containing features, targets, and model.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/model.pkl",
        help="Path to the trained model.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="artifacts/metrics.pkl",
        help="Path to save evaluation metrics.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts)

    # Load model
    with open(args.model_path, "rb") as f:
        model = pickle.load(f)
    w_0 = model["w_0"]
    w = model["w"]

    # Load features and targets
    X_val = np.load(artifacts_dir / "X_val.npy")
    y_val = np.load(artifacts_dir / "y_val.npy")
    X_test = np.load(artifacts_dir / "X_test.npy")
    y_test = np.load(artifacts_dir / "y_test.npy")

    # Predict and evaluate
    y_pred_val = predict(X_val, w_0, w)
    y_pred_test = predict(X_test, w_0, w)

    metrics = {
        "rmse_val": rmse(y_val, y_pred_val),
        "rmse_test": rmse(y_test, y_pred_test),
    }

    # Save metrics as .pkl
    with open(args.metrics_path, "wb") as f:
        pickle.dump(metrics, f)

    print("Evaluation completed")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
