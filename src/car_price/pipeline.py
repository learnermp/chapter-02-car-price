"""Training pipeline orchestration."""

from __future__ import annotations

import pickle
import numpy as np

from .config import RAW_DATA_PATH
from .data import load_data, train_val_test_split
from .features import prepare_X
from .model import predict, rmse, train_linear_regression_reg


def run_training(
    data_path: str = RAW_DATA_PATH,
    model_path: str | None = None,
    r: float = 0.01,
    random_state: int | None = None,
) -> dict[str, float]:
    """Train the model and return performance metrics."""

    df = load_data(data_path)
    df_train, df_val, df_test = train_val_test_split(df, random_state=random_state)

    # targets (log-transformed prices)
    y_train = np.log1p(df_train["msrp"].values)
    y_val = np.log1p(df_val["msrp"].values)
    y_test = np.log1p(df_test["msrp"].values)

    del df_train["msrp"]
    del df_val["msrp"]
    del df_test["msrp"]

    X_train = prepare_X(df_train)
    X_val = prepare_X(df_val)
    X_test = prepare_X(df_test)

    w_0, w = train_linear_regression_reg(X_train, y_train, r=r)

    y_pred_train = predict(X_train, w_0, w)
    y_pred_val = predict(X_val, w_0, w)
    y_pred_test = predict(X_test, w_0, w)

    metrics = {
        "rmse_train": rmse(y_train, y_pred_train),
        "rmse_val": rmse(y_val, y_pred_val),
        "rmse_test": rmse(y_test, y_pred_test),
    }

    if model_path:
        model = {"w_0": w_0, "w": w}
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    return metrics


def load_model(model_path: str) -> dict[str, np.ndarray | float]:
    """Load a saved model."""

    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_data(model: dict[str, np.ndarray | float], X: np.ndarray) -> np.ndarray:
    """Make predictions using a saved model."""

    w_0 = float(model["w_0"])
    w = np.asarray(model["w"])
    return predict(X, w_0, w)
