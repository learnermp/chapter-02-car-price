"""Model training and inference for linear regression."""

from __future__ import annotations

import numpy as np


def train_linear_regression(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Train linear regression using the normal equation.

    Returns (bias, weights).
    """

    ones = np.ones(X.shape[0])
    X_design = np.column_stack([ones, X])

    XTX = X_design.T.dot(X_design)
    XTX_inv = np.linalg.inv(XTX)
    w = XTX_inv.dot(X_design.T).dot(y)

    return w[0], w[1:]


def train_linear_regression_reg(
    X: np.ndarray, y: np.ndarray, r: float = 0.0
) -> tuple[float, np.ndarray]:
    """Train ridge regression (L2 regularization) using the normal equation."""

    ones = np.ones(X.shape[0])
    X_design = np.column_stack([ones, X])

    XTX = X_design.T.dot(X_design)
    reg = r * np.eye(XTX.shape[0])
    XTX = XTX + reg

    XTX_inv = np.linalg.inv(XTX)
    w = XTX_inv.dot(X_design.T).dot(y)

    return w[0], w[1:]


def predict(X: np.ndarray, w_0: float, w: np.ndarray) -> np.ndarray:
    """Compute predictions given weights."""

    return w_0 + X.dot(w)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""

    error = y_pred - y_true
    mse = (error ** 2).mean()
    return float(np.sqrt(mse))
