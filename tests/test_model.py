import numpy as np

from car_price.model import train_linear_regression, predict, rmse


def test_train_and_predict_linear_regression():
    # simple data where y = 1 + 2*x
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 5.0, 7.0])

    w0, w = train_linear_regression(X, y)
    y_pred = predict(X, w0, w)

    assert np.allclose(w0, 1.0, atol=1e-6)
    assert np.allclose(w[0], 2.0, atol=1e-6)
    assert np.allclose(y_pred, y, atol=1e-6)


def test_rmse_zero_when_exact_match():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert rmse(y_true, y_pred) == 0.0
