"""Synthetic tabular data for the Chapter 02 NumPy linear-regression lab."""

from __future__ import annotations

import numpy as np


# Two input features keep the weight path plottable as a 2-D trajectory.
DEFAULT_TRUE_WEIGHTS = np.array([1.75, -0.85], dtype=np.float64)
DEFAULT_TRUE_BIAS = 0.40


def make_regression_table(
    n_samples: int = 160,
    true_weights: np.ndarray | None = None,
    true_bias: float = DEFAULT_TRUE_BIAS,
    noise_std: float = 0.28,
    feature_low: float = -2.0,
    feature_high: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build a noisy linear table: y = X @ w + b + noise.

    Returns
    -------
    X : ndarray, shape (n_samples, n_features), dtype float64
        Feature matrix. Each row is one observation.
    y : ndarray, shape (n_samples,), dtype float64
        Target vector.
    weights : ndarray, shape (n_features,), dtype float64
        Ground-truth coefficients used to generate y.
    bias : float
        Ground-truth intercept used to generate y.
    """
    weights = (
        DEFAULT_TRUE_WEIGHTS.copy()
        if true_weights is None
        else np.asarray(true_weights, dtype=np.float64)
    )
    n_features = int(weights.shape[0])
    X = np.random.uniform(feature_low, feature_high, size=(n_samples, n_features))
    noise = np.random.normal(0.0, noise_std, size=n_samples)
    y = X @ weights + true_bias + noise
    return X.astype(np.float64), y.astype(np.float64), weights, float(true_bias)


def add_bias_column(X: np.ndarray) -> np.ndarray:
    """Append a column of ones so a single matmul can include the intercept.

    If X has shape (n, d), the result has shape (n, d + 1).
    """
    n_samples = X.shape[0]
    ones = np.ones((n_samples, 1), dtype=X.dtype)
    return np.concatenate([X, ones], axis=1)
