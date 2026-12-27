"""Chapter 02 lab: NumPy arrays, broadcasting, and vectorized linear regression."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.ch02_numpy.data import add_bias_column, make_regression_table
from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line


def describe_array(name: str, arr: np.ndarray) -> None:
    """Print the metadata that matters before any numeric work."""
    print(
        f"{name}: shape={arr.shape}, ndim={arr.ndim}, "
        f"dtype={arr.dtype}, size={arr.size}"
    )


def demo_array_basics() -> None:
    """Create arrays, inspect dtype/shape, and show a silent integer trap."""
    print("--- Array basics: creation, dtype, shape ---")
    from_list = np.array([[1, 2, 3], [4, 5, 6]])
    describe_array("from_list", from_list)

    as_float = from_list.astype(np.float64)
    describe_array("as_float", as_float)

    zeros = np.zeros((2, 3), dtype=np.float32)
    ones = np.ones(4, dtype=np.int64)
    grid = np.linspace(0.0, 1.0, num=5)
    describe_array("zeros", zeros)
    describe_array("ones", ones)
    describe_array("grid", grid)

    # Integer arrays truncate division; float arrays keep the fraction.
    ints = np.array([1, 2, 3], dtype=np.int32)
    floats = ints.astype(np.float64)
    print(f"integer division ints / 2 -> {ints / 2}  (promoted by Python 3 /)")
    print(f"floor division ints // 2 -> {ints // 2}")
    print(f"float division floats / 2 -> {floats / 2}")
    print(f"mean of ints={ints.mean():.4f} (NumPy promotes the reduction)")


def demo_indexing_slicing() -> None:
    """Show row/column selection, boolean masks, and view-versus-copy."""
    print("\n--- Indexing, slicing, masks ---")
    table = np.arange(12, dtype=np.float64).reshape(4, 3)
    describe_array("table", table)
    print(f"table =\n{table}")
    print(f"row 1 (table[1])     = {table[1]}")
    print(f"column 2 (table[:, 2]) = {table[:, 2]}")
    print(f"block table[1:3, 0:2] =\n{table[1:3, 0:2]}")

    mask = table[:, 0] >= 6.0
    print(f"mask table[:, 0] >= 6 = {mask}")
    print(f"rows kept by mask =\n{table[mask]}")

    view = table[:, 1]
    view[0] = -99.0
    print(f"after writing through a column view, table[0, 1]={table[0, 1]}")
    snapshot = table[:, 1].copy()
    snapshot[1] = 0.0
    print(f"copy is independent; table[1, 1] still {table[1, 1]}")


def demo_broadcasting() -> None:
    """Center columns by subtracting a (d,) mean from an (n, d) matrix."""
    print("\n--- Broadcasting ---")
    X = np.array(
        [
            [1.0, 10.0, 100.0],
            [2.0, 20.0, 200.0],
            [3.0, 30.0, 300.0],
            [4.0, 40.0, 400.0],
        ],
        dtype=np.float64,
    )
    col_mean = X.mean(axis=0)
    centered = X - col_mean
    describe_array("X", X)
    describe_array("col_mean", col_mean)
    describe_array("centered", centered)
    print(f"col_mean = {col_mean}")
    print(f"centered =\n{centered}")
    print(f"centered column means ~ {centered.mean(axis=0)}")

    row_scale = np.array([1.0, 0.5, 0.25, 0.1], dtype=np.float64).reshape(4, 1)
    scaled = centered * row_scale
    describe_array("row_scale", row_scale)
    describe_array("scaled", scaled)
    print(f"scaled =\n{scaled}")


def column_means_loop(X: np.ndarray) -> np.ndarray:
    """Compute per-column means with Python loops (teaching baseline)."""
    n_samples, n_features = X.shape
    means = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        total = 0.0
        for i in range(n_samples):
            total += float(X[i, j])
        means[j] = total / n_samples
    return means


def demo_vectorization_vs_loop() -> None:
    """Time a nested Python loop against a single axis reduction."""
    print("\n--- Vectorization vs loops ---")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 8))
    t0 = time.perf_counter()
    loop_means = column_means_loop(X)
    t1 = time.perf_counter()
    vec_means = X.mean(axis=0)
    t2 = time.perf_counter()
    max_abs = float(np.max(np.abs(loop_means - vec_means)))
    print(f"loop means  = {np.round(loop_means, 4)}")
    print(f"vector means= {np.round(vec_means, 4)}")
    print(f"max |loop - vector| = {max_abs:.3e}")
    print(f"loop time   = {(t1 - t0) * 1e3:.2f} ms")
    print(f"vector time = {(t2 - t1) * 1e3:.2f} ms")


def demo_matmul_reshape_reductions() -> None:
    """Show matmul shapes, reshape, and reductions used later in the lab."""
    print("\n--- Matmul, reshape, reductions ---")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    w = np.array([0.5, -1.0], dtype=np.float64)
    y_hat = X @ w
    describe_array("X", X)
    describe_array("w", w)
    describe_array("X @ w", y_hat)
    print(f"X @ w = {y_hat}")

    gram = X.T @ X
    describe_array("X.T @ X", gram)
    print(f"X.T @ X =\n{gram}")

    flat = X.reshape(-1)
    restored = flat.reshape(3, 2)
    describe_array("flat", flat)
    describe_array("restored", restored)

    residuals = y_hat - np.array([0.0, 1.0, 2.0])
    print(f"residuals = {residuals}")
    print(f"sum={residuals.sum():.4f}, mean={residuals.mean():.4f}")
    print(f"L2 via sqrt(sum squares)={np.sqrt(np.sum(residuals ** 2)):.4f}")
    print(f"row sums of X = {X.sum(axis=1)}")
    print(f"column max of X = {X.max(axis=0)}")


def predict(X_aug: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Vectorized linear prediction: y_hat = X_aug @ theta."""
    return X_aug @ theta


def mse_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error as a Python float."""
    residual = y_hat - y
    return float(np.mean(residual ** 2))


def mse_grad(X_aug: np.ndarray, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of MSE with respect to theta: (2/n) X^T (y_hat - y)."""
    n_samples = y.shape[0]
    residual = y_hat - y
    return (2.0 / n_samples) * (X_aug.T @ residual)


def fit_linear_gd(
    X_aug: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.12,
    steps: int = 80,
) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
    """Fit theta by plain gradient descent, recording loss and weight path."""
    theta = np.zeros(X_aug.shape[1], dtype=np.float64)
    losses: list[float] = []
    path: list[np.ndarray] = [theta.copy()]
    for step in range(steps):
        y_hat = predict(X_aug, theta)
        loss = mse_loss(y_hat, y)
        losses.append(loss)
        grad = mse_grad(X_aug, y_hat, y)
        theta = theta - learning_rate * grad
        path.append(theta.copy())
        if step == 0 or (step + 1) % 20 == 0 or step == steps - 1:
            print(f"  step {step + 1:3d}  MSE={loss:.6f}  theta={np.round(theta, 4)}")
    final_hat = predict(X_aug, theta)
    losses.append(mse_loss(final_hat, y))
    return theta, losses, path


def closed_form_theta(X_aug: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares solution used only as a numeric sanity check."""
    theta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    return theta.astype(np.float64)


def run_linear_regression(out_dir: Path) -> None:
    """Mini project: synthetic feature matrix + manual vectorized regression."""
    print("\n--- Mini project: vectorized linear regression ---")
    X, y, true_w, true_b = make_regression_table()
    X_aug = add_bias_column(X)
    describe_array("X", X)
    describe_array("y", y)
    describe_array("X_aug", X_aug)
    print(f"true weights={true_w}, true bias={true_b}")
    print(f"first three rows of X:\n{np.round(X[:3], 4)}")
    print(f"first three targets: {np.round(y[:3], 4)}")

    # Feature standardization keeps gradient descent well-scaled.
    feature_mean = X.mean(axis=0)
    feature_std = X.std(axis=0)
    X_std = (X - feature_mean) / feature_std
    X_std_aug = add_bias_column(X_std)
    describe_array("X_std_aug", X_std_aug)
    print(f"standardized column means ~ {np.round(X_std.mean(axis=0), 6)}")
    print(f"standardized column stds  ~ {np.round(X_std.std(axis=0), 6)}")

    print("gradient descent on standardized features:")
    theta_std, losses, path = fit_linear_gd(
        X_std_aug, y, learning_rate=0.15, steps=80
    )
    print(f"initial MSE={losses[0]:.6f}")
    print(f"final   MSE={losses[-1]:.6f}")
    print(f"standardized theta={np.round(theta_std, 4)}")

    # Map standardized coefficients back to the original feature scale.
    w_orig = theta_std[:-1] / feature_std
    b_orig = float(theta_std[-1] - np.sum(theta_std[:-1] * feature_mean / feature_std))
    theta_orig = np.concatenate([w_orig, np.array([b_orig])])
    print(f"recovered weights={np.round(w_orig, 4)}  (true {true_w})")
    print(f"recovered bias   ={b_orig:.4f}  (true {true_b})")

    theta_lstsq = closed_form_theta(X_aug, y)
    print(f"lstsq check theta={np.round(theta_lstsq, 4)}")
    print(
        "max |GD - lstsq| = "
        f"{float(np.max(np.abs(theta_orig - theta_lstsq))):.4e}"
    )

    y_hat = predict(X_aug, theta_orig)
    residual = y_hat - y
    print(f"prediction shape={y_hat.shape}, residual mean={residual.mean():.4e}")
    print(f"residual std={residual.std():.4f}")

    plot_curve(
        losses,
        title="Linear regression MSE vs step",
        xlabel="step",
        ylabel="MSE",
        save_path=out_dir / "regression_loss.png",
    )
    order = np.argsort(y)
    plot_scatter_with_line(
        y,
        y_hat,
        y[order],
        y[order],
        title="Predicted vs actual (identity = perfect fit)",
        save_path=out_dir / "pred_vs_actual.png",
    )
    plot_contour_path(
        [p[0] for p in path],
        [p[1] for p in path],
        title="GD path of standardized feature weights",
        save_path=out_dir / "weight_path.png",
    )


def main() -> None:
    set_seed(42)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 02: NumPy Basics Lab ===")
    demo_array_basics()
    demo_indexing_slicing()
    demo_broadcasting()
    demo_vectorization_vs_loop()
    demo_matmul_reshape_reductions()
    run_linear_regression(out_dir)
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
