"""Chapter 01 lab: math warm-up — bowl minimization and linear fit via gradient descent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line


def bowl_loss(w: np.ndarray) -> float:
    """Simple quadratic bowl: L(w) = (w0 - 1)^2 + 2*(w1 + 0.5)^2."""
    return float((w[0] - 1.0) ** 2 + 2.0 * (w[1] + 0.5) ** 2)


def bowl_grad(w: np.ndarray) -> np.ndarray:
    """Analytic gradient of bowl_loss."""
    return np.array([2.0 * (w[0] - 1.0), 4.0 * (w[1] + 0.5)], dtype=np.float64)


def run_bowl_descent(
    w_init: np.ndarray,
    learning_rate: float = 0.1,
    steps: int = 40,
) -> tuple[list[np.ndarray], list[float]]:
    """Minimize the bowl with plain gradient descent."""
    w = w_init.astype(np.float64).copy()
    path = [w.copy()]
    losses = [bowl_loss(w)]
    for _ in range(steps):
        g = bowl_grad(w)
        w = w - learning_rate * g
        path.append(w.copy())
        losses.append(bowl_loss(w))
    return path, losses


def make_synthetic_line(
    n: int = 80,
    true_w: float = 2.5,
    true_b: float = -1.0,
    noise_std: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate y = true_w * x + true_b + noise."""
    x = np.linspace(-2.0, 2.0, n)
    noise = np.random.normal(0.0, noise_std, size=n)
    y = true_w * x + true_b + noise
    return x, y


def linear_mse(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    pred = w * x + b
    return float(np.mean((pred - y) ** 2))


def linear_grads(x: np.ndarray, y: np.ndarray, w: float, b: float) -> tuple[float, float]:
    """Gradients of MSE with respect to w and b."""
    n = x.shape[0]
    residual = (w * x + b) - y
    dw = float((2.0 / n) * np.dot(residual, x))
    db = float((2.0 / n) * np.sum(residual))
    return dw, db


def fit_line_gd(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.08,
    steps: int = 120,
) -> tuple[float, float, list[float]]:
    """Fit a 1-D line with gradient descent."""
    w, b = 0.0, 0.0
    history: list[float] = []
    for _ in range(steps):
        loss = linear_mse(x, y, w, b)
        history.append(loss)
        dw, db = linear_grads(x, y, w, b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w, b, history


def chain_rule_demo() -> None:
    """Show a tiny scalar chain: y = (3x + 1)^2, dy/dx at x=2."""
    x = 2.0
    u = 3.0 * x + 1.0
    y = u ** 2
    dy_du = 2.0 * u
    du_dx = 3.0
    dy_dx = dy_du * du_dx
    print("--- Chain-rule scalar demo ---")
    print(f"x={x}, u=3x+1={u}, y=u^2={y}")
    print(f"dy/du={dy_du}, du/dx={du_dx}, dy/dx={dy_dx}")


def main() -> None:
    set_seed(42)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 01: Math Warm-up Lab ===")
    chain_rule_demo()

    w0 = np.array([-2.0, 2.0])
    path, bowl_losses = run_bowl_descent(w0, learning_rate=0.15, steps=35)
    print("\n--- Quadratic bowl descent ---")
    print(f"start w={path[0]}, loss={bowl_losses[0]:.4f}")
    print(f"end   w={path[-1]}, loss={bowl_losses[-1]:.4f}")
    plot_curve(
        bowl_losses,
        title="Bowl loss vs step",
        xlabel="step",
        ylabel="loss",
        save_path=out_dir / "bowl_loss.png",
    )
    plot_contour_path(
        [p[0] for p in path],
        [p[1] for p in path],
        title="Gradient descent path on bowl",
        save_path=out_dir / "bowl_path.png",
    )

    x, y = make_synthetic_line()
    w_hat, b_hat, hist = fit_line_gd(x, y)
    print("\n--- Linear fit via gradient descent ---")
    print(f"estimated w={w_hat:.4f}, b={b_hat:.4f} (true ~ 2.5, -1.0)")
    print(f"final MSE={hist[-1]:.4f}")
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = w_hat * x_line + b_hat
    plot_scatter_with_line(
        x,
        y,
        x_line,
        y_line,
        title="Synthetic line fit",
        save_path=out_dir / "line_fit.png",
    )
    plot_curve(
        hist,
        title="Linear regression MSE vs step",
        xlabel="step",
        ylabel="MSE",
        save_path=out_dir / "line_loss.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
