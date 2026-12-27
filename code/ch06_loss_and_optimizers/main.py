"""Chapter 06 lab: loss comparisons, SGD vs Adam, LR schedule, and gradient clipping."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.seed import set_seed
from code.common.viz import plot_curve, plot_scatter_with_line


N_REG = 120
OUTLIER_COUNT = 10
REG_STEPS = 180
CLS_STEPS = 80
MLP_EPOCHS = 40
BATCH_NOTE = "full-batch demos keep the comparison easy to read"


def make_regression_with_outliers(
    n: int = N_REG,
    outlier_count: int = OUTLIER_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-2.0, 2.0, n)
    y = 1.8 * x - 0.4 + np.random.normal(0.0, 0.25, size=n)
    outlier_idx = np.random.choice(n, size=outlier_count, replace=False)
    y[outlier_idx] += np.random.choice([-1.0, 1.0], size=outlier_count) * np.random.uniform(3.5, 5.5, size=outlier_count)
    return x.astype(np.float32), y.astype(np.float32)


def fit_linear_torch(
    x: np.ndarray,
    y: np.ndarray,
    loss_name: str,
    steps: int = REG_STEPS,
    lr: float = 0.08,
) -> tuple[float, float, list[float]]:
    xt = torch.from_numpy(x).unsqueeze(1)
    yt = torch.from_numpy(y).unsqueeze(1)
    model = nn.Linear(1, 1)
    if loss_name == "mse":
        loss_fn: nn.Module = nn.MSELoss()
    elif loss_name == "mae":
        loss_fn = nn.L1Loss()
    else:
        raise ValueError(f"unknown regression loss: {loss_name}")
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = model(xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    weight = float(model.weight.detach().item())
    bias = float(model.bias.detach().item())
    return weight, bias, history


def make_binary_blobs(n: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    n0 = n // 2
    n1 = n - n0
    x0 = torch.randn(n0, 2) * 0.55 + torch.tensor([-1.0, -0.6])
    x1 = torch.randn(n1, 2) * 0.55 + torch.tensor([1.1, 0.8])
    x = torch.cat([x0, x1], dim=0)
    y = torch.cat([torch.zeros(n0), torch.ones(n1)], dim=0)
    perm = torch.randperm(n)
    return x[perm], y[perm]


def make_multiclass_blobs(n: int = 240) -> tuple[torch.Tensor, torch.Tensor]:
    centers = torch.tensor([[-1.4, 0.2], [1.3, 0.4], [0.0, 1.5]])
    labels = torch.arange(n) % 3
    x = centers[labels] + 0.45 * torch.randn(n, 2)
    perm = torch.randperm(n)
    return x[perm], labels[perm]


def train_binary_bce(steps: int = CLS_STEPS, lr: float = 0.15) -> tuple[list[float], float]:
    x, y = make_binary_blobs()
    model = nn.Linear(2, 1)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x).squeeze(1)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    with torch.no_grad():
        probs = torch.sigmoid(model(x).squeeze(1))
        acc = float(((probs >= 0.5).float() == y).float().mean().item())
    return history, acc


def train_multiclass_ce(steps: int = CLS_STEPS, lr: float = 0.12) -> tuple[list[float], float, float]:
    x, y = make_multiclass_blobs()
    model = nn.Linear(2, 3)
    ce = nn.CrossEntropyLoss()
    nll = nn.NLLLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = ce(logits, y)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    with torch.no_grad():
        logits = model(x)
        ce_after = float(ce(logits, y).item())
        nll_after = float(nll(torch.log_softmax(logits, dim=1), y).item())
        preds = torch.argmax(logits, dim=1)
        acc = float((preds == y).float().mean().item())
    print(f"  after training: CE={ce_after:.6f}  NLL(log_softmax)={nll_after:.6f}")
    return history, acc, nll_after


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_with_optimizer(
    opt_name: str,
    epochs: int = MLP_EPOCHS,
    lr: float = 0.05,
) -> list[float]:
    x, y = make_multiclass_blobs()
    model = TinyClassifier()
    loss_fn = nn.CrossEntropyLoss()
    if opt_name == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    elif opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError(opt_name)
    history: list[float] = []
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    return history


def train_with_schedule(epochs: int = MLP_EPOCHS) -> tuple[list[float], list[float]]:
    x, y = make_multiclass_blobs()
    model = TinyClassifier()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.12)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    losses: list[float] = []
    lrs: list[float] = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        lrs.append(float(opt.param_groups[0]["lr"]))
        scheduler.step()
        if epoch in {1, 10, 11, 20, 21, 30, 31, 40}:
            print(f"  epoch {epoch:02d}  lr={lrs[-1]:.4f}  loss={losses[-1]:.4f}")
    return losses, lrs


def gradient_l2_norm(model: nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().pow(2).sum().item())
    return total ** 0.5


def grad_clip_demo(steps: int = 12) -> tuple[list[float], list[float]]:
    """Show raw vs clipped gradient norms on a deliberately steep problem."""
    x = torch.linspace(-3.0, 3.0, 80).unsqueeze(1)
    y = 4.0 * x + 0.2 * torch.randn_like(x)
    model = nn.Linear(1, 1)
    # Large inputs plus a high LR make unclipped steps jump.
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.35)
    raw_norms: list[float] = []
    clipped_norms: list[float] = []
    max_norm = 1.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x * 8.0), y)
        loss.backward()
        raw_norms.append(gradient_l2_norm(model))
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        clipped_norms.append(gradient_l2_norm(model))
        opt.step()
    return raw_norms, clipped_norms


def main() -> None:
    set_seed(42)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 06: Loss Functions and Optimizers Lab ===")
    print(BATCH_NOTE)

    print("\n--- 1. MSE vs MAE on regression with outliers ---")
    x, y = make_regression_with_outliers()
    w_mse, b_mse, hist_mse = fit_linear_torch(x, y, "mse")
    w_mae, b_mae, hist_mae = fit_linear_torch(x, y, "mae", lr=0.05)
    print(f"MSE fit: w={w_mse:.3f}  b={b_mse:.3f}  (true w=1.8, b=-0.4)")
    print(f"MAE fit: w={w_mae:.3f}  b={b_mae:.3f}")
    print(f"final MSE-loss value={hist_mse[-1]:.4f}  final MAE-loss value={hist_mae[-1]:.4f}")
    x_line = np.linspace(float(x.min()), float(x.max()), 80)
    plot_scatter_with_line(
        x,
        y,
        x_line,
        w_mse * x_line + b_mse,
        title="MSE fit pulled by outliers",
        save_path=out_dir / "mse_fit.png",
    )
    plot_scatter_with_line(
        x,
        y,
        x_line,
        w_mae * x_line + b_mae,
        title="MAE fit more robust to outliers",
        save_path=out_dir / "mae_fit.png",
    )
    plot_curve(hist_mse, "MSE training curve", "step", "MSE", save_path=out_dir / "mse_curve.png")
    plot_curve(hist_mae, "MAE training curve", "step", "MAE", save_path=out_dir / "mae_curve.png")

    print("\n--- 2. BCEWithLogitsLoss on binary blobs ---")
    bce_hist, bce_acc = train_binary_bce()
    print(f"binary accuracy after {CLS_STEPS} steps: {bce_acc:.3f}")
    plot_curve(bce_hist, "BCE with logits", "step", "loss", save_path=out_dir / "bce_curve.png")

    print("\n--- 3. CrossEntropyLoss vs NLLLoss + log_softmax ---")
    ce_hist, ce_acc, nll_after = train_multiclass_ce()
    print(f"multiclass accuracy={ce_acc:.3f}  matching NLL={nll_after:.4f}")
    plot_curve(ce_hist, "Cross-entropy training", "step", "loss", save_path=out_dir / "ce_curve.png")

    print("\n--- 4. SGD vs Adam on the same tiny MLP ---")
    sgd_hist = train_with_optimizer("sgd", lr=0.08)
    adam_hist = train_with_optimizer("adam", lr=0.05)
    print(f"SGD  start={sgd_hist[0]:.4f}  end={sgd_hist[-1]:.4f}")
    print(f"Adam start={adam_hist[0]:.4f}  end={adam_hist[-1]:.4f}")
    plot_curve(sgd_hist, "SGD loss", "epoch", "CE", save_path=out_dir / "sgd_curve.png")
    plot_curve(adam_hist, "Adam loss", "epoch", "CE", save_path=out_dir / "adam_curve.png")

    print("\n--- 5. StepLR schedule ---")
    sched_losses, sched_lrs = train_with_schedule()
    plot_curve(sched_losses, "Loss under StepLR", "epoch", "CE", save_path=out_dir / "schedule_loss.png")
    plot_curve(sched_lrs, "Learning rate under StepLR", "epoch", "lr", save_path=out_dir / "schedule_lr.png")

    print("\n--- 6. Gradient clipping ---")
    raw_norms, clipped_norms = grad_clip_demo()
    print("raw grad norms:    ", [round(v, 3) for v in raw_norms])
    print("clipped grad norms:", [round(v, 3) for v in clipped_norms])
    plot_curve(raw_norms, "Raw gradient L2 norm", "step", "norm", save_path=out_dir / "grad_raw.png")
    plot_curve(
        clipped_norms,
        "Gradient L2 norm after clip (max_norm=1)",
        "step",
        "norm",
        save_path=out_dir / "grad_clipped.png",
    )

    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
