"""Chapter 10 lab: overfitting, early stopping, weight decay, and a small search."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_curve


def make_two_moons(
    n: int,
    noise_std: float = 0.18,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half-circles with additive Gaussian noise."""
    if rng is None:
        rng = np.random.default_rng()
    n0 = n // 2
    n1 = n - n0
    theta0 = rng.uniform(0.0, np.pi, size=n0)
    theta1 = rng.uniform(0.0, np.pi, size=n1)
    x0 = np.stack([np.cos(theta0), np.sin(theta0)], axis=1)
    x1 = np.stack([1.0 - np.cos(theta1), 0.45 - np.sin(theta1)], axis=1)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    x = x + rng.normal(0.0, noise_std, size=x.shape)
    order = rng.permutation(n)
    return x[order].astype(np.float32), y[order]


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


class TinyMLP(nn.Module):
    """Small classifier used as a capacity baseline."""

    def __init__(self, in_dim: int = 2, hidden: int = 8, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WideMLP(nn.Module):
    """High-capacity MLP that can memorize a small noisy training set."""

    def __init__(self, in_dim: int = 2, hidden: int = 128, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == y).float().mean().item())


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * xb.size(0)
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total_n += xb.size(0)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * xb.size(0)
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total_n += xb.size(0)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    patience: int | None = None,
    min_delta: float = 1e-4,
) -> dict[str, list[float] | int | dict]:
    """Train with optional early stopping on validation loss."""
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float] | int | dict] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": 0,
        "stopped_epoch": epochs,
    }
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        va_loss, va_acc = evaluate(model, val_loader, loss_fn, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        improved = va_loss < (best_val - min_delta)
        if improved:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            stale = 0
        else:
            stale += 1

        if patience is not None and stale >= patience:
            history["stopped_epoch"] = epoch
            break

    model.load_state_dict(best_state)
    history["best_state"] = best_state
    return history


def plot_train_val(
    train_values: list[float],
    val_values: list[float],
    title: str,
    ylabel: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_values, linewidth=2, label="train")
    ax.plot(val_values, linewidth=2, label="validation")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_moons(x: np.ndarray, y: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x[y == 0, 0], x[y == 0, 1], alpha=0.75, label="class 0")
    ax.scatter(x[y == 1, 0], x[y == 1, 1], alpha=0.75, label="class 1")
    ax.set_title(title)
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_search_heatmap(
    lrs: list[float],
    decays: list[float],
    scores: np.ndarray,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(scores, cmap="viridis", origin="lower")
    ax.set_xticks(range(len(decays)))
    ax.set_xticklabels([f"{d:g}" for d in decays])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([f"{lr:g}" for lr in lrs])
    ax.set_xlabel("weight decay")
    ax.set_ylabel("learning rate")
    ax.set_title("Validation accuracy grid")
    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            ax.text(j, i, f"{scores[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def generalization_gap(history: dict) -> float:
    return float(history["train_acc"][-1] - history["val_acc"][-1])


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    print("=== Chapter 10: Regularization and Model Selection Lab ===")
    print(f"device={device}")

    n_train, n_val, n_test = 80, 120, 200
    x_train, y_train = make_two_moons(n_train, noise_std=0.22, rng=rng)
    x_val, y_val = make_two_moons(n_val, noise_std=0.22, rng=rng)
    x_test, y_test = make_two_moons(n_test, noise_std=0.22, rng=rng)
    mean, std = standardize_fit(x_train)
    x_train_s = apply_standardize(x_train, mean, std)
    x_val_s = apply_standardize(x_val, mean, std)
    x_test_s = apply_standardize(x_test, mean, std)

    plot_moons(x_train, y_train, "Tiny two-moons training set", out_dir / "train_moons.png")

    batch_size = 16
    train_loader = make_loader(x_train_s, y_train, batch_size, shuffle=True)
    val_loader = make_loader(x_val_s, y_val, batch_size, shuffle=False)
    test_loader = make_loader(x_test_s, y_test, batch_size, shuffle=False)

    print("\n--- 1) Overfitting demo: wide MLP, no regularization ---")
    set_seed(42)
    overfit_model = WideMLP()
    overfit_hist = fit_model(
        overfit_model,
        train_loader,
        val_loader,
        device,
        epochs=220,
        lr=1e-2,
        weight_decay=0.0,
        patience=None,
    )
    overfit_test_loss, overfit_test_acc = evaluate(
        overfit_model, test_loader, nn.CrossEntropyLoss(), device
    )
    min_val_loss = min(overfit_hist["val_loss"])
    min_val_epoch = int(np.argmin(overfit_hist["val_loss"])) + 1
    print(
        f"final train acc={overfit_hist['train_acc'][-1]:.3f}  "
        f"val acc={overfit_hist['val_acc'][-1]:.3f}  "
        f"test acc={overfit_test_acc:.3f}"
    )
    print(
        f"train loss {overfit_hist['train_loss'][0]:.3f} -> {overfit_hist['train_loss'][-1]:.4f}  "
        f"val loss min={min_val_loss:.3f} at epoch {min_val_epoch}, "
        f"final val loss={overfit_hist['val_loss'][-1]:.3f}"
    )
    print(f"generalization gap (train-val acc)={generalization_gap(overfit_hist):.3f}")
    plot_train_val(
        overfit_hist["train_loss"],
        overfit_hist["val_loss"],
        "Overfitting: train vs validation loss",
        "cross-entropy",
        out_dir / "overfit_loss.png",
    )
    plot_train_val(
        overfit_hist["train_acc"],
        overfit_hist["val_acc"],
        "Overfitting: train vs validation accuracy",
        "accuracy",
        out_dir / "overfit_acc.png",
    )

    print("\n--- 2) Early stopping on the same wide MLP ---")
    set_seed(42)
    early_model = WideMLP()
    early_hist = fit_model(
        early_model,
        train_loader,
        val_loader,
        device,
        epochs=220,
        lr=1e-2,
        weight_decay=0.0,
        patience=18,
        min_delta=1e-4,
    )
    early_test_loss, early_test_acc = evaluate(
        early_model, test_loader, nn.CrossEntropyLoss(), device
    )
    restored_val_loss, restored_val_acc = evaluate(
        early_model, val_loader, nn.CrossEntropyLoss(), device
    )
    print(
        f"stopped at epoch {early_hist['stopped_epoch']}  "
        f"best epoch {early_hist['best_epoch']}"
    )
    print(
        f"restored val loss={restored_val_loss:.3f}  val acc={restored_val_acc:.3f}  "
        f"test acc={early_test_acc:.3f}"
    )
    print(
        f"unregularized final val loss was {overfit_hist['val_loss'][-1]:.3f}; "
        f"early stopping keeps the epoch-{early_hist['best_epoch']} checkpoint"
    )
    plot_train_val(
        early_hist["train_loss"],
        early_hist["val_loss"],
        "Early stopping: train vs validation loss",
        "cross-entropy",
        out_dir / "early_stop_loss.png",
    )
    plot_curve(
        early_hist["val_loss"],
        title="Early-stopping validation loss",
        xlabel="epoch",
        ylabel="val loss",
        save_path=out_dir / "early_stop_val_loss.png",
    )

    print("\n--- 3) Weight decay on the wide MLP ---")
    set_seed(42)
    decay_model = WideMLP()
    decay_hist = fit_model(
        decay_model,
        train_loader,
        val_loader,
        device,
        epochs=220,
        lr=1e-2,
        weight_decay=1e-2,
        patience=None,
    )
    decay_test_loss, decay_test_acc = evaluate(
        decay_model, test_loader, nn.CrossEntropyLoss(), device
    )
    print(
        f"weight_decay=1e-2  train acc={decay_hist['train_acc'][-1]:.3f}  "
        f"val acc={decay_hist['val_acc'][-1]:.3f}  test acc={decay_test_acc:.3f}"
    )
    print(f"generalization gap={generalization_gap(decay_hist):.3f}")
    plot_train_val(
        decay_hist["train_loss"],
        decay_hist["val_loss"],
        "Weight decay: train vs validation loss",
        "cross-entropy",
        out_dir / "weight_decay_loss.png",
    )

    print("\n--- 4) Small MLP capacity baseline ---")
    set_seed(42)
    tiny_model = TinyMLP()
    tiny_hist = fit_model(
        tiny_model,
        train_loader,
        val_loader,
        device,
        epochs=220,
        lr=1e-2,
        weight_decay=0.0,
        patience=None,
    )
    tiny_test_loss, tiny_test_acc = evaluate(
        tiny_model, test_loader, nn.CrossEntropyLoss(), device
    )
    print(
        f"tiny MLP  train acc={tiny_hist['train_acc'][-1]:.3f}  "
        f"val acc={tiny_hist['val_acc'][-1]:.3f}  test acc={tiny_test_acc:.3f}"
    )
    plot_train_val(
        tiny_hist["train_loss"],
        tiny_hist["val_loss"],
        "Tiny MLP: train vs validation loss",
        "cross-entropy",
        out_dir / "tiny_mlp_loss.png",
    )

    print("\n--- 5) Hyperparameter search over lr and weight decay ---")
    lrs = [3e-3, 1e-2, 3e-2]
    decays = [0.0, 1e-3, 1e-2]
    scores = np.zeros((len(lrs), len(decays)), dtype=np.float64)
    best = {
        "val_loss": float("inf"),
        "val_acc": -1.0,
        "lr": None,
        "weight_decay": None,
        "test_acc": None,
    }

    for i, lr in enumerate(lrs):
        for j, wd in enumerate(decays):
            set_seed(42)
            candidate = WideMLP()
            hist = fit_model(
                candidate,
                train_loader,
                val_loader,
                device,
                epochs=120,
                lr=lr,
                weight_decay=wd,
                patience=16,
            )
            val_loss, val_acc = evaluate(candidate, val_loader, nn.CrossEntropyLoss(), device)
            _, test_acc = evaluate(candidate, test_loader, nn.CrossEntropyLoss(), device)
            scores[i, j] = val_acc
            print(
                f"lr={lr:g}  wd={wd:g}  val_loss={val_loss:.3f}  val_acc={val_acc:.3f}  "
                f"test_acc={test_acc:.3f}  stopped={hist['stopped_epoch']}"
            )
            if val_loss < best["val_loss"]:
                best = {
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "lr": lr,
                    "weight_decay": wd,
                    "test_acc": test_acc,
                }

    plot_search_heatmap(lrs, decays, scores, out_dir / "search_heatmap.png")
    print(
        "\nSelected by validation loss: "
        f"lr={best['lr']:g}  weight_decay={best['weight_decay']:g}  "
        f"val_loss={best['val_loss']:.3f}  val_acc={best['val_acc']:.3f}  "
        f"held-out test_acc={best['test_acc']:.3f}"
    )

    print("\n--- Summary ---")
    print(f"overfit wide MLP test acc     : {overfit_test_acc:.3f}")
    print(f"early-stopped wide MLP test   : {early_test_acc:.3f}")
    print(f"weight-decay wide MLP test    : {decay_test_acc:.3f}")
    print(f"tiny MLP test                 : {tiny_test_acc:.3f}")
    print(f"search winner test            : {best['test_acc']:.3f}")
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
