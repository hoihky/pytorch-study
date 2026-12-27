"""Chapter 08 lab: multi-input, multi-output regression.

A harbor ferry produces three related targets from four inputs. The lab
compares independent models, one shared multi-output head, and a shared
trunk with separate heads.
"""

from __future__ import annotations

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

N_SAMPLES = 420
TRAIN_FRACTION = 0.75
BATCH_SIZE = 32
EPOCHS = 90
LEARNING_RATE = 0.015
TRUNK_WIDTH = 24
FEATURE_NAMES = ("passengers", "wind_knots", "tide_m", "hour")
TARGET_NAMES = ("crossing_min", "fuel_liters", "deck_rise_c")


class FeatureScaler:
    """Standardize columns with statistics computed on the training split."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler.fit must be called before transform.")
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler.fit must be called before inverse_transform.")
        return x * self.std_ + self.mean_


class IndependentLinearBank(nn.Module):
    """One linear model per target; no shared parameters."""

    def __init__(self, in_features: int, n_targets: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            [nn.Linear(in_features, 1) for _ in range(n_targets)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pieces = [head(x) for head in self.heads]
        return torch.cat(pieces, dim=1)


class SharedMultiOutput(nn.Module):
    """Shared hidden trunk ending in one linear layer with several outputs."""

    def __init__(self, in_features: int, hidden: int, n_targets: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


class SharedTrunkSeparateHeads(nn.Module):
    """Shared representation, then one small head per target."""

    def __init__(self, in_features: int, hidden: int, n_targets: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_targets)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.trunk(x)
        pieces = [head(hidden) for head in self.heads]
        return torch.cat(pieces, dim=1)


def make_ferry_batch(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic ferry logs: four inputs, three continuous outputs."""
    passengers = np.random.uniform(20.0, 180.0, size=n)
    wind_knots = np.random.uniform(0.0, 28.0, size=n)
    tide_m = np.random.uniform(-1.2, 1.6, size=n)
    hour = np.random.uniform(6.0, 21.0, size=n)
    x = np.stack([passengers, wind_knots, tide_m, hour], axis=1).astype(np.float32)

    rush = np.clip((hour - 7.0) / 3.0, 0.0, 1.0) * np.clip((10.5 - hour) / 3.0, 0.0, 1.0)
    evening = np.clip((hour - 16.0) / 2.5, 0.0, 1.0) * np.clip((20.0 - hour) / 2.5, 0.0, 1.0)
    congestion = rush + 0.7 * evening

    crossing_min = (
        18.0
        + 0.035 * passengers
        + 0.42 * wind_knots
        + 1.8 * np.abs(tide_m)
        + 4.5 * congestion
        + np.random.normal(0.0, 0.7, size=n)
    )
    fuel_liters = (
        9.0
        + 0.028 * passengers
        + 0.55 * wind_knots
        + 0.9 * np.maximum(tide_m, 0.0)
        + 1.6 * congestion
        + 0.015 * wind_knots * passengers / 50.0
        + np.random.normal(0.0, 0.45, size=n)
    )
    deck_rise_c = (
        0.4
        + 0.012 * passengers
        + 0.08 * np.maximum(hour - 11.0, 0.0)
        - 0.05 * wind_knots
        + 0.3 * np.maximum(tide_m, 0.0)
        + np.random.normal(0.0, 0.15, size=n)
    )
    y = np.stack([crossing_min, fuel_liters, deck_rise_c], axis=1).astype(np.float32)
    return x, y


def split_train_val(
    x: np.ndarray, y: np.ndarray, train_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_train = int(len(x) * train_fraction)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def per_target_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(y_pred - y_true), axis=0)


def per_target_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((y_pred - y_true) ** 2, axis=0))


@torch.no_grad()
def predict_numpy(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(x).to(device)
    return model(tensor).detach().cpu().numpy()


def train_multioutput(
    model: nn.Module,
    loader: DataLoader,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> list[float]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    history: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y).item())
        history.append(val_loss)
        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:03d}  train={running / max(n_seen, 1):.4f}  "
                f"val={val_loss:.4f}"
            )
    return history


def plot_target_mae_bars(
    results: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    labels = list(results.keys())
    values = np.stack([results[name] for name in labels], axis=0)
    x = np.arange(len(TARGET_NAMES))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(labels):
        ax.bar(x + (i - 1) * width, values[i], width=width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(list(TARGET_NAMES))
    ax.set_ylabel("validation MAE (original units)")
    ax.set_title("Per-target MAE by architecture")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_pred_panels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.65, s=18)
        lo = float(min(y_true[:, i].min(), y_pred[:, i].min()))
        hi = float(max(y_true[:, i].max(), y_pred[:, i].max()))
        ax.plot([lo, hi], [lo, hi], color="crimson", linewidth=1.5)
        ax.set_title(TARGET_NAMES[i])
        ax.set_xlabel("true")
        ax.set_ylabel("pred")
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_model(
    name: str,
    model: nn.Module,
    loader: DataLoader,
    x_val: np.ndarray,
    y_val_scaled: np.ndarray,
    y_val_raw: np.ndarray,
    y_scaler: FeatureScaler,
    device: torch.device,
) -> tuple[list[float], np.ndarray, np.ndarray]:
    print(f"\n--- {name}  params={count_parameters(model)} ---")
    history = train_multioutput(
        model, loader, x_val, y_val_scaled, EPOCHS, LEARNING_RATE, device
    )
    pred_scaled = predict_numpy(model, x_val, device)
    pred_raw = y_scaler.inverse_transform(pred_scaled)
    mae = per_target_mae(y_val_raw, pred_raw)
    rmse = per_target_rmse(y_val_raw, pred_raw)
    for i, target in enumerate(TARGET_NAMES):
        print(f"  {target:14s}  MAE={mae[i]:.4f}  RMSE={rmse[i]:.4f}")
    print(f"  mean MAE={float(mae.mean()):.4f}")
    return history, pred_raw, mae


def main() -> None:
    set_seed(7)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 08: Multiple Regression Lab ===")
    print(f"device={device}")

    x, y = make_ferry_batch(N_SAMPLES)
    x_train, y_train, x_val, y_val = split_train_val(x, y, TRAIN_FRACTION)
    print(f"train X={tuple(x_train.shape)} Y={tuple(y_train.shape)}")
    print(f"val   X={tuple(x_val.shape)} Y={tuple(y_val.shape)}")
    print("input means:", dict(zip(FEATURE_NAMES, np.round(x_train.mean(0), 3))))
    print("target means:", dict(zip(TARGET_NAMES, np.round(y_train.mean(0), 3))))

    x_scaler = FeatureScaler().fit(x_train)
    y_scaler = FeatureScaler().fit(y_train)
    x_train_s = x_scaler.transform(x_train).astype(np.float32)
    x_val_s = x_scaler.transform(x_val).astype(np.float32)
    y_train_s = y_scaler.transform(y_train).astype(np.float32)
    y_val_s = y_scaler.transform(y_val).astype(np.float32)

    loader = make_loader(x_train_s, y_train_s, BATCH_SIZE, shuffle=True)

    hist_ind, pred_ind, mae_ind = run_model(
        "Independent linear bank",
        IndependentLinearBank(in_features=4, n_targets=3),
        loader,
        x_val_s,
        y_val_s,
        y_val,
        y_scaler,
        device,
    )
    hist_shared, pred_shared, mae_shared = run_model(
        "Shared trunk + one multi-output head",
        SharedMultiOutput(in_features=4, hidden=TRUNK_WIDTH, n_targets=3),
        loader,
        x_val_s,
        y_val_s,
        y_val,
        y_scaler,
        device,
    )
    hist_heads, pred_heads, mae_heads = run_model(
        "Shared trunk + separate heads",
        SharedTrunkSeparateHeads(in_features=4, hidden=TRUNK_WIDTH, n_targets=3),
        loader,
        x_val_s,
        y_val_s,
        y_val,
        y_scaler,
        device,
    )

    print("\n=== Mean validation MAE (original units) ===")
    print(f"independent linear : {float(mae_ind.mean()):.4f}")
    print(f"shared multi-output: {float(mae_shared.mean()):.4f}")
    print(f"shared + heads     : {float(mae_heads.mean()):.4f}")

    plot_curve(
        hist_ind,
        title="Independent linear bank: val MSE (scaled targets)",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "independent_loss.png",
    )
    plot_curve(
        hist_shared,
        title="Shared multi-output head: val MSE (scaled targets)",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "shared_head_loss.png",
    )
    plot_curve(
        hist_heads,
        title="Shared trunk + separate heads: val MSE (scaled targets)",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "separate_heads_loss.png",
    )
    plot_target_mae_bars(
        {
            "independent": mae_ind,
            "shared head": mae_shared,
            "separate heads": mae_heads,
        },
        out_dir / "per_target_mae.png",
    )
    plot_pred_panels(
        y_val,
        pred_shared,
        title="Shared multi-output model: predicted vs true",
        save_path=out_dir / "shared_pred_vs_true.png",
    )
    plot_pred_panels(
        y_val,
        pred_heads,
        title="Separate heads: predicted vs true",
        save_path=out_dir / "heads_pred_vs_true.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
