"""Chapter 07 lab: single-output regression with linear and shallow MLP models.

The toy task is greenhouse stem length. Three input features live on very
different numeric scales, so the lab also shows why feature scaling matters.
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
from code.common.viz import plot_curve, plot_scatter_with_line

N_SAMPLES = 360
TRAIN_FRACTION = 0.75
BATCH_SIZE = 32
EPOCHS = 80
SGD_EPOCHS = 80
ADAM_LR = 0.02
SGD_LR_RAW = 0.00015
SGD_LR_SCALED = 0.08
HIDDEN_WIDTH = 16
NOISE_STD = 0.35
FEATURE_NAMES = ("lamp_hours", "humidity_pct", "fertilizer_g")


class LinearRegressor(nn.Module):
    """Single linear map from features to one continuous target."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ShallowMLP(nn.Module):
    """One hidden layer with ReLU, then a linear readout."""

    def __init__(self, in_features: int, hidden_width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureScaler:
    """Train-only standardization: subtract mean, divide by std."""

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


def make_greenhouse_batch(n: int, noise_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic stem length from lamp hours, humidity, and fertilizer."""
    lamp_hours = np.random.uniform(2.0, 16.0, size=n)
    humidity_pct = np.random.uniform(35.0, 90.0, size=n)
    fertilizer_g = np.random.uniform(0.2, 4.5, size=n)
    x = np.stack([lamp_hours, humidity_pct, fertilizer_g], axis=1).astype(np.float32)

    moisture = humidity_pct / 100.0
    stem_cm = (
        4.0
        + 0.85 * lamp_hours
        + 6.5 * moisture
        + 1.4 * fertilizer_g
        + 0.18 * lamp_hours * fertilizer_g
        - 0.04 * (lamp_hours - 10.0) ** 2
    )
    stem_cm = stem_cm + np.random.normal(0.0, noise_std, size=n)
    y = stem_cm.astype(np.float32).reshape(-1, 1)
    return x, y


def split_train_val(
    x: np.ndarray, y: np.ndarray, train_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_train = int(len(x) * train_fraction)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_numpy(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(x).to(device)
    pred = model(tensor).detach().cpu().numpy()
    return pred


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_pred - y_true
    mse = float(np.mean(residual**2))
    mae = float(np.mean(np.abs(residual)))
    return {"mse": mse, "mae": mae, "rmse": float(np.sqrt(mse))}


def train_regressor(
    model: nn.Module,
    loader: DataLoader,
    x_val: np.ndarray,
    y_val: np.ndarray,
    loss_fn: nn.Module,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    optimizer_name: str = "adam",
) -> list[float]:
    model.to(device)
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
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
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            train_loss = running / max(n_seen, 1)
            print(f"  epoch {epoch:03d}  train={train_loss:.4f}  val={val_loss:.4f}")
    return history


def plot_pred_vs_true(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_pred, alpha=0.65)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], color="crimson", linewidth=2, label="perfect fit")
    ax.set_xlabel("true stem length (cm)")
    ax.set_ylabel("predicted stem length (cm)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_feature_scales(x: np.ndarray, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([x[:, i] for i in range(x.shape[1])], tick_labels=list(FEATURE_NAMES))
    ax.set_title("Raw feature scales before standardization")
    ax.set_ylabel("raw value")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def run_experiment(
    name: str,
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    loss_fn: nn.Module,
    device: torch.device,
    y_val_raw: np.ndarray,
    y_scaler: FeatureScaler | None = None,
    learning_rate: float = ADAM_LR,
    epochs: int = EPOCHS,
    optimizer_name: str = "adam",
) -> tuple[nn.Module, list[float], dict[str, float], np.ndarray]:
    print(f"\n--- {name} ---")
    loader = make_loader(x_train, y_train, BATCH_SIZE, shuffle=True)
    history = train_regressor(
        model,
        loader,
        x_val,
        y_val,
        loss_fn,
        epochs,
        learning_rate,
        device,
        optimizer_name=optimizer_name,
    )
    pred = predict_numpy(model, x_val, device)
    if y_scaler is not None:
        pred = y_scaler.inverse_transform(pred)
    metrics = regression_metrics(y_val_raw, pred)
    print(
        f"  val MSE={metrics['mse']:.4f}  MAE={metrics['mae']:.4f}  "
        f"RMSE={metrics['rmse']:.4f}"
    )
    return model, history, metrics, pred


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 07: Regression Networks Lab ===")
    print(f"device={device}")

    x, y = make_greenhouse_batch(N_SAMPLES, NOISE_STD)
    x_train, y_train, x_val, y_val = split_train_val(x, y, TRAIN_FRACTION)
    print(f"train X={tuple(x_train.shape)} y={tuple(y_train.shape)}")
    print(f"val   X={tuple(x_val.shape)} y={tuple(y_val.shape)}")
    print("raw feature means:", np.round(x_train.mean(axis=0), 3))
    print("raw feature stds: ", np.round(x_train.std(axis=0), 3))
    plot_feature_scales(x_train, out_dir / "raw_feature_scales.png")

    x_scaler = FeatureScaler().fit(x_train)
    y_scaler = FeatureScaler().fit(y_train)
    x_train_s = x_scaler.transform(x_train).astype(np.float32)
    x_val_s = x_scaler.transform(x_val).astype(np.float32)
    y_train_s = y_scaler.transform(y_train).astype(np.float32)
    y_val_s = y_scaler.transform(y_val).astype(np.float32)
    print("scaled feature means:", np.round(x_train_s.mean(axis=0), 3))
    print("scaled feature stds: ", np.round(x_train_s.std(axis=0), 3))
    print(f"target mean={float(y_train.mean()):.3f}  std={float(y_train.std()):.3f}")

    _, hist_raw, metrics_raw, _ = run_experiment(
        "Linear + SGD on RAW features",
        LinearRegressor(in_features=3),
        x_train,
        y_train,
        x_val,
        y_val,
        nn.MSELoss(),
        device,
        y_val_raw=y_val,
        learning_rate=SGD_LR_RAW,
        epochs=SGD_EPOCHS,
        optimizer_name="sgd",
    )
    _, hist_scaled, metrics_scaled, pred_linear = run_experiment(
        "Linear + SGD on SCALED features and target",
        LinearRegressor(in_features=3),
        x_train_s,
        y_train_s,
        x_val_s,
        y_val_s,
        nn.MSELoss(),
        device,
        y_val_raw=y_val,
        y_scaler=y_scaler,
        learning_rate=SGD_LR_SCALED,
        epochs=SGD_EPOCHS,
        optimizer_name="sgd",
    )
    _, hist_mlp_mse, metrics_mlp_mse, pred_mlp = run_experiment(
        "Shallow MLP on SCALED data + MSE",
        ShallowMLP(in_features=3, hidden_width=HIDDEN_WIDTH),
        x_train_s,
        y_train_s,
        x_val_s,
        y_val_s,
        nn.MSELoss(),
        device,
        y_val_raw=y_val,
        y_scaler=y_scaler,
    )
    _, hist_mlp_mae, metrics_mlp_mae, _ = run_experiment(
        "Shallow MLP on SCALED data + MAE",
        ShallowMLP(in_features=3, hidden_width=HIDDEN_WIDTH),
        x_train_s,
        y_train_s,
        x_val_s,
        y_val_s,
        nn.L1Loss(),
        device,
        y_val_raw=y_val,
        y_scaler=y_scaler,
    )

    print("\n=== Validation summary ===")
    rows = [
        ("linear SGD raw", metrics_raw),
        ("linear SGD scaled", metrics_scaled),
        ("shallow MLP MSE", metrics_mlp_mse),
        ("shallow MLP MAE-train", metrics_mlp_mae),
    ]
    for label, metrics in rows:
        print(
            f"{label:24s}  MSE={metrics['mse']:.4f}  "
            f"MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}"
        )

    plot_curve(
        hist_raw,
        title="Linear + SGD + raw features: val MSE",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "linear_raw_loss.png",
    )
    plot_curve(
        hist_scaled,
        title="Linear + SGD + scaled data: val MSE (scaled units)",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "linear_scaled_loss.png",
    )
    plot_curve(
        hist_mlp_mse,
        title="Shallow MLP + MSE: val MSE (scaled units)",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "mlp_mse_loss.png",
    )
    plot_curve(
        hist_mlp_mae,
        title="Shallow MLP + MAE: val MAE (scaled units)",
        xlabel="epoch",
        ylabel="MAE",
        save_path=out_dir / "mlp_mae_loss.png",
    )

    order = np.argsort(x_val[:, 0])
    plot_scatter_with_line(
        x_val[:, 0],
        y_val[:, 0],
        x_val[order, 0],
        pred_mlp[order, 0],
        title="MLP predictions vs lamp hours (val)",
        save_path=out_dir / "mlp_vs_lamp_hours.png",
    )
    plot_pred_vs_true(
        y_val[:, 0],
        pred_linear[:, 0],
        title="Linear scaled model: predicted vs true",
        save_path=out_dir / "linear_pred_vs_true.png",
    )
    plot_pred_vs_true(
        y_val[:, 0],
        pred_mlp[:, 0],
        title="Shallow MLP: predicted vs true",
        save_path=out_dir / "mlp_pred_vs_true.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
