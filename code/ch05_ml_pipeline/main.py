"""Chapter 05 lab: full train/val/test pipeline with nn.Module, logging, and checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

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


N_SAMPLES = 720
N_FEATURES = 6
N_CLASSES = 3
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
BATCH_SIZE = 32
HIDDEN = 24
EPOCHS = 35
LEARNING_RATE = 0.03
WEIGHT_DECAY = 1e-4
LOG_EVERY = 5


def make_greenhouse_table(
    n: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_classes: int = N_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic greenhouse readings mapped to three climate-stress classes."""
    centers = np.array(
        [
            [-1.2, 0.8, -0.4, 0.3, -0.6, 0.5],
            [0.9, -0.7, 0.6, -0.2, 0.8, -0.4],
            [0.1, 0.2, 1.1, 0.9, -0.3, 0.7],
        ],
        dtype=np.float64,
    )
    labels = np.random.randint(0, n_classes, size=n)
    noise = np.random.normal(0.0, 0.55, size=(n, n_features))
    features = centers[labels] + noise
    # Mix in two weakly informative extra scales so the pipeline must still split/scale.
    features[:, 0] = 18.0 + 4.5 * features[:, 0]
    features[:, 3] = 40.0 + 12.0 * features[:, 3]
    return features.astype(np.float32), labels.astype(np.int64)


def split_arrays(
    features: np.ndarray,
    labels: np.ndarray,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[np.ndarray, ...]:
    n = features.shape[0]
    order = np.random.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]
    return (
        features[train_idx],
        labels[train_idx],
        features[val_idx],
        labels[val_idx],
        features[test_idx],
        labels[test_idx],
    )


def fit_standardizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


class ClimateMLP(nn.Module):
    """Small classifier: Linear -> ReLU -> Linear -> class logits."""

    def __init__(self, n_features: int = N_FEATURES, hidden: int = HIDDEN, n_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(labels),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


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
    total_count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == yb).sum().item())
        total_count += int(xb.shape[0])
    return total_loss / total_count, total_correct / total_count


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * xb.shape[0]
        total_count += int(xb.shape[0])
    return total_loss / total_count


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    val_loss: float,
    val_acc: float,
) -> None:
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "val_loss": val_loss,
        "val_acc": val_acc,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optim_state"])
    return payload


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / "best_climate_mlp.pt"

    print("=== Chapter 05: ML Pipeline Lab ===")
    print(f"device={device}")

    features, labels = make_greenhouse_table()
    x_train, y_train, x_val, y_val, x_test, y_test = split_arrays(features, labels)
    mean, std = fit_standardizer(x_train)
    x_train = apply_standardizer(x_train, mean, std)
    x_val = apply_standardizer(x_val, mean, std)
    x_test = apply_standardizer(x_test, mean, std)

    print(
        f"splits  train={x_train.shape[0]}  val={x_val.shape[0]}  test={x_test.shape[0]}  "
        f"features={x_train.shape[1]}  classes={N_CLASSES}"
    )
    print(f"train class counts={np.bincount(y_train, minlength=N_CLASSES).tolist()}")

    train_loader = make_loader(x_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(x_val, y_val, BATCH_SIZE, shuffle=False)
    test_loader = make_loader(x_test, y_test, BATCH_SIZE, shuffle=False)

    model = ClimateMLP().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters={n_params}")
    print(f"batches/epoch train={len(train_loader)}  val={len(val_loader)}  test={len(test_loader)}")

    history_train: list[float] = []
    history_val: list[float] = []
    history_val_acc: list[float] = []
    best_val = float("inf")
    best_epoch = -1

    print("\n--- Training loop ---")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        history_train.append(train_loss)
        history_val.append(val_loss)
        history_val_acc.append(val_acc)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_epoch = epoch
            save_checkpoint(ckpt_path, epoch, model, optimizer, val_loss, val_acc)

        if epoch == 1 or epoch % LOG_EVERY == 0 or epoch == EPOCHS or improved:
            marker = "  *saved*" if improved else ""
            print(
                f"epoch {epoch:02d}  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}{marker}"
            )

    print(f"\nBest validation loss={best_val:.4f} at epoch {best_epoch}")
    print(f"Checkpoint written to {ckpt_path}")

    restored = ClimateMLP().to(device)
    payload = load_checkpoint(ckpt_path, restored)
    restored.to(device)
    test_loss, test_acc = evaluate(restored, test_loader, loss_fn, device)
    print("\n--- Held-out test after restoring best checkpoint ---")
    print(f"restored epoch={payload['epoch']}  recorded val_acc={payload['val_acc']:.3f}")
    print(f"test_loss={test_loss:.4f}  test_acc={test_acc:.3f}")

    plot_curve(
        history_train,
        title="Training loss vs epoch",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "train_loss.png",
    )
    plot_curve(
        history_val,
        title="Validation loss vs epoch",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "val_loss.png",
    )
    plot_curve(
        history_val_acc,
        title="Validation accuracy vs epoch",
        xlabel="epoch",
        ylabel="accuracy",
        save_path=out_dir / "val_accuracy.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
