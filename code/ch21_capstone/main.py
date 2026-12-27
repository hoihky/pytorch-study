"""Chapter 21 lab: end-to-end capstone on synthetic tabular + tiny image + short sequence.

Stages are printed explicitly: generate, split/scale, baseline, fusion model,
train/validate, metrics, slice errors, and checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_curve


N_TABULAR = 4
IMAGE_SIZE = 8
SEQ_LEN = 12
N_CLASSES = 2
CLASS_NAMES = ("keep", "rework")
BATCH_SIZE = 32
EPOCHS = 14
LR = 0.03


class CrateLotDataset(Dataset):
    """One synthetic inspection lot: tabular sensors, 8x8 stamp, humidity trace."""

    def __init__(
        self,
        tabular: torch.Tensor,
        images: torch.Tensor,
        sequences: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        self.tabular = tabular
        self.images = images
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.tabular[idx], self.images[idx], self.sequences[idx], self.labels[idx]


class TabularBaseline(nn.Module):
    """Linear classifier on tabular features only."""

    def __init__(self, in_features: int = N_TABULAR, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)

    def forward(self, tabular: torch.Tensor, images: torch.Tensor | None = None, sequences: torch.Tensor | None = None) -> torch.Tensor:
        return self.linear(tabular)


class FusionInspector(nn.Module):
    """Fuse tabular MLP, tiny CNN stamp encoder, and short-sequence encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.tab = nn.Sequential(
            nn.Linear(N_TABULAR, 16),
            nn.ReLU(),
            nn.Linear(16, 12),
            nn.ReLU(),
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.seq = nn.GRU(input_size=1, hidden_size=10, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(12 + 8 + 10, 16),
            nn.ReLU(),
            nn.Linear(16, N_CLASSES),
        )

    def forward(self, tabular: torch.Tensor, images: torch.Tensor, sequences: torch.Tensor) -> torch.Tensor:
        tab_h = self.tab(tabular)
        img_h = self.cnn(images).flatten(1)
        _, seq_h = self.seq(sequences)
        seq_h = seq_h.squeeze(0)
        fused = torch.cat([tab_h, img_h, seq_h], dim=1)
        return self.head(fused)


def _blob_image(size: int, intensity: float, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cy = np.random.uniform(2.0, size - 3.0)
    cx = np.random.uniform(2.0, size - 3.0)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    img = np.clip(intensity * np.exp(-(dist ** 2) / (2.0 * radius ** 2)), 0.0, 1.0)
    img += np.random.normal(0.0, 0.04, size=img.shape)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def make_crate_lots(n: int = 640) -> dict[str, torch.Tensor]:
    """Generate a fictional crate-inspection dataset with three modalities."""
    tabular = np.zeros((n, N_TABULAR), dtype=np.float32)
    images = np.zeros((n, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    sequences = np.zeros((n, SEQ_LEN, 1), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    moisture_bin = np.zeros(n, dtype=np.int64)

    for i in range(n):
        mass = np.random.normal(18.0, 2.4)
        moisture = np.random.normal(0.42, 0.11)
        dock_temp = np.random.normal(16.0, 3.0)
        days = np.random.uniform(0.5, 9.0)
        bruise = np.random.beta(2.0, 5.0)
        spike = np.random.rand() < 0.28

        seq = 0.40 + 0.03 * np.sin(np.linspace(0, 3.0, SEQ_LEN)) + np.random.normal(0.0, 0.02, SEQ_LEN)
        if spike:
            seq[np.random.randint(3, SEQ_LEN - 1)] += np.random.uniform(0.18, 0.32)
        sequences[i, :, 0] = seq.astype(np.float32)

        radius = 1.1 + 1.6 * bruise
        images[i, 0] = _blob_image(IMAGE_SIZE, intensity=0.45 + 0.5 * bruise, radius=radius)

        tabular[i] = np.array([mass, moisture, dock_temp, days], dtype=np.float32)
        moisture_bin[i] = 1 if moisture > 0.48 else 0

        risk = (
            1.6 * (moisture - 0.40)
            + 1.1 * bruise
            + 0.08 * (days - 4.0)
            + 0.55 * float(spike)
            - 0.03 * (mass - 18.0)
        )
        labels[i] = 1 if risk > 0.55 else 0

    return {
        "tabular": torch.from_numpy(tabular),
        "images": torch.from_numpy(images),
        "sequences": torch.from_numpy(sequences),
        "labels": torch.from_numpy(labels),
        "moisture_bin": torch.from_numpy(moisture_bin),
    }


def split_indices(n: int, n_val: int, n_test: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.random.permutation(n)
    test_idx = idx[:n_test]
    val_idx = idx[n_test : n_test + n_val]
    train_idx = idx[n_test + n_val :]
    return train_idx, val_idx, test_idx


def fit_tabular_scaler(tabular: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = tabular.mean(dim=0)
    std = tabular.std(dim=0).clamp_min(1e-6)
    return mean, std


def apply_tabular_scaler(tabular: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (tabular - mean) / std


def confusion_counts(y_true: torch.Tensor, y_pred: torch.Tensor) -> np.ndarray:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, float]:
    cm = confusion_counts(y_true, y_pred)
    acc = float((y_true == y_pred).float().mean().item())
    tp = float(cm[1, 1])
    fp = float(cm[0, 1])
    fn = float(cm[1, 0])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"acc": acc, "precision": precision, "recall": recall, "f1": f1, "cm": cm}


def print_metrics(title: str, report: dict[str, float]) -> None:
    cm = report["cm"]
    print(f"\n--- {title} ---")
    print(f"acc={report['acc']:.3f}  precision={report['precision']:.3f}  recall={report['recall']:.3f}  f1={report['f1']:.3f}")
    print("confusion matrix rows=true, cols=pred  [keep, rework]")
    print(f"  {cm[0].tolist()}")
    print(f"  {cm[1].tolist()}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    if train:
        model.train()
    else:
        model.eval()
    loss_fn = nn.CrossEntropyLoss()
    losses: list[float] = []
    preds: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for tabular, images, sequences, y in loader:
        tabular = tabular.to(device)
        images = images.to(device)
        sequences = sequences.to(device)
        y = y.to(device)
        if train:
            assert optimizer is not None
            optimizer.zero_grad()
        logits = model(tabular, images, sequences)
        loss = loss_fn(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.item()))
        preds.append(logits.argmax(dim=1).detach().cpu())
        labels.append(y.detach().cpu())
    return float(np.mean(losses)), torch.cat(preds), torch.cat(labels)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    tag: str,
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    print(f"\n=== Stage: train {tag} ===")
    for epoch in range(1, epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, optimizer, device, train=True)
        with torch.no_grad():
            val_loss, val_pred, val_y = run_epoch(model, val_loader, None, device, train=False)
        val_acc = float((val_pred == val_y).float().mean().item())
        history.append(train_loss)
        print(f"  epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")
    return history


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    preds: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for tabular, images, sequences, y in loader:
        logits = model(tabular.to(device), images.to(device), sequences.to(device))
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(y)
    return torch.cat(preds), torch.cat(labels)


def slice_accuracy(y_true: torch.Tensor, y_pred: torch.Tensor, mask: torch.Tensor, name: str) -> None:
    if int(mask.sum()) == 0:
        print(f"  slice {name}: empty")
        return
    acc = float((y_true[mask] == y_pred[mask]).float().mean().item())
    print(f"  slice {name}: n={int(mask.sum())} acc={acc:.3f}")


def save_capstone_checkpoint(path: Path, model: nn.Module, mean: torch.Tensor, std: torch.Tensor, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "tabular_mean": mean,
            "tabular_std": std,
            "metrics": {k: v for k, v in metrics.items() if k != "cm"},
        },
        path,
    )
    print(f"Saved capstone checkpoint to {path}")


def main() -> None:
    set_seed(7)
    device = get_device(prefer_cuda=False)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 21: Capstone Mini Project ===")
    print("Task: fictional crate inspection — keep vs rework")
    print(f"device={device}")

    print("\n=== Stage 1: generate synthetic lots ===")
    data = make_crate_lots()
    n = int(data["labels"].shape[0])
    pos_rate = float(data["labels"].float().mean().item())
    print(f"n={n}  tabular={tuple(data['tabular'].shape)}  images={tuple(data['images'].shape)}  seq={tuple(data['sequences'].shape)}")
    print(f"rework rate={pos_rate:.3f}")

    print("\n=== Stage 2: split and scale tabular features on train only ===")
    train_idx, val_idx, test_idx = split_indices(n, n_val=96, n_test=96)
    mean, std = fit_tabular_scaler(data["tabular"][train_idx])
    tabular_scaled = apply_tabular_scaler(data["tabular"], mean, std)
    print(f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"tabular mean={mean.tolist()}")

    def subset(indices: np.ndarray) -> CrateLotDataset:
        return CrateLotDataset(
            tabular_scaled[indices],
            data["images"][indices],
            data["sequences"][indices],
            data["labels"][indices],
        )

    train_loader = DataLoader(subset(train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(subset(val_idx), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(subset(test_idx), batch_size=BATCH_SIZE, shuffle=False)

    print("\n=== Stage 3: tabular linear baseline ===")
    baseline = TabularBaseline().to(device)
    base_hist = train_model(baseline, train_loader, val_loader, device, epochs=10, lr=0.05, tag="tabular baseline")
    plot_curve(base_hist, "Baseline train loss", "epoch", "loss", save_path=out_dir / "baseline_loss.png")

    print("\n=== Stage 4: fusion model (tabular + tiny image + short sequence) ===")
    fusion = FusionInspector().to(device)
    fusion_hist = train_model(fusion, train_loader, val_loader, device, epochs=EPOCHS, lr=LR, tag="fusion inspector")
    plot_curve(fusion_hist, "Fusion train loss", "epoch", "loss", save_path=out_dir / "fusion_loss.png")

    print("\n=== Stage 5: test metrics ===")
    base_pred, base_y = predict_loader(baseline, test_loader, device)
    fusion_pred, fusion_y = predict_loader(fusion, test_loader, device)
    base_report = classification_report(base_y, base_pred)
    fusion_report = classification_report(fusion_y, fusion_pred)
    print_metrics("baseline test", base_report)
    print_metrics("fusion test", fusion_report)

    print("\n=== Stage 6: slice error analysis on moisture bins ===")
    moisture_test = data["moisture_bin"][test_idx]
    slice_accuracy(fusion_y, fusion_pred, moisture_test == 0, "low/medium moisture")
    slice_accuracy(fusion_y, fusion_pred, moisture_test == 1, "high moisture")

    print("\n=== Stage 7: checkpoint ===")
    save_capstone_checkpoint(out_dir / "fusion_inspector.pt", fusion, mean, std, fusion_report)

    print("\n=== Stage 8: single-lot inference sketch ===")
    fusion.eval()
    sample_tab = tabular_scaled[test_idx[0]].unsqueeze(0).to(device)
    sample_img = data["images"][test_idx[0]].unsqueeze(0).to(device)
    sample_seq = data["sequences"][test_idx[0]].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = fusion(sample_tab, sample_img, sample_seq)
        probs = torch.softmax(logits, dim=1).squeeze(0)
    print(f"true={CLASS_NAMES[int(data['labels'][test_idx[0]])]}  probs={{keep:{float(probs[0]):.3f}, rework:{float(probs[1]):.3f}}}")
    print(f"\nFigures and checkpoint written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
