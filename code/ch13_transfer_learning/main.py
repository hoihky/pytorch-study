"""Chapter 13 lab: in-lab pretrained backbone, then freeze vs fine-tune."""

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


IMG_SIZE = 16
SOURCE_CLASSES = ("hbar", "vbar", "cross", "blob")
TARGET_CLASSES = ("diag", "ring", "checker")


def _blank(size: int = IMG_SIZE) -> np.ndarray:
    return np.zeros((size, size), dtype=np.float32)


def draw_hbar(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    thickness = int(rng.integers(1, 3))
    row = int(rng.integers(2, IMG_SIZE - thickness - 1))
    img[row : row + thickness, 1 : IMG_SIZE - 1] = 1.0
    return img


def draw_vbar(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    thickness = int(rng.integers(1, 3))
    col = int(rng.integers(2, IMG_SIZE - thickness - 1))
    img[1 : IMG_SIZE - 1, col : col + thickness] = 1.0
    return img


def draw_cross(rng: np.random.Generator) -> np.ndarray:
    return np.maximum(draw_hbar(rng), draw_vbar(rng))


def draw_blob(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    cy = float(rng.uniform(5.0, 10.0))
    cx = float(rng.uniform(5.0, 10.0))
    radius = float(rng.uniform(2.2, 3.6))
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    img[mask] = 1.0
    return img


def draw_diag(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    offset = int(rng.integers(-2, 3))
    for i in range(IMG_SIZE):
        j = i + offset
        if 0 <= j < IMG_SIZE:
            img[i, j] = 1.0
            if j + 1 < IMG_SIZE:
                img[i, j + 1] = 0.7
    return img


def draw_ring(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    cy = float(rng.uniform(6.5, 9.5))
    cx = float(rng.uniform(6.5, 9.5))
    radius = float(rng.uniform(3.2, 4.4))
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    img[(dist >= radius - 0.9) & (dist <= radius + 0.6)] = 1.0
    return img


def draw_checker(rng: np.random.Generator) -> np.ndarray:
    img = _blank()
    cell = 2
    phase = int(rng.integers(0, 2))
    for r in range(IMG_SIZE):
        for c in range(IMG_SIZE):
            if ((r // cell) + (c // cell) + phase) % 2 == 0:
                img[r, c] = 1.0
    # Keep a quiet border so the pattern is local, then jitter by a roll.
    img[:1, :] = 0
    img[-1:, :] = 0
    img[:, :1] = 0
    img[:, -1:] = 0
    shift_r = int(rng.integers(0, 2))
    shift_c = int(rng.integers(0, 2))
    return np.roll(np.roll(img, shift_r, axis=0), shift_c, axis=1)


SOURCE_DRAWERS = (draw_hbar, draw_vbar, draw_cross, draw_blob)
TARGET_DRAWERS = (draw_diag, draw_ring, draw_checker)


def make_dataset(
    drawers: tuple,
    n_per_class: int,
    rng: np.random.Generator,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []
    for cls, drawer in enumerate(drawers):
        for _ in range(n_per_class):
            img = drawer(rng)
            img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
            img = np.clip(img, 0.0, 1.0)
            images.append(img)
            labels.append(cls)
    x = np.stack(images, axis=0)[:, None, :, :]
    y = np.asarray(labels, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]


class TinyBackbone(nn.Module):
    """Shared convolutional trunk used as the in-lab 'pretrained' encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.out_dim = 16 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class TransferNet(nn.Module):
    def __init__(self, backbone: TinyBackbone, n_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(backbone.out_dim, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def set_backbone_trainable(model: TransferNet, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    backbone_lr: float | None = None,
    log_every: int = 1,
) -> dict[str, list[float]]:
    model = model.to(device)
    if backbone_lr is None:
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
    else:
        opt = torch.optim.Adam(
            [
                {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
                {"params": model.head.parameters(), "lr": lr},
            ]
        )
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        _, val_acc = evaluate(model, val_loader, device)
        history["train_loss"].append(total_loss / n)
        history["val_acc"].append(val_acc)
        if epoch == 1 or epoch == epochs or epoch % log_every == 0:
            print(f"  epoch {epoch:02d}  train_loss={total_loss / n:.3f}  val_acc={val_acc:.3f}")
    return history


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += float(loss_fn(logits, yb).item()) * xb.size(0)
        correct += int((logits.argmax(1) == yb).sum().item())
        n += xb.size(0)
    return total_loss / n, correct / n


def first_epoch_reaching(values: list[float], threshold: float) -> int | None:
    for i, v in enumerate(values, start=1):
        if v >= threshold:
            return i
    return None


def plot_compare(histories: dict[str, list[float]], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, values in histories.items():
        ax.plot(values, linewidth=2, label=name)
    ax.set_title("Target-task validation accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def save_source_grid(x: np.ndarray, y: np.ndarray, names: tuple[str, ...], save_path: Path) -> None:
    n_cls = len(names)
    fig, axes = plt.subplots(n_cls, 4, figsize=(6, 1.4 * n_cls + 0.6))
    if n_cls == 1:
        axes = np.array([axes])
    for cls in range(n_cls):
        idxs = np.where(y == cls)[0][:4]
        for j, idx in enumerate(idxs):
            ax = axes[cls, j]
            ax.imshow(x[idx, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(names[cls])
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    print("=== Chapter 13: Transfer Learning Lab ===")
    print(f"device={device}")
    print("No internet download: the backbone is pretrained inside this lab.")

    print("\n--- 1) Source task: train a tiny CNN from scratch ---")
    xs_train, ys_train = make_dataset(SOURCE_DRAWERS, 90, rng, noise_std=0.10)
    xs_val, ys_val = make_dataset(SOURCE_DRAWERS, 24, rng, noise_std=0.10)
    save_source_grid(xs_train, ys_train, SOURCE_CLASSES, out_dir / "source_shapes.png")

    source_backbone = TinyBackbone()
    source_model = TransferNet(source_backbone, n_classes=len(SOURCE_CLASSES))
    source_hist = train_model(
        source_model,
        make_loader(xs_train, ys_train, 32, True),
        make_loader(xs_val, ys_val, 64, False),
        device,
        epochs=12,
        lr=1e-3,
        log_every=3,
    )
    _, source_val = evaluate(source_model, make_loader(xs_val, ys_val, 64, False), device)
    print(f"source val acc={source_val:.3f}")
    plot_curve(
        source_hist["val_acc"],
        title="Source-task validation accuracy",
        xlabel="epoch",
        ylabel="accuracy",
        save_path=out_dir / "source_val_acc.png",
    )

    ckpt_path = out_dir / "pretrained_backbone.pt"
    torch.save(source_model.backbone.state_dict(), ckpt_path)
    print(f"saved in-lab pretrained backbone to {ckpt_path}")

    print("\n--- 2) Target task: few labels, new shape classes ---")
    xt_train, yt_train = make_dataset(TARGET_DRAWERS, 12, rng, noise_std=0.16)
    xt_val, yt_val = make_dataset(TARGET_DRAWERS, 20, rng, noise_std=0.16)
    xt_test, yt_test = make_dataset(TARGET_DRAWERS, 30, rng, noise_std=0.16)
    save_source_grid(xt_train, yt_train, TARGET_CLASSES, out_dir / "target_shapes.png")
    print(
        f"target sizes: train={len(yt_train)}  val={len(yt_val)}  test={len(yt_test)}  "
        f"(12 labeled images per class in train)"
    )
    target_train = make_loader(xt_train, yt_train, 16, True)
    target_val = make_loader(xt_val, yt_val, 64, False)
    target_test = make_loader(xt_test, yt_test, 64, False)

    results: dict[str, dict[str, float | int | None]] = {}
    curves: dict[str, list[float]] = {}
    target_epochs = 12

    print("\n--- 3a) Train from scratch on the small target set ---")
    set_seed(7)
    scratch = TransferNet(TinyBackbone(), n_classes=len(TARGET_CLASSES)).to(device)
    print(f"trainable params={count_trainable(scratch)}")
    scratch_hist = train_model(
        scratch, target_train, target_val, device, epochs=target_epochs, lr=1e-3, log_every=3
    )
    _, scratch_test = evaluate(scratch, target_test, device)
    results["scratch"] = {
        "test": scratch_test,
        "val_epoch1": scratch_hist["val_acc"][0],
        "val_epoch5": scratch_hist["val_acc"][4],
        "epoch_to_90": first_epoch_reaching(scratch_hist["val_acc"], 0.90),
    }
    curves["scratch"] = scratch_hist["val_acc"]
    print(f"scratch test acc={scratch_test:.3f}")

    print("\n--- 3b) Freeze pretrained backbone, train a new head ---")
    set_seed(7)
    frozen_backbone = TinyBackbone()
    frozen_backbone.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    frozen = TransferNet(frozen_backbone, n_classes=len(TARGET_CLASSES)).to(device)
    set_backbone_trainable(frozen, False)
    print(f"trainable params={count_trainable(frozen)}")
    frozen_hist = train_model(
        frozen, target_train, target_val, device, epochs=target_epochs, lr=1e-2, log_every=3
    )
    _, frozen_test = evaluate(frozen, target_test, device)
    results["frozen"] = {
        "test": frozen_test,
        "val_epoch1": frozen_hist["val_acc"][0],
        "val_epoch5": frozen_hist["val_acc"][4],
        "epoch_to_90": first_epoch_reaching(frozen_hist["val_acc"], 0.90),
    }
    curves["frozen head"] = frozen_hist["val_acc"]
    print(f"frozen-backbone test acc={frozen_test:.3f}")

    print("\n--- 3c) Unfreeze and fine-tune with a smaller backbone lr ---")
    set_seed(7)
    ft_backbone = TinyBackbone()
    ft_backbone.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    finetune = TransferNet(ft_backbone, n_classes=len(TARGET_CLASSES)).to(device)
    set_backbone_trainable(finetune, True)
    print(f"trainable params={count_trainable(finetune)}")
    ft_hist = train_model(
        finetune,
        target_train,
        target_val,
        device,
        epochs=target_epochs,
        lr=1e-3,
        backbone_lr=2e-4,
        log_every=3,
    )
    _, ft_test = evaluate(finetune, target_test, device)
    results["finetune"] = {
        "test": ft_test,
        "val_epoch1": ft_hist["val_acc"][0],
        "val_epoch5": ft_hist["val_acc"][4],
        "epoch_to_90": first_epoch_reaching(ft_hist["val_acc"], 0.90),
    }
    curves["fine-tune"] = ft_hist["val_acc"]
    print(f"fine-tune test acc={ft_test:.3f}")

    plot_compare(curves, out_dir / "transfer_compare.png")

    print("\n--- Summary (target task) ---")
    print(f"{'mode':10s}  {'test':>6s}  {'val@1':>6s}  {'val@5':>6s}  epoch>=0.90")
    for name, row in results.items():
        reach = row["epoch_to_90"] if row["epoch_to_90"] is not None else -1
        print(
            f"{name:10s}  {row['test']:6.3f}  {row['val_epoch1']:6.3f}  "
            f"{row['val_epoch5']:6.3f}  {reach}"
        )
    print(f"\nFigures and checkpoint written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
