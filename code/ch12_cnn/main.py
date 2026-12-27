"""Chapter 12 lab: a CNN from scratch on synthetic tiny shape images."""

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


CLASS_NAMES = ("hbar", "vbar", "cross", "square")
IMG_SIZE = 16


def _blank(size: int = IMG_SIZE) -> np.ndarray:
    return np.zeros((size, size), dtype=np.float32)


def draw_hbar(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    img = _blank(size)
    thickness = int(rng.integers(1, 3))
    row = int(rng.integers(2, size - thickness - 1))
    img[row : row + thickness, 1 : size - 1] = 1.0
    return img


def draw_vbar(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    img = _blank(size)
    thickness = int(rng.integers(1, 3))
    col = int(rng.integers(2, size - thickness - 1))
    img[1 : size - 1, col : col + thickness] = 1.0
    return img


def draw_cross(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    img = draw_hbar(rng, size)
    img = np.maximum(img, draw_vbar(rng, size))
    return img


def draw_square(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    img = _blank(size)
    side = int(rng.integers(5, 9))
    r0 = int(rng.integers(1, size - side - 1))
    c0 = int(rng.integers(1, size - side - 1))
    img[r0 : r0 + side, c0 : c0 + side] = 1.0
    img[r0 + 1 : r0 + side - 1, c0 + 1 : c0 + side - 1] = 0.15
    return img


DRAWERS = (draw_hbar, draw_vbar, draw_cross, draw_square)


def make_shape_dataset(
    n_per_class: int,
    rng: np.random.Generator,
    noise_std: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []
    for cls, drawer in enumerate(DRAWERS):
        for _ in range(n_per_class):
            img = drawer(rng)
            img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
            img = np.clip(img, 0.0, 1.0)
            images.append(img)
            labels.append(cls)
    x = np.stack(images, axis=0)[:, None, :, :]  # N, C, H, W
    y = np.asarray(labels, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]


def ascii_image(img: np.ndarray) -> str:
    chars = " .:-=+*#%@"
    rows = []
    for r in img:
        line = "".join(chars[min(int(v * (len(chars) - 1)), len(chars) - 1)] for v in r)
        rows.append(line)
    return "\n".join(rows)


class TinyCNN(nn.Module):
    """Two conv blocks for 16x16 grayscale shapes."""

    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class LinearBaseline(nn.Module):
    """Flattened pixels into a linear classifier: no spatial inductive bias."""

    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.fc = nn.Linear(IMG_SIZE * IMG_SIZE, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(start_dim=1))


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> dict[str, list[float]]:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(1) == yb).sum().item())
            n += xb.size(0)
        tr_loss, tr_acc = total_loss / n, correct / n
        va_loss, va_acc = evaluate(model, val_loader, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(
            f"epoch {epoch:02d}  train_loss={tr_loss:.3f}  train_acc={tr_acc:.3f}  "
            f"val_loss={va_loss:.3f}  val_acc={va_acc:.3f}"
        )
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


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits = model(torch.from_numpy(x).to(device))
    return logits.argmax(dim=1).cpu().numpy()


def save_sample_grid(x: np.ndarray, y: np.ndarray, save_path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for cls in range(4):
        idxs = np.where(y == cls)[0][:4]
        for j, idx in enumerate(idxs):
            ax = axes[cls, j]
            ax.imshow(x[idx, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(CLASS_NAMES[cls])
    fig.suptitle("Synthetic 16x16 shapes")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def save_first_filters(model: TinyCNN, save_path: Path) -> None:
    weight = model.features[0].weight.detach().cpu().numpy()  # 8,1,3,3
    fig, axes = plt.subplots(2, 4, figsize=(6, 3.2))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(weight[i, 0], cmap="coolwarm")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"k{i}")
    fig.suptitle("First-layer 3x3 filters")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def conv_output_size(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    print("=== Chapter 12: CNN from Scratch Lab ===")
    print(f"device={device}")

    print("\n--- Shape arithmetic ---")
    h = conv_output_size(16, kernel=3, stride=1, padding=1)
    print(f"conv 3x3 pad=1 stride=1 on 16x16 -> {h}x{h}")
    h = conv_output_size(h, kernel=2, stride=2, padding=0)
    print(f"max-pool 2x2 -> {h}x{h}")
    h = conv_output_size(h, kernel=3, stride=1, padding=1)
    print(f"second conv -> {h}x{h}")
    h = conv_output_size(h, kernel=2, stride=2, padding=0)
    print(f"second pool -> {h}x{h}  then flatten 16*4*4={16 * 4 * 4}")

    x_train, y_train = make_shape_dataset(80, rng, noise_std=0.12)
    x_val, y_val = make_shape_dataset(20, rng, noise_std=0.12)
    x_test, y_test = make_shape_dataset(30, rng, noise_std=0.12)
    print(f"train {tuple(x_train.shape)}  val {tuple(x_val.shape)}  test {tuple(x_test.shape)}")

    print("\n--- ASCII preview of one sample per class ---")
    for cls, name in enumerate(CLASS_NAMES):
        idx = int(np.where(y_train == cls)[0][0])
        print(f"\nclass {cls} ({name})")
        print(ascii_image(x_train[idx, 0]))

    save_sample_grid(x_train, y_train, out_dir / "sample_shapes.png")

    train_loader = make_loader(x_train, y_train, batch_size=32, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=64, shuffle=False)
    test_loader = make_loader(x_test, y_test, batch_size=64, shuffle=False)

    print("\n--- Linear baseline on flattened pixels ---")
    baseline = LinearBaseline()
    train_model(baseline, train_loader, val_loader, device, epochs=12, lr=5e-2)
    _, base_test = evaluate(baseline, test_loader, device)
    print(f"linear baseline test acc={base_test:.3f}")

    print("\n--- TinyCNN ---")
    set_seed(42)
    cnn = TinyCNN()
    n_params = sum(p.numel() for p in cnn.parameters())
    print(f"TinyCNN parameters={n_params}")
    history = train_model(cnn, train_loader, val_loader, device, epochs=14, lr=1e-3)
    _, cnn_test = evaluate(cnn, test_loader, device)
    print(f"TinyCNN test acc={cnn_test:.3f}")

    plot_curve(
        history["train_loss"],
        title="TinyCNN train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "cnn_train_loss.png",
    )
    plot_curve(
        history["val_acc"],
        title="TinyCNN validation accuracy",
        xlabel="epoch",
        ylabel="accuracy",
        save_path=out_dir / "cnn_val_acc.png",
    )
    save_first_filters(cnn, out_dir / "first_filters.png")

    y_pred = predict(cnn, x_test, device)
    print("\n--- Per-class test accuracy ---")
    for cls, name in enumerate(CLASS_NAMES):
        mask = y_test == cls
        acc = float((y_pred[mask] == y_test[mask]).mean())
        print(f"{name:8s}  acc={acc:.3f}  n={int(mask.sum())}")

    mistakes = np.where(y_pred != y_test)[0]
    print(f"misclassified test images: {len(mistakes)} / {len(y_test)}")
    if len(mistakes):
        i = int(mistakes[0])
        print(
            f"example miss: true={CLASS_NAMES[int(y_test[i])]}  "
            f"pred={CLASS_NAMES[int(y_pred[i])]}"
        )
        print(ascii_image(x_test[i, 0]))

    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
