"""Chapter 11 lab: metrics, confusion matrices, learning curves, and slice errors."""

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


CLASS_NAMES = ("blob-A", "blob-B", "blob-C")


def make_three_blobs(
    n: int,
    rng: np.random.Generator,
    spread: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Three Gaussian blobs in 2-D. Class C sits closer to the decision region."""
    centers = np.array([[-1.4, -0.2], [1.3, -0.3], [0.1, 1.35]], dtype=np.float32)
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    xs = []
    ys = []
    for cls, (center, count) in enumerate(zip(centers, counts)):
        local_spread = spread * (1.25 if cls == 2 else 1.0)
        pts = rng.normal(center, local_spread, size=(count, 2)).astype(np.float32)
        xs.append(pts)
        ys.append(np.full(count, cls, dtype=np.int64))
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    order = rng.permutation(n)
    return x[order], y[order]


def make_regression_table(
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """y = 1.8*x0 - 0.7*x1 + 0.4*x0*x1 + noise, with heavier noise on large |x0|."""
    x = rng.uniform(-2.0, 2.0, size=(n, 2)).astype(np.float32)
    noise_std = 0.15 + 0.25 * np.abs(x[:, 0])
    noise = rng.normal(0.0, noise_std).astype(np.float32)
    y = (1.8 * x[:, 0] - 0.7 * x[:, 1] + 0.4 * x[:, 0] * x[:, 1] + noise).astype(np.float32)
    return x, y


class SoftmaxMLP(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 24, n_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RegressorMLP(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    y_tensor = torch.from_numpy(y)
    dataset = TensorDataset(torch.from_numpy(x), y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_classifier(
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
    for _ in range(epochs):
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
        history["train_loss"].append(total_loss / n)
        history["train_acc"].append(correct / n)
        val_loss, val_acc = eval_classifier(model, val_loader, device)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
    return history


@torch.no_grad()
def eval_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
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
def predict_classifier(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits = model(torch.from_numpy(x).to(device))
    return logits.argmax(dim=1).cpu().numpy()


def train_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> dict[str, list[float]]:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = {"train_mse": [], "val_mse": []}
    for _ in range(epochs):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        history["train_mse"].append(total / n)
        history["val_mse"].append(eval_regressor_mse(model, val_loader, device))
    return history


@torch.no_grad()
def eval_regressor_mse(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_fn = nn.MSELoss()
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        total += float(loss_fn(model(xb), yb).item()) * xb.size(0)
        n += xb.size(0)
    return total / n


@torch.no_grad()
def predict_regressor(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    pred = model(torch.from_numpy(x).to(device))
    return pred.cpu().numpy()


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(cm: np.ndarray) -> dict[str, float | list[float]]:
    n_classes = cm.shape[0]
    precision = []
    recall = []
    f1 = []
    for k in range(n_classes):
        tp = float(cm[k, k])
        fp = float(cm[:, k].sum() - cm[k, k])
        fn = float(cm[k, :].sum() - cm[k, k])
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(f)
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": float(np.mean(f1)),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def print_confusion(cm: np.ndarray, names: tuple[str, ...]) -> None:
    header = "true\\pred".ljust(12) + "".join(name.rjust(10) for name in names)
    print(header)
    for i, name in enumerate(names):
        row = name.ljust(12) + "".join(str(int(v)).rjust(10) for v in cm[i])
        print(row)


def plot_confusion(cm: np.ndarray, names: tuple[str, ...], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_learning_curve(
    sizes: list[int],
    train_scores: list[float],
    val_scores: list[float],
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, train_scores, marker="o", linewidth=2, label="train accuracy")
    ax.plot(sizes, val_scores, marker="o", linewidth=2, label="validation accuracy")
    ax.set_title("Learning curve")
    ax.set_xlabel("training examples")
    ax.set_ylabel("accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_slice_bars(labels: list[str], values: list[float], title: str, ylabel: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color="#3b6ea5")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def slice_accuracy(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    return float((y_true[mask] == y_pred[mask]).mean())


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    print("=== Chapter 11: Metrics and Error Analysis Lab ===")
    print(f"device={device}")

    x_train, y_train = make_three_blobs(360, rng)
    x_val, y_val = make_three_blobs(150, rng)
    x_test, y_test = make_three_blobs(240, rng)

    clf = SoftmaxMLP()
    train_loader = make_loader(x_train, y_train, batch_size=32, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=64, shuffle=False)
    hist = train_classifier(clf, train_loader, val_loader, device, epochs=60, lr=1e-2)
    plot_curve(
        hist["train_loss"],
        title="Classifier train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "clf_train_loss.png",
    )

    y_pred = predict_classifier(clf, x_test, device)
    cm = confusion_matrix(y_test, y_pred, n_classes=3)
    report = classification_report(cm)
    print("\n--- Classification metrics on held-out test set ---")
    print_confusion(cm, CLASS_NAMES)
    print(f"accuracy={report['accuracy']:.3f}  macro-F1={report['macro_f1']:.3f}")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name}: precision={report['precision'][i]:.3f}  "
            f"recall={report['recall'][i]:.3f}  F1={report['f1'][i]:.3f}"
        )
    plot_confusion(cm, CLASS_NAMES, out_dir / "confusion_matrix.png")

    print("\n--- Slice error analysis (classification) ---")
    radius = np.linalg.norm(x_test, axis=1)
    slices = {
        "near origin (r<1.0)": radius < 1.0,
        "mid ring (1.0<=r<1.8)": (radius >= 1.0) & (radius < 1.8),
        "outer (r>=1.8)": radius >= 1.8,
        "class blob-C only": y_test == 2,
        "x1 > 0.8 (upper band)": x_test[:, 1] > 0.8,
    }
    slice_names = []
    slice_accs = []
    for name, mask in slices.items():
        acc = slice_accuracy(y_test, y_pred, mask)
        n = int(mask.sum())
        err = int(((y_test != y_pred) & mask).sum())
        print(f"{name:28s}  n={n:3d}  errors={err:3d}  acc={acc:.3f}")
        slice_names.append(name.split("(")[0].strip())
        slice_accs.append(acc)
    plot_slice_bars(
        slice_names,
        slice_accs,
        "Accuracy by data slice",
        "accuracy",
        out_dir / "slice_accuracy.png",
    )

    print("\n--- Learning curve: retrain on growing prefixes of the train set ---")
    sizes = [40, 80, 160, 240, 360]
    train_scores = []
    val_scores = []
    for n in sizes:
        set_seed(42)
        model = SoftmaxMLP()
        sub_loader = make_loader(x_train[:n], y_train[:n], batch_size=32, shuffle=True)
        train_classifier(model, sub_loader, val_loader, device, epochs=50, lr=1e-2)
        _, tr_acc = eval_classifier(model, make_loader(x_train[:n], y_train[:n], 64, False), device)
        _, va_acc = eval_classifier(model, val_loader, device)
        train_scores.append(tr_acc)
        val_scores.append(va_acc)
        print(f"n={n:3d}  train_acc={tr_acc:.3f}  val_acc={va_acc:.3f}")
    plot_learning_curve(sizes, train_scores, val_scores, out_dir / "learning_curve.png")

    print("\n--- Regression metrics ---")
    xr_train, yr_train = make_regression_table(400, rng)
    xr_val, yr_val = make_regression_table(120, rng)
    xr_test, yr_test = make_regression_table(200, rng)
    reg = RegressorMLP()
    reg_hist = train_regressor(
        reg,
        make_loader(xr_train, yr_train, 32, True),
        make_loader(xr_val, yr_val, 64, False),
        device,
        epochs=80,
        lr=1e-2,
    )
    yhat = predict_regressor(reg, xr_test, device)
    metrics = regression_metrics(yr_test, yhat)
    print(
        f"MAE={metrics['mae']:.3f}  MSE={metrics['mse']:.3f}  "
        f"RMSE={metrics['rmse']:.3f}  R^2={metrics['r2']:.3f}"
    )
    plot_curve(
        reg_hist["val_mse"],
        title="Regressor validation MSE",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "reg_val_mse.png",
    )

    print("\n--- Slice error analysis (regression) ---")
    abs_x0 = np.abs(xr_test[:, 0])
    reg_slices = {
        "|x0| < 0.7": abs_x0 < 0.7,
        "0.7<=|x0|<1.4": (abs_x0 >= 0.7) & (abs_x0 < 1.4),
        "|x0| >= 1.4": abs_x0 >= 1.4,
    }
    mae_labels = []
    mae_values = []
    for name, mask in reg_slices.items():
        mae = float(np.mean(np.abs(yhat[mask] - yr_test[mask])))
        print(f"{name:16s}  n={int(mask.sum()):3d}  MAE={mae:.3f}")
        mae_labels.append(name)
        mae_values.append(mae)
    plot_slice_bars(
        mae_labels,
        mae_values,
        "Regression MAE by |x0| slice",
        "MAE",
        out_dir / "reg_slice_mae.png",
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(yr_test, yhat, alpha=0.65)
    lims = [min(yr_test.min(), yhat.min()), max(yr_test.max(), yhat.max())]
    ax.plot(lims, lims, color="crimson", linewidth=2)
    ax.set_xlabel("true y")
    ax.set_ylabel("predicted y")
    ax.set_title("Regression predictions vs truth")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "reg_pred_vs_true.png", dpi=120)
    plt.close(fig)

    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
