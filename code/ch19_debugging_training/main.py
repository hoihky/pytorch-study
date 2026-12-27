"""Chapter 19 lab: debugging training runs with intentional, recoverable bugs.

The script trains a healthy baseline, then injects three classic failures:
shape mismatch, NaNs from an oversized learning rate, and dead ReLU units.
Each failure is detected with a checklist and then repaired.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_curve


N_SAMPLES = 480
N_FEATURES = 6
N_CLASSES = 3
HIDDEN = 24
BATCH_SIZE = 32
HEALTHY_LR = 0.05
BAD_LR = 8.0
HEALTHY_EPOCHS = 18
BUG_EPOCHS = 8
DEAD_BIAS = -12.0


class TinyClassifier(nn.Module):
    """Two-layer MLP used as the debugging sandbox."""

    def __init__(self, in_features: int = N_FEATURES, hidden: int = HIDDEN, n_classes: int = N_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.act(self.fc1(x))
        return self.fc2(hidden)

    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc1(x))


def make_synthetic_classification(
    n: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_classes: int = N_CLASSES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create overlapping Gaussian blobs so a tiny MLP can learn them."""
    xs = []
    ys = []
    per_class = n // n_classes
    centers = np.linspace(-1.6, 1.6, n_classes)
    for class_id, center in enumerate(centers):
        feats = np.random.normal(loc=center, scale=0.55, size=(per_class, n_features))
        feats[:, 0] += 0.35 * class_id
        feats[:, 1] -= 0.20 * class_id
        xs.append(feats.astype(np.float32))
        ys.append(np.full(per_class, class_id, dtype=np.int64))
    x = torch.from_numpy(np.concatenate(xs, axis=0))
    y = torch.from_numpy(np.concatenate(ys, axis=0))
    perm = torch.randperm(x.shape[0])
    return x[perm], y[perm]


def make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int = BATCH_SIZE) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == y).float().mean().item())


def tensor_health(name: str, tensor: torch.Tensor) -> dict[str, float | bool | tuple[int, ...]]:
    finite = bool(torch.isfinite(tensor).all().item())
    return {
        "name": name,
        "shape": tuple(tensor.shape),
        "finite": finite,
        "min": float(tensor.min().item()) if finite else float("nan"),
        "max": float(tensor.max().item()) if finite else float("nan"),
        "mean": float(tensor.mean().item()) if finite else float("nan"),
    }


def print_health(report: dict[str, float | bool | tuple[int, ...]]) -> None:
    print(
        f"  {report['name']}: shape={report['shape']} finite={report['finite']} "
        f"min={report['min']:.4f} max={report['max']:.4f} mean={report['mean']:.4f}"
    )


def dead_relu_fraction(model: TinyClassifier, x: torch.Tensor) -> float:
    """Fraction of hidden ReLU outputs that are exactly zero on this batch."""
    model.eval()
    with torch.no_grad():
        hidden = model.hidden_activations(x)
        dead = (hidden == 0).float().mean()
    model.train()
    return float(dead.item())


def grad_global_norm(model: nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        total += float(param.grad.detach().pow(2).sum().item())
    return total ** 0.5


def assert_batch_contract(xb: torch.Tensor, yb: torch.Tensor, n_features: int, n_classes: int) -> None:
    """Raise a readable error when a batch violates the training contract."""
    if xb.ndim != 2:
        raise ValueError(f"features must be rank-2 [batch, features], got shape {tuple(xb.shape)}")
    if xb.shape[1] != n_features:
        raise ValueError(f"expected {n_features} features, got {xb.shape[1]}")
    if yb.ndim != 1:
        raise ValueError(f"class labels must be rank-1 [batch], got shape {tuple(yb.shape)}")
    if yb.dtype not in (torch.int64, torch.long):
        raise ValueError(f"class labels must be int64, got {yb.dtype}")
    if int(yb.min()) < 0 or int(yb.max()) >= n_classes:
        raise ValueError(f"labels must lie in [0, {n_classes - 1}]")


def train_one_epoch(
    model: TinyClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    n_features: int = N_FEATURES,
    n_classes: int = N_CLASSES,
    check_contract: bool = True,
) -> dict[str, float]:
    model.train()
    losses: list[float] = []
    accs: list[float] = []
    last_grad = 0.0
    nan_seen = False
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        if check_contract:
            assert_batch_contract(xb, yb, n_features, n_classes)
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        if not torch.isfinite(loss):
            nan_seen = True
            losses.append(float("nan"))
            break
        loss.backward()
        last_grad = grad_global_norm(model)
        if not np.isfinite(last_grad):
            nan_seen = True
            losses.append(float("nan"))
            break
        optimizer.step()
        losses.append(float(loss.item()))
        accs.append(accuracy_from_logits(logits.detach(), yb))
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    mean_acc = float(np.mean(accs)) if accs else float("nan")
    return {"loss": mean_loss, "acc": mean_acc, "grad_norm": last_grad, "nan": float(nan_seen)}


@torch.no_grad()
def evaluate(model: TinyClassifier, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> dict[str, float]:
    model.eval()
    logits = model(x.to(device))
    loss = nn.CrossEntropyLoss()(logits, y.to(device))
    return {
        "loss": float(loss.item()),
        "acc": accuracy_from_logits(logits, y.to(device)),
        "finite": float(torch.isfinite(logits).all().item()),
    }


def run_training(
    model: TinyClassifier,
    loader: DataLoader,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    check_contract: bool = True,
) -> dict[str, list[float]]:
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_acc": [], "grad_norm": [], "dead_frac": []}
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(
            model,
            loader,
            optimizer,
            loss_fn,
            device,
            check_contract=check_contract,
        )
        val = evaluate(model, x_val, y_val, device)
        dead = dead_relu_fraction(model, x_val.to(device))
        history["train_loss"].append(stats["loss"])
        history["val_acc"].append(val["acc"])
        history["grad_norm"].append(stats["grad_norm"])
        history["dead_frac"].append(dead)
        print(
            f"  epoch {epoch:02d}  train_loss={stats['loss']:.4f}  "
            f"val_acc={val['acc']:.3f}  grad_norm={stats['grad_norm']:.4f}  "
            f"dead_relu={dead:.3f}  nan={bool(stats['nan'])}"
        )
        if stats["nan"] or not np.isfinite(stats["loss"]):
            print("  stopping early: non-finite loss or gradient")
            break
    return history


def print_checklist(title: str, rows: list[tuple[str, bool, str]]) -> None:
    print(f"\n--- Checklist: {title} ---")
    for name, ok, detail in rows:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}: {detail}")


def demo_healthy_baseline(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> TinyClassifier:
    print("\n=== Demo 0: healthy baseline ===")
    model = TinyClassifier().to(device)
    loader = make_loader(x_train, y_train)
    print_health(tensor_health("x_train", x_train))
    print_health(tensor_health("y_train", y_train.float()))
    history = run_training(model, loader, x_val, y_val, device, HEALTHY_LR, HEALTHY_EPOCHS)
    plot_curve(
        history["train_loss"],
        title="Healthy baseline train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "healthy_loss.png",
    )
    plot_curve(
        history["val_acc"],
        title="Healthy baseline val accuracy",
        xlabel="epoch",
        ylabel="accuracy",
        save_path=out_dir / "healthy_acc.png",
    )
    final = evaluate(model, x_val, y_val, device)
    print_checklist(
        "healthy baseline",
        [
            ("loss finite", np.isfinite(history["train_loss"][-1]), f"last={history['train_loss'][-1]:.4f}"),
            ("val accuracy rising", history["val_acc"][-1] > history["val_acc"][0], f"{history['val_acc'][0]:.3f} -> {history['val_acc'][-1]:.3f}"),
            ("dead ReLU modest", history["dead_frac"][-1] < 0.85, f"dead_frac={history['dead_frac'][-1]:.3f}"),
            ("eval finite", bool(final["finite"]), f"val_loss={final['loss']:.4f}"),
        ],
    )
    return model


def demo_shape_mismatch(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    device: torch.device,
) -> None:
    print("\n=== Demo 1: intentional shape mismatch ===")
    model = TinyClassifier().to(device)
    loss_fn = nn.CrossEntropyLoss()

    xb = x_train[:BATCH_SIZE].to(device)
    yb_ok = y_train[:BATCH_SIZE].to(device)
    yb_bad = yb_ok.unsqueeze(1)  # [batch, 1] instead of [batch]
    xb_bad = xb[:, : N_FEATURES - 2]  # drop two columns

    print("Healthy contract:")
    print(f"  xb={tuple(xb.shape)} yb={tuple(yb_ok.shape)} logits will be [batch, {N_CLASSES}]")

    print("\nBug A — labels kept as a column vector:")
    print(f"  yb_bad={tuple(yb_bad.shape)} dtype={yb_bad.dtype}")
    caught_a = False
    try:
        assert_batch_contract(xb, yb_bad, N_FEATURES, N_CLASSES)
        _ = loss_fn(model(xb), yb_bad)
    except (ValueError, RuntimeError) as exc:
        caught_a = True
        print(f"  detected: {type(exc).__name__}: {exc}")

    print("\nBug B — feature width does not match Linear.in_features:")
    print(f"  xb_bad={tuple(xb_bad.shape)}")
    caught_b = False
    try:
        assert_batch_contract(xb_bad, yb_ok, N_FEATURES, N_CLASSES)
        _ = model(xb_bad.to(device))
    except (ValueError, RuntimeError) as exc:
        caught_b = True
        print(f"  detected: {type(exc).__name__}: {exc}")

    print("\nFix: squeeze labels to rank-1 and keep the original feature width.")
    yb_fixed = yb_bad.squeeze(1)
    assert_batch_contract(xb, yb_fixed, N_FEATURES, N_CLASSES)
    logits = model(xb)
    loss = loss_fn(logits, yb_fixed)
    print(f"  repaired logits={tuple(logits.shape)} y={tuple(yb_fixed.shape)} loss={float(loss.item()):.4f}")

    print_checklist(
        "shape mismatch",
        [
            ("column labels rejected", caught_a, "rank-2 targets are illegal for CrossEntropyLoss"),
            ("short feature rows rejected", caught_b, "Linear expects in_features columns"),
            ("repair restores contract", True, f"loss after fix={float(loss.item()):.4f}"),
        ],
    )


def demo_nan_from_bad_lr(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> None:
    print("\n=== Demo 2: NaN / explosion from oversized learning rate ===")
    model = TinyClassifier().to(device)
    loader = make_loader(x_train, y_train)
    print(f"Using BAD_LR={BAD_LR} (healthy reference is {HEALTHY_LR})")
    history = run_training(model, loader, x_val, y_val, device, BAD_LR, BUG_EPOCHS)
    plot_curve(
        [v if np.isfinite(v) else 0.0 for v in history["train_loss"]],
        title="Bad-LR train loss (non-finite plotted as 0)",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "bad_lr_loss.png",
    )

    exploded = (not np.isfinite(history["train_loss"][-1])) or max(
        [g for g in history["grad_norm"] if np.isfinite(g)] or [0.0]
    ) > 50.0
    print("\nDetection notes:")
    print("  - loss jumped or became non-finite")
    print("  - gradient norm grew far beyond the healthy run")
    print("  - logits may saturate; accuracy collapses toward chance")

    print("\nFix: restore a sane learning rate and retrain from a fresh init.")
    repaired = TinyClassifier().to(device)
    repaired_hist = run_training(repaired, loader, x_val, y_val, device, HEALTHY_LR, BUG_EPOCHS)
    plot_curve(
        repaired_hist["train_loss"],
        title="Repaired LR train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "repaired_lr_loss.png",
    )
    print_checklist(
        "NaN / bad learning rate",
        [
            ("bad LR destabilized training", exploded, f"last_loss={history['train_loss'][-1]}"),
            ("repaired loss finite", np.isfinite(repaired_hist["train_loss"][-1]), f"last={repaired_hist['train_loss'][-1]:.4f}"),
            ("repaired accuracy usable", repaired_hist["val_acc"][-1] > 0.55, f"val_acc={repaired_hist['val_acc'][-1]:.3f}"),
        ],
    )


def force_dead_relu(model: TinyClassifier, bias_value: float = DEAD_BIAS) -> None:
    """Push first-layer pre-activations far negative so ReLU outputs zeros."""
    with torch.no_grad():
        model.fc1.bias.fill_(bias_value)
        model.fc1.weight.mul_(0.05)


def demo_dead_relu(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> None:
    print("\n=== Demo 3: dead ReLU units ===")
    model = TinyClassifier().to(device)
    force_dead_relu(model)
    dead_before = dead_relu_fraction(model, x_train[:BATCH_SIZE].to(device))
    print(f"Dead ReLU fraction immediately after sabotage: {dead_before:.3f}")

    loader = make_loader(x_train, y_train)
    history = run_training(model, loader, x_val, y_val, device, HEALTHY_LR, BUG_EPOCHS)
    plot_curve(
        history["dead_frac"],
        title="Dead ReLU fraction during sabotaged training",
        xlabel="epoch",
        ylabel="fraction of zeros",
        save_path=out_dir / "dead_relu_frac.png",
    )
    plot_curve(
        history["train_loss"],
        title="Dead ReLU train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "dead_relu_loss.png",
    )

    print("\nDetection notes:")
    print("  - hidden activations are almost all zeros")
    print("  - first-layer gradients shrink because ReLU'(z)=0 for z<=0")
    print("  - loss falls slowly or stalls even though the LR is healthy")

    print("\nFix: re-initialize with default Linear init and a modest bias.")
    repaired = TinyClassifier().to(device)
    dead_repaired = dead_relu_fraction(repaired, x_train[:BATCH_SIZE].to(device))
    print(f"Dead ReLU fraction after fresh init: {dead_repaired:.3f}")
    repaired_hist = run_training(repaired, loader, x_val, y_val, device, HEALTHY_LR, BUG_EPOCHS)
    plot_curve(
        repaired_hist["val_acc"],
        title="Repaired ReLU val accuracy",
        xlabel="epoch",
        ylabel="accuracy",
        save_path=out_dir / "repaired_relu_acc.png",
    )
    print_checklist(
        "dead ReLU",
        [
            ("sabotage created dead units", dead_before > 0.90, f"dead_frac={dead_before:.3f}"),
            ("stalled or weak accuracy", history["val_acc"][-1] < 0.70, f"val_acc={history['val_acc'][-1]:.3f}"),
            ("fresh init revived units", dead_repaired < 0.70, f"dead_frac={dead_repaired:.3f}"),
            ("repaired accuracy recovered", repaired_hist["val_acc"][-1] > history["val_acc"][-1], f"{history['val_acc'][-1]:.3f} -> {repaired_hist['val_acc'][-1]:.3f}"),
        ],
    )


def print_triage_card() -> None:
    print("\n=== Training triage card ===")
    print("1. Print shapes of x, y, logits, and loss inputs before the first backward.")
    print("2. Assert finite loss, logits, and parameters after every epoch.")
    print("3. Log gradient global norm; sudden 10x jumps usually mean LR or scale trouble.")
    print("4. Measure dead ReLU fraction on a fixed probe batch.")
    print("5. Compare against a tiny healthy baseline before changing architecture.")
    print("6. Change one factor at a time: data contract, LR, init, then capacity.")


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=False)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 19: Debugging Training Lab ===")
    print(f"device={device}")

    x, y = make_synthetic_classification()
    n_val = 96
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]
    print(f"train={tuple(x_train.shape)} val={tuple(x_val.shape)} classes={N_CLASSES}")

    demo_healthy_baseline(x_train, y_train, x_val, y_val, device, out_dir)
    demo_shape_mismatch(x_train, y_train, device)
    demo_nan_from_bad_lr(x_train, y_train, x_val, y_val, device, out_dir)
    demo_dead_relu(x_train, y_train, x_val, y_val, device, out_dir)
    print_triage_card()
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
