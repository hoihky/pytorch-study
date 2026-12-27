"""Chapter 20 lab: train a tiny model, save state_dict, reload, and run inference.

Default invocation trains, checkpoints, reloads, and compares batch versus
single-sample inference. Optional flags switch to train-only or infer-only.
"""

from __future__ import annotations

import argparse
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


N_FEATURES = 5
N_CLASSES = 3
HIDDEN = 20
CLASS_NAMES = ("calm", "watch", "alert")


class TinyScoreNet(nn.Module):
    """Small MLP with dropout so train/eval mode differences are visible."""

    def __init__(self, in_features: int = N_FEATURES, hidden: int = HIDDEN, n_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_synthetic_scores(n: int = 540) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic 5-feature records with three ordered risk classes."""
    x = np.random.normal(0.0, 1.0, size=(n, N_FEATURES)).astype(np.float32)
    score = 0.9 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2] + 0.25 * x[:, 3] * x[:, 4]
    y = np.zeros(n, dtype=np.int64)
    y[score > -0.15] = 1
    y[score > 0.85] = 2
    return torch.from_numpy(x), torch.from_numpy(y)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chapter 20: save a tiny classifier and run inference.",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "train", "infer"),
        default="all",
        help="all = train+save+infer (default); train = fit and checkpoint; infer = load and predict",
    )
    parser.add_argument("--epochs", type=int, default=16, help="training epochs")
    parser.add_argument("--lr", type=float, default=0.04, help="SGD learning rate")
    parser.add_argument("--batch-size", type=int, default=32, help="mini-batch size")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="checkpoint path; default is outputs/tiny_score_net.pt next to this script",
    )
    parser.add_argument(
        "--features",
        type=str,
        default="",
        help="optional comma-separated feature vector for one-off inference, e.g. 0.2,-1.1,0.0,0.4,0.3",
    )
    return parser.parse_args(argv)


def default_checkpoint_path() -> Path:
    return Path(__file__).resolve().parent / "outputs" / "tiny_score_net.pt"


def train_model(
    model: TinyScoreNet,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> list[float]:
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    model.train()
    for epoch in range(1, epochs + 1):
        losses = []
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            pred = logits.argmax(dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
        mean_loss = float(np.mean(losses))
        history.append(mean_loss)
        print(f"  epoch {epoch:02d}  loss={mean_loss:.4f}  train_acc={correct / total:.3f}")
    return history


def save_checkpoint(
    path: Path,
    model: TinyScoreNet,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    extra: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "feature_mean": feature_mean.cpu(),
        "feature_std": feature_std.cpu(),
        "n_features": N_FEATURES,
        "n_classes": N_CLASSES,
        "class_names": CLASS_NAMES,
        "hidden": HIDDEN,
        "extra": extra,
    }
    torch.save(payload, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path: Path, device: torch.device) -> tuple[TinyScoreNet, dict]:
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    model = TinyScoreNet(
        in_features=int(payload["n_features"]),
        hidden=int(payload["hidden"]),
        n_classes=int(payload["n_classes"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def standardize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


@torch.no_grad()
def predict_batch(model: TinyScoreNet, x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits = model(x.to(device))
    probs = torch.softmax(logits, dim=1)
    pred = probs.argmax(dim=1)
    return pred.cpu(), probs.cpu()


@torch.no_grad()
def predict_single(model: TinyScoreNet, x_row: torch.Tensor, device: torch.device) -> tuple[int, torch.Tensor]:
    """Run inference on one sample shaped [features] or [1, features]."""
    model.eval()
    if x_row.ndim == 1:
        x_row = x_row.unsqueeze(0)
    logits = model(x_row.to(device))
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    pred = int(probs.argmax().item())
    return pred, probs


def accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float((pred == y).float().mean().item())


def show_dropout_mode_gap(model: TinyScoreNet, x_probe: torch.Tensor, device: torch.device) -> None:
    """Demonstrate that forgetting eval() makes dropout stochastic at inference."""
    print("\n--- Train mode vs eval mode on the same probe batch ---")
    model.train()
    with torch.no_grad():
        train_logits_a = model(x_probe.to(device)).cpu()
        train_logits_b = model(x_probe.to(device)).cpu()
    model.eval()
    with torch.no_grad():
        eval_logits_a = model(x_probe.to(device)).cpu()
        eval_logits_b = model(x_probe.to(device)).cpu()
    train_delta = float((train_logits_a - train_logits_b).abs().mean().item())
    eval_delta = float((eval_logits_a - eval_logits_b).abs().mean().item())
    print(f"  mean |logit diff| across two train-mode forwards: {train_delta:.6f}")
    print(f"  mean |logit diff| across two eval-mode forwards:  {eval_delta:.6f}")
    print("  Inference should call model.eval() so dropout stays off.")


def run_train(args: argparse.Namespace, device: torch.device, ckpt_path: Path, out_dir: Path) -> None:
    print("\n=== Stage: train ===")
    x, y = make_synthetic_scores()
    n_val = 108
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0)
    x_train_s = standardize(x_train, mean, std)
    x_val_s = standardize(x_val, mean, std)
    print(f"train={tuple(x_train_s.shape)} val={tuple(x_val_s.shape)}")

    loader = DataLoader(
        TensorDataset(x_train_s, y_train),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = TinyScoreNet().to(device)
    history = train_model(model, loader, device, args.epochs, args.lr)
    plot_curve(
        history,
        title="TinyScoreNet training loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "train_loss.png",
    )

    pred, _ = predict_batch(model, x_val_s, device)
    val_acc = accuracy(pred, y_val)
    print(f"validation accuracy after training: {val_acc:.3f}")
    save_checkpoint(
        ckpt_path,
        model,
        mean,
        std,
        extra={"val_acc": val_acc, "epochs": args.epochs, "lr": args.lr},
    )
    show_dropout_mode_gap(model, x_val_s[:16], device)


def parse_feature_flag(raw: str) -> torch.Tensor:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != N_FEATURES:
        raise ValueError(f"--features needs {N_FEATURES} comma-separated numbers, got {len(parts)}")
    values = [float(p) for p in parts]
    return torch.tensor(values, dtype=torch.float32)


def run_infer(args: argparse.Namespace, device: torch.device, ckpt_path: Path) -> None:
    print("\n=== Stage: infer ===")
    model, payload = load_checkpoint(ckpt_path, device)
    mean = payload["feature_mean"]
    std = payload["feature_std"]
    print(f"loaded checkpoint extra={payload.get('extra', {})}")
    print(f"model.training={model.training} (False means eval mode)")

    x, y = make_synthetic_scores(n=64)
    x_s = standardize(x, mean, std)

    print("\n--- Batch inference ---")
    pred_batch, probs_batch = predict_batch(model, x_s, device)
    print(f"batch size={x_s.shape[0]} pred[:8]={pred_batch[:8].tolist()}")
    print(f"batch accuracy on this fresh draw: {accuracy(pred_batch, y):.3f}")

    print("\n--- Single-sample inference, one row at a time ---")
    single_preds = []
    for i in range(x_s.shape[0]):
        pred_i, _ = predict_single(model, x_s[i], device)
        single_preds.append(pred_i)
    single_preds_t = torch.tensor(single_preds, dtype=torch.int64)
    agree = float((single_preds_t == pred_batch).float().mean().item())
    print(f"single vs batch prediction agreement: {agree:.3f}")
    print("First three single-sample probability rows:")
    for i in range(3):
        pred_i, probs_i = predict_single(model, x_s[i], device)
        named = {CLASS_NAMES[k]: round(float(probs_i[k]), 3) for k in range(N_CLASSES)}
        print(f"  row {i}: pred={CLASS_NAMES[pred_i]} probs={named}")

    if args.features:
        raw = parse_feature_flag(args.features)
        raw_s = standardize(raw, mean, std)
        pred_i, probs_i = predict_single(model, raw_s, device)
        named = {CLASS_NAMES[k]: round(float(probs_i[k]), 3) for k in range(N_CLASSES)}
        print("\n--- CLI feature vector ---")
        print(f"  raw={raw.tolist()}")
        print(f"  pred={CLASS_NAMES[pred_i]} probs={named}")


def main(argv: list[str] | None = None) -> None:
    set_seed(42)
    device = get_device(prefer_cuda=False)
    args = parse_args(argv)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else default_checkpoint_path()

    print("=== Chapter 20: Save, Infer, Deploy Lab ===")
    print(f"device={device} mode={args.mode} checkpoint={ckpt_path}")

    if args.mode in ("all", "train"):
        run_train(args, device, ckpt_path, out_dir)
    if args.mode in ("all", "infer"):
        run_infer(args, device, ckpt_path)
    print("\nDone.")


if __name__ == "__main__":
    main()
