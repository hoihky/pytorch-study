"""Chapter 22 lab: runnable audits for bias, overconfidence, leakage, and DL limits.

These demos print numbers. They are measurement exercises, not slogans.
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


def accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float((pred == y).float().mean().item())


class LinearSoftmax(nn.Module):
    def __init__(self, in_features: int, n_classes: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class WideMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int = 64, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_classifier(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int = 32,
) -> list[float]:
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    model.train()
    for _ in range(epochs):
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        history.append(float(np.mean(losses)))
    return history


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits = model(x.to(device))
    probs = torch.softmax(logits, dim=1)
    return probs.argmax(dim=1).cpu(), probs.cpu()


def make_biased_groups(n_a: int = 420, n_b: int = 70) -> dict[str, torch.Tensor]:
    """Group A is common; group B is rarer and has a shifted feature distribution.

    A spurious 'site code' feature correlates with group membership. The true
    label depends on two sensor channels, not on group identity.
    """
    def draw(n: int, group: int, shift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sensor_1 = np.random.normal(shift, 0.85, size=n)
        sensor_2 = np.random.normal(-0.2 * shift, 0.80, size=n)
        noise = np.random.normal(0.0, 0.35, size=n)
        score = 0.9 * sensor_1 - 0.7 * sensor_2 + noise
        y = (score > 0.15).astype(np.int64)
        site = np.full(n, float(group), dtype=np.float32)
        x = np.stack([sensor_1, sensor_2, site, np.random.normal(0.0, 1.0, size=n)], axis=1).astype(np.float32)
        g = np.full(n, group, dtype=np.int64)
        return x, y, g

    xa, ya, ga = draw(n_a, group=0, shift=0.0)
    xb, yb, gb = draw(n_b, group=1, shift=1.15)
    x = torch.from_numpy(np.concatenate([xa, xb], axis=0))
    y = torch.from_numpy(np.concatenate([ya, yb], axis=0))
    g = torch.from_numpy(np.concatenate([ga, gb], axis=0))
    perm = torch.randperm(x.shape[0])
    return {"x": x[perm], "y": y[perm], "group": g[perm]}


def audit_dataset_bias(device: torch.device, out_dir: Path) -> None:
    print("\n=== Audit 1: dataset bias and slice metrics ===")
    data = make_biased_groups()
    x, y, group = data["x"], data["y"], data["group"]
    n = x.shape[0]
    n_train = int(0.7 * n)
    x_train, y_train = x[:n_train], y[:n_train]
    x_test, y_test, g_test = x[n_train:], y[n_train:], group[n_train:]

    print(f"train group counts: A={(group[:n_train] == 0).sum().item()}  B={(group[:n_train] == 1).sum().item()}")
    print(f"test  group counts: A={(g_test == 0).sum().item()}  B={(g_test == 1).sum().item()}")
    print(f"overall positive rate train={float(y_train.float().mean()):.3f}")

    model = WideMLP(in_features=4, hidden=32).to(device)
    history = train_classifier(model, x_train, y_train, device, epochs=20, lr=0.01)
    plot_curve(history, "Bias-audit MLP train loss", "epoch", "loss", save_path=out_dir / "bias_loss.png")
    pred, _ = predict(model, x_test, device)

    overall = accuracy(pred, y_test)
    acc_a = accuracy(pred[g_test == 0], y_test[g_test == 0])
    acc_b = accuracy(pred[g_test == 1], y_test[g_test == 1])
    print(f"overall test accuracy: {overall:.3f}")
    print(f"slice accuracy group A (majority): {acc_a:.3f}")
    print(f"slice accuracy group B (minority): {acc_b:.3f}")
    print(f"slice gap (A - B): {acc_a - acc_b:.3f}")

    # Retrain without the spurious site-code feature.
    model_nosite = WideMLP(in_features=3, hidden=32).to(device)
    x_train_ns = x_train[:, [0, 1, 3]]
    x_test_ns = x_test[:, [0, 1, 3]]
    train_classifier(model_nosite, x_train_ns, y_train, device, epochs=20, lr=0.01)
    pred_ns, _ = predict(model_nosite, x_test_ns, device)
    acc_b_ns = accuracy(pred_ns[g_test == 1], y_test[g_test == 1])
    print(f"group B accuracy after dropping site code: {acc_b_ns:.3f}")
    print("Read the slice table before celebrating overall accuracy.")


def expected_calibration_bins(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 8) -> list[tuple[float, float, int]]:
    conf, pred = probs.max(dim=1)
    correct = (pred == y).float()
    rows = []
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(mask.sum().item())
        if count == 0:
            rows.append((float("nan"), float("nan"), 0))
            continue
        rows.append((float(conf[mask].mean()), float(correct[mask].mean()), count))
    return rows


def audit_overconfidence(device: torch.device, out_dir: Path) -> None:
    print("\n=== Audit 2: overconfidence ===")
    n = 360
    x = torch.randn(n, 4)
    logits_teacher = 1.3 * x[:, 0] - 0.9 * x[:, 1] + 0.2 * torch.randn(n)
    y = (logits_teacher > 0).long()
    # Flip a slice of labels to inject irreducible noise.
    flip = torch.rand(n) < 0.12
    y = torch.where(flip, 1 - y, y)

    n_train = 240
    model = WideMLP(in_features=4, hidden=48).to(device)
    history = train_classifier(model, x[:n_train], y[:n_train], device, epochs=40, lr=0.02)
    plot_curve(history, "Overconfidence MLP train loss", "epoch", "loss", save_path=out_dir / "overconf_loss.png")
    pred, probs = predict(model, x[n_train:], device)
    y_test = y[n_train:]
    acc = accuracy(pred, y_test)
    mean_conf = float(probs.max(dim=1).values.mean().item())
    print(f"test accuracy={acc:.3f}  mean predicted confidence={mean_conf:.3f}")
    print("If mean confidence sits well above accuracy, the model is overconfident.")
    print("Reliability bins: mean_conf | empirical_acc | count")
    for mean_c, emp, count in expected_calibration_bins(probs, y_test, n_bins=6):
        if count == 0:
            continue
        print(f"  {mean_c:.3f} | {emp:.3f} | {count}")

    # Temperature scaling sketch on a tiny held-out slice of train? Keep it simple:
    # compare untempered max-prob against a softened distribution.
    tempered = torch.softmax(torch.log(probs.clamp_min(1e-8)) / 1.8, dim=1)
    mean_conf_t = float(tempered.max(dim=1).values.mean().item())
    print(f"mean confidence after a simple temperature soften (T=1.8): {mean_conf_t:.3f}")
    print("Softening does not change argmax accuracy; it only changes reported confidence.")


def make_leaky_table(n: int = 400) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 3)
    y = ((0.8 * x[:, 0] - 0.5 * x[:, 1] + 0.2 * torch.randn(n)) > 0).long()
    leak = y.float().unsqueeze(1)  # illegal copy of the label
    honest = x
    leaked = torch.cat([x, leak], dim=1)
    return honest, leaked, y


def audit_leakage(device: torch.device) -> None:
    print("\n=== Audit 3: leakage reminder ===")
    honest, leaked, y = make_leaky_table()
    n_train = 280
    honest_model = LinearSoftmax(in_features=3).to(device)
    leak_model = LinearSoftmax(in_features=4).to(device)
    train_classifier(honest_model, honest[:n_train], y[:n_train], device, epochs=25, lr=0.05)
    train_classifier(leak_model, leaked[:n_train], y[:n_train], device, epochs=25, lr=0.05)

    pred_h, _ = predict(honest_model, honest[n_train:], device)
    pred_l, _ = predict(leak_model, leaked[n_train:], device)
    print(f"honest features test accuracy: {accuracy(pred_h, y[n_train:]):.3f}")
    print(f"leaked-label feature test accuracy: {accuracy(pred_l, y[n_train:]):.3f}")

    # Deployment-time reality: the leak column is unavailable, so fill with zeros.
    leaked_missing = leaked[n_train:].clone()
    leaked_missing[:, -1] = 0.0
    pred_missing, _ = predict(leak_model, leaked_missing, device)
    print(f"leaked model when the leak column is missing at inference: {accuracy(pred_missing, y[n_train:]):.3f}")
    print("A near-perfect leaked score is a warning, not a victory.")


def make_small_linear_task(n: int = 80, n_features: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny, mostly linear table with unused noise features and modest label noise."""
    x = torch.randn(n, n_features)
    weights = torch.zeros(n_features)
    weights[:3] = torch.tensor([1.2, -0.9, 0.7])
    y = ((x @ weights + 0.55 * torch.randn(n)) > 0).long()
    return x, y


def audit_classical_baseline(device: torch.device, out_dir: Path) -> None:
    print("\n=== Audit 4: when a classical baseline beats a deep net ===")
    # Local seed keeps this audit independent of the earlier demos.
    set_seed(19)
    x, y = make_small_linear_task()
    n_train = 28
    x_train, y_train = x[:n_train], y[:n_train]
    x_test, y_test = x[n_train:], y[n_train:]
    print(f"tiny data: train={n_train} test={x_test.shape[0]} features={x.shape[1]}")

    linear = LinearSoftmax(in_features=x.shape[1]).to(device)
    deep = WideMLP(in_features=x.shape[1], hidden=96).to(device)
    lin_hist = train_classifier(linear, x_train, y_train, device, epochs=80, lr=0.05, batch_size=8)
    deep_hist = train_classifier(deep, x_train, y_train, device, epochs=120, lr=0.015, batch_size=8)
    plot_curve(lin_hist, "Linear baseline train loss", "epoch", "loss", save_path=out_dir / "linear_small_n.png")
    plot_curve(deep_hist, "Wide MLP train loss on tiny n", "epoch", "loss", save_path=out_dir / "mlp_small_n.png")

    pred_lin_tr, _ = predict(linear, x_train, device)
    pred_deep_tr, _ = predict(deep, x_train, device)
    pred_lin, _ = predict(linear, x_test, device)
    pred_deep, _ = predict(deep, x_test, device)
    lin_test = accuracy(pred_lin, y_test)
    deep_test = accuracy(pred_deep, y_test)
    print(f"linear train acc={accuracy(pred_lin_tr, y_train):.3f}  test acc={lin_test:.3f}")
    print(f"wide MLP train acc={accuracy(pred_deep_tr, y_train):.3f}  test acc={deep_test:.3f}")
    if lin_test > deep_test:
        print("Result: the linear baseline wins on held-out accuracy.")
    elif lin_test == deep_test:
        print("Result: held-out accuracy tied; the extra MLP capacity bought nothing.")
    else:
        print("Result: the MLP won this draw; still keep the baseline as the reference.")
    print("On tiny, mostly linear problems, extra capacity often memorizes noise.")
    print("Always fit a simple baseline before declaring a neural net necessary.")


def print_audit_card() -> None:
    print("\n=== Limitation card ===")
    print("1. Report slice metrics, not only overall accuracy.")
    print("2. Compare predicted confidence with empirical hit rate.")
    print("3. Hunt for features that cannot exist at decision time.")
    print("4. Fit a linear or rule baseline on the same split.")
    print("5. If the model fails a slice or a missing-feature test, do not ship the overall score.")


def main() -> None:
    set_seed(21)
    device = get_device(prefer_cuda=False)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 22: Ethics and Limitations Lab ===")
    print(f"device={device}")
    audit_dataset_bias(device, out_dir)
    audit_overconfidence(device, out_dir)
    audit_leakage(device)
    audit_classical_baseline(device, out_dir)
    print_audit_card()
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
