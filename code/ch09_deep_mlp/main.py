"""Chapter 09 lab: deeper MLPs on a nonlinear synthetic classification task.

The toy data are two classes arranged as a lantern core and a surrounding
halo. Linear separators fail; depth, activations, initialization, BatchNorm,
and Dropout change how easily a curved decision surface appears.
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

N_SAMPLES = 520
TRAIN_FRACTION = 0.70
BATCH_SIZE = 32
EPOCHS = 60
COMPARE_EPOCHS = 28
LEARNING_RATE = 0.015
HIDDEN_WIDTH = 20


def make_lantern_halo(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Class 0 sits in a central lantern; class 1 forms a noisy halo."""
    n0 = n // 2
    n1 = n - n0
    radius0 = np.random.normal(0.62, 0.28, size=n0).clip(0.04, 1.28)
    angle0 = np.random.uniform(0.0, 2.0 * np.pi, size=n0)
    core = np.stack([radius0 * np.cos(angle0), radius0 * np.sin(angle0)], axis=1)

    radius1 = np.random.normal(1.72, 0.30, size=n1).clip(1.12, 2.50)
    angle1 = np.random.uniform(0.0, 2.0 * np.pi, size=n1)
    halo = np.stack([radius1 * np.cos(angle1), radius1 * np.sin(angle1)], axis=1)
    # Mild coordinate noise keeps the boundary curved but not perfectly clean.
    core = core + np.random.normal(0.0, 0.06, size=core.shape)
    halo = halo + np.random.normal(0.0, 0.06, size=halo.shape)

    x = np.concatenate([core, halo], axis=0).astype(np.float32)
    y = np.concatenate(
        [np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)]
    )
    order = np.random.permutation(n)
    return x[order], y[order]


def split_train_val(
    x: np.ndarray, y: np.ndarray, train_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_train = int(len(x) * train_fraction)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def make_loader(
    x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def activation_layer(name: str) -> nn.Module:
    table = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "gelu": nn.GELU(),
    }
    if name not in table:
        raise ValueError(f"Unknown activation: {name}")
    return table[name]


class DeepMLP(nn.Module):
    """Three hidden layers with optional BatchNorm and Dropout."""

    def __init__(
        self,
        in_features: int = 2,
        hidden: int = HIDDEN_WIDTH,
        n_classes: int = 2,
        activation: str = "relu",
        use_batchnorm: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        widths = [in_features, hidden, hidden, hidden]
        for i in range(3):
            layers.append(nn.Linear(widths[i], widths[i + 1]))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(widths[i + 1]))
            layers.append(activation_layer(activation))
            if dropout_p > 0.0:
                layers.append(nn.Dropout(dropout_p))
        layers.append(nn.Linear(hidden, n_classes))
        self.net = nn.Sequential(*layers)
        self.activation_name = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearClassifier(nn.Module):
    """Baseline that can only draw a straight decision boundary."""

    def __init__(self, in_features: int = 2, n_classes: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def init_weights(model: nn.Module, scheme: str) -> None:
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue
        if scheme == "xavier":
            nn.init.xavier_uniform_(module.weight)
        elif scheme == "kaiming":
            nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        elif scheme == "large":
            nn.init.normal_(module.weight, mean=0.0, std=1.5)
        elif scheme == "tiny":
            nn.init.normal_(module.weight, mean=0.0, std=0.002)
        else:
            raise ValueError(f"Unknown init scheme: {scheme}")
        nn.init.zeros_(module.bias)


@torch.no_grad()
def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    logits = model(torch.from_numpy(x).to(device))
    pred = logits.argmax(dim=1).cpu().numpy()
    return float((pred == y).mean())


@torch.no_grad()
def accuracy_train_mode(
    model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device
) -> float:
    """Accuracy while leaving Dropout masks active."""
    model.train()
    logits = model(torch.from_numpy(x).to(device))
    pred = logits.argmax(dim=1).cpu().numpy()
    return float((pred == y).mean())


@torch.no_grad()
def hidden_activation_std(model: DeepMLP, x: np.ndarray, device: torch.device) -> float:
    """Measure spread of the first hidden activation on a probe batch."""
    model.eval()
    tensor = torch.from_numpy(x).to(device)
    h = tensor
    seen_act = False
    for layer in model.net:
        h = layer(h)
        if isinstance(layer, (nn.ReLU, nn.Tanh, nn.Sigmoid, nn.GELU)):
            seen_act = True
            break
    if not seen_act:
        return float("nan")
    return float(h.std().item())


def train_classifier(
    model: nn.Module,
    loader: DataLoader,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    log_every: int = 15,
) -> list[float]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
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
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y).item())
        history.append(val_loss)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            acc = accuracy(model, x_val, y_val, device)
            print(
                f"  epoch {epoch:03d}  train={running / max(n_seen, 1):.4f}  "
                f"val={val_loss:.4f}  acc={acc:.3f}"
            )
    return history


def plot_points(x: np.ndarray, y: np.ndarray, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(x[y == 0, 0], x[y == 0, 1], s=16, alpha=0.75, label="lantern core")
    ax.scatter(x[y == 1, 0], x[y == 1, 1], s=16, alpha=0.75, label="halo")
    ax.set_aspect("equal")
    ax.set_title("Synthetic lantern-and-halo classes")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def plot_decision_surface(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    title: str,
    save_path: Path,
) -> None:
    model.eval()
    pad = 0.4
    x_min, x_max = float(x[:, 0].min() - pad), float(x[:, 0].max() + pad)
    y_min, y_max = float(x[:, 1].min() - pad), float(x[:, 1].max() + pad)
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 220),
        np.linspace(y_min, y_max, 220),
    )
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    logits = model(torch.from_numpy(grid).to(device))
    zz = logits.argmax(dim=1).cpu().numpy().reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(5.8, 5.5))
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], alpha=0.28, colors=["#9ecae1", "#fdae6b"])
    ax.scatter(x[y == 0, 0], x[y == 0, 1], s=14, alpha=0.8, label="core")
    ax.scatter(x[y == 1, 0], x[y == 1, 1], s=14, alpha=0.8, label="halo")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def run_named(
    name: str,
    model: nn.Module,
    loader: DataLoader,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    device: torch.device,
) -> tuple[nn.Module, list[float], float]:
    print(f"\n--- {name} ---")
    history = train_classifier(
        model, loader, x_val, y_val, epochs, LEARNING_RATE, device
    )
    acc = accuracy(model, x_val, y_val, device)
    print(f"  final val accuracy={acc:.3f}")
    return model, history, acc


def main() -> None:
    set_seed(11)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 09: Deep MLP Lab ===")
    print(f"device={device}")

    x, y = make_lantern_halo(N_SAMPLES)
    x_train, y_train, x_val, y_val = split_train_val(x, y, TRAIN_FRACTION)
    print(f"train X={tuple(x_train.shape)} y={tuple(y_train.shape)}")
    print(f"val   X={tuple(x_val.shape)} y={tuple(y_val.shape)}")
    print(f"class balance train: {(y_train == 0).mean():.2f} core / {(y_train == 1).mean():.2f} halo")
    plot_points(x, y, out_dir / "lantern_halo_data.png")

    loader = make_loader(x_train, y_train, BATCH_SIZE, shuffle=True)

    linear, hist_linear, acc_linear = run_named(
        "Linear classifier baseline",
        LinearClassifier(),
        loader,
        x_val,
        y_val,
        COMPARE_EPOCHS,
        device,
    )

    deep = DeepMLP(activation="relu", use_batchnorm=False, dropout_p=0.0)
    init_weights(deep, "kaiming")
    deep, hist_deep, acc_deep = run_named(
        "Deep MLP + ReLU + Kaiming init",
        deep,
        loader,
        x_val,
        y_val,
        EPOCHS,
        device,
    )

    act_scores: dict[str, float] = {}
    act_histories: dict[str, list[float]] = {}
    for act in ("relu", "tanh", "sigmoid", "gelu"):
        model = DeepMLP(activation=act)
        scheme = "kaiming" if act == "relu" else "xavier"
        init_weights(model, scheme)
        _, hist, acc = run_named(
            f"Activation sweep: {act} ({scheme})",
            model,
            loader,
            x_val,
            y_val,
            COMPARE_EPOCHS,
            device,
        )
        act_scores[act] = acc
        act_histories[act] = hist

    print("\n--- Initialization probe (first hidden std, untrained) ---")
    probe = x_train[:64]
    init_stds: dict[str, float] = {}
    for scheme in ("tiny", "xavier", "kaiming", "large"):
        model = DeepMLP(activation="relu")
        init_weights(model, scheme)
        model.to(device)
        std = hidden_activation_std(model, probe, device)
        init_stds[scheme] = std
        print(f"  {scheme:7s}  hidden std={std:.4f}")

    init_acc: dict[str, float] = {}
    for scheme in ("tiny", "large"):
        model = DeepMLP(activation="relu")
        init_weights(model, scheme)
        _, _, acc = run_named(
            f"Init stress test: {scheme}",
            model,
            loader,
            x_val,
            y_val,
            COMPARE_EPOCHS,
            device,
        )
        init_acc[scheme] = acc

    bn_model = DeepMLP(activation="relu", use_batchnorm=True, dropout_p=0.0)
    init_weights(bn_model, "kaiming")
    bn_model, hist_bn, acc_bn = run_named(
        "Deep MLP + BatchNorm",
        bn_model,
        loader,
        x_val,
        y_val,
        COMPARE_EPOCHS,
        device,
    )

    drop_model = DeepMLP(activation="relu", use_batchnorm=False, dropout_p=0.35)
    init_weights(drop_model, "kaiming")
    drop_model, hist_drop, acc_drop = run_named(
        "Deep MLP + Dropout p=0.35",
        drop_model,
        loader,
        x_val,
        y_val,
        COMPARE_EPOCHS,
        device,
    )

    print("\n=== Validation accuracy summary ===")
    print(f"linear baseline     {acc_linear:.3f}")
    print(f"deep ReLU           {acc_deep:.3f}")
    for act, acc in act_scores.items():
        print(f"activation {act:7s}  {acc:.3f}")
    print(f"tiny init           {init_acc['tiny']:.3f}")
    print(f"large init          {init_acc['large']:.3f}")
    print(f"BatchNorm           {acc_bn:.3f}")
    print(f"Dropout             {acc_drop:.3f}")
    drop_model.train()
    train_acc_dropout_on = accuracy_train_mode(drop_model, x_train, y_train, device)
    drop_model.eval()
    train_acc_dropout_off = accuracy(drop_model, x_train, y_train, device)
    print(
        f"Dropout train acc with masks on={train_acc_dropout_on:.3f}  "
        f"eval mode={train_acc_dropout_off:.3f}"
    )

    plot_curve(
        hist_linear,
        title="Linear baseline: val cross-entropy",
        xlabel="epoch",
        ylabel="loss",
        save_path=out_dir / "linear_loss.png",
    )
    plot_curve(
        hist_deep,
        title="Deep ReLU MLP: val cross-entropy",
        xlabel="epoch",
        ylabel="loss",
        save_path=out_dir / "deep_relu_loss.png",
    )
    plot_curve(
        hist_bn,
        title="Deep MLP + BatchNorm: val cross-entropy",
        xlabel="epoch",
        ylabel="loss",
        save_path=out_dir / "batchnorm_loss.png",
    )
    plot_curve(
        hist_drop,
        title="Deep MLP + Dropout: val cross-entropy",
        xlabel="epoch",
        ylabel="loss",
        save_path=out_dir / "dropout_loss.png",
    )
    plot_decision_surface(
        linear,
        x_val,
        y_val,
        device,
        title="Linear decision surface (val)",
        save_path=out_dir / "linear_surface.png",
    )
    plot_decision_surface(
        deep,
        x_val,
        y_val,
        device,
        title="Deep ReLU decision surface (val)",
        save_path=out_dir / "deep_relu_surface.png",
    )
    plot_decision_surface(
        bn_model,
        x_val,
        y_val,
        device,
        title="BatchNorm MLP decision surface (val)",
        save_path=out_dir / "batchnorm_surface.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
