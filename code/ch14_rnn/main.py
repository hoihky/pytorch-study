"""Chapter 14 lab: recurrent nets, hidden-state unroll, vanishing-gradient demo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".mplconfig"),
)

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


SEQ_LEN = 12
N_TRAIN = 640
N_TEST = 160
BATCH_SIZE = 32
HIDDEN_SIZE = 16
EPOCHS = 35
LEARNING_RATE = 0.01
INPUT_SIZE = 1
N_CLASSES = 2


class ManualRNNCell(nn.Module):
    """One Elman RNN step: h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_to_hidden = nn.Linear(input_size, hidden_size, bias=True)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.input_to_hidden(x_t) + self.hidden_to_hidden(h_prev))


class UnrolledRNNClassifier(nn.Module):
    """Unroll a manual RNN cell across time, then classify from the last hidden state."""

    def __init__(self, input_size: int, hidden_size: int, n_classes: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = ManualRNNCell(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.hidden_size)
        hidden_trace = []
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
            hidden_trace.append(h)
        stacked = torch.stack(hidden_trace, dim=1)
        logits = self.head(h)
        return logits, stacked


def make_first_token_memory(
    n: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Toy task: label is 1 iff the first step equals +1; later steps are distractors.

    Each sequence is a length-T vector of +/-1 values with shape (n, seq_len, 1).
    The network must carry the first token across the remaining T-1 steps.
    """
    bits = torch.randint(0, 2, (n, seq_len, 1), device=device)
    signs = bits.float() * 2.0 - 1.0
    labels = (signs[:, 0, 0] > 0).long()
    return signs, labels


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().item())


def numpy_unroll_demo() -> list[float]:
    """Print a tiny scalar RNN unroll so the recurrence is visible without autograd."""
    xs = [0.8, -0.3, 0.5, 0.1, -0.6]
    w_xh, w_hh, bias = 0.9, 0.6, 0.05
    h = 0.0
    hidden_values = [h]
    print("--- Scalar hidden-state unroll (NumPy) ---")
    print(f"h_0 = {h:.4f}")
    for t, x_t in enumerate(xs, start=1):
        pre = w_xh * x_t + w_hh * h + bias
        h = float(np.tanh(pre))
        hidden_values.append(h)
        print(
            f"t={t}: x={x_t:+.2f}  pre=w_xh*x + w_hh*h + b = {pre:+.4f}  "
            f"h_t=tanh(pre)={h:+.4f}"
        )
    return hidden_values


def vanishing_gradient_demo(
    seq_lens: list[int],
    recurrent_scale: float,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Measure ||dL/dx_0|| versus ||dL/dx_{T-1}|| as sequence length grows.

    A small recurrent scale keeps the Jacobian product well below 1, so the
    gradient that reaches the first time step shrinks with T.
    """
    hidden_size = 8
    first_norms: list[float] = []
    last_norms: list[float] = []
    print("\n--- Vanishing-gradient intuition ---")
    print(
        f"recurrent_scale={recurrent_scale:.2f}  "
        "(smaller scale => faster decay of early-step gradients)"
    )
    for seq_len in seq_lens:
        cell = ManualRNNCell(1, hidden_size).to(device)
        with torch.no_grad():
            cell.hidden_to_hidden.weight.mul_(recurrent_scale)
            cell.input_to_hidden.weight.mul_(0.8)
        x = torch.randn(1, seq_len, 1, device=device, requires_grad=True)
        h = x.new_zeros(1, hidden_size)
        for t in range(seq_len):
            h = cell(x[:, t, :], h)
        loss = h.pow(2).sum()
        loss.backward()
        assert x.grad is not None
        g_first = float(x.grad[0, 0].norm().item())
        g_last = float(x.grad[0, -1].norm().item())
        first_norms.append(g_first)
        last_norms.append(g_last)
        ratio = g_first / max(g_last, 1e-12)
        print(
            f"T={seq_len:2d}  ||dL/dx_0||={g_first:.6e}  "
            f"||dL/dx_T||={g_last:.6e}  ratio={ratio:.4e}"
        )
    return first_norms, last_norms


def train_one_epoch(
    model: UnrolledRNNClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: UnrolledRNNClassifier,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    logits, hidden = model(x)
    loss = float(nn.functional.cross_entropy(logits, y).item())
    acc = accuracy_from_logits(logits, y)
    _ = hidden
    return loss, acc


def plot_two_curves(
    a: list[float],
    b: list[float],
    labels: tuple[str, str],
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(a, linewidth=2, label=labels[0])
    ax.plot(b, linewidth=2, label=labels[1])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 14: RNN Lab ===")
    print(f"device={device}")

    hidden_trace = numpy_unroll_demo()
    plot_curve(
        hidden_trace,
        title="Scalar RNN hidden state across time",
        xlabel="time (0 = h_0)",
        ylabel="h_t",
        save_path=out_dir / "scalar_unroll.png",
    )

    seq_lens = [4, 8, 12, 16, 24, 32]
    first_norms, last_norms = vanishing_gradient_demo(
        seq_lens, recurrent_scale=0.45, device=device
    )
    plot_two_curves(
        first_norms,
        last_norms,
        labels=("||dL/dx_0||", "||dL/dx_{T-1}||"),
        title="Gradient norms vs sequence length index",
        xlabel="index into seq_lens list",
        ylabel="gradient L2 norm",
        save_path=out_dir / "vanishing_grads.png",
    )

    x_train, y_train = make_first_token_memory(N_TRAIN, SEQ_LEN, device)
    x_test, y_test = make_first_token_memory(N_TEST, SEQ_LEN, device)
    print("\n--- First-token memory task ---")
    print(f"train x={tuple(x_train.shape)} y={tuple(y_train.shape)} seq_len={SEQ_LEN}")
    print(f"example sequence[0]={x_train[0, :, 0].tolist()} label={int(y_train[0])}")

    train_loader = DataLoader(
        TensorDataset(x_train.cpu(), y_train.cpu()),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    model = UnrolledRNNClassifier(INPUT_SIZE, HIDDEN_SIZE, N_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    history: list[float] = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        history.append(train_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            test_loss, test_acc = evaluate(model, x_test, y_test)
            print(
                f"epoch {epoch:02d}  train_loss={train_loss:.4f}  "
                f"test_loss={test_loss:.4f}  test_acc={test_acc:.3f}"
            )

    test_loss, test_acc = evaluate(model, x_test, y_test)
    model.eval()
    with torch.no_grad():
        logits, hidden = model(x_test[:1])
        pred = int(logits.argmax(dim=1).item())
    print("\n--- Hidden trace for one test sequence ---")
    print(f"sequence={x_test[0, :, 0].tolist()}")
    print(f"true_label={int(y_test[0])} pred={pred}")
    print(f"hidden shape={tuple(hidden.shape)} (batch, time, hidden)")
    print(
        "mean |h| per step:",
        [round(float(v), 4) for v in hidden[0].abs().mean(dim=1).tolist()],
    )
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.3f}")

    plot_curve(
        history,
        title="RNN train loss on first-token memory",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "rnn_train_loss.png",
    )
    plot_curve(
        hidden[0, :, 0].detach().cpu().tolist(),
        title="First hidden unit across time (one test sequence)",
        xlabel="time step",
        ylabel="h_t[0]",
        save_path=out_dir / "hidden_unit0.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
