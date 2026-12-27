"""Chapter 15 lab: LSTM gates and cell state; RNN vs LSTM on the same toy task."""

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

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_curve


SEQ_LEN = 24
N_TRAIN = 768
N_TEST = 192
BATCH_SIZE = 32
HIDDEN_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 0.01
INPUT_SIZE = 1
N_CLASSES = 2


class ManualLSTMCell(nn.Module):
    """Classic LSTM cell with input, forget, candidate, and output gates."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        packed = input_size + hidden_size
        self.gates = nn.Linear(packed, 4 * hidden_size)

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        packed = torch.cat([x_t, h_prev], dim=-1)
        raw = self.gates(packed)
        i_raw, f_raw, g_raw, o_raw = raw.chunk(4, dim=-1)
        input_gate = torch.sigmoid(i_raw)
        forget_gate = torch.sigmoid(f_raw)
        candidate = torch.tanh(g_raw)
        output_gate = torch.sigmoid(o_raw)
        c_t = forget_gate * c_prev + input_gate * candidate
        h_t = output_gate * torch.tanh(c_t)
        internals = {
            "input_gate": input_gate,
            "forget_gate": forget_gate,
            "candidate": candidate,
            "output_gate": output_gate,
        }
        return h_t, c_t, internals


class UnrolledLSTMClassifier(nn.Module):
    """Unroll ManualLSTMCell, then classify from the last hidden state."""

    def __init__(self, input_size: int, hidden_size: int, n_classes: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = ManualLSTMCell(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.hidden_size)
        c = x.new_zeros(batch, self.hidden_size)
        hidden_trace = []
        cell_trace = []
        for t in range(seq_len):
            h, c, _ = self.cell(x[:, t, :], h, c)
            hidden_trace.append(h)
            cell_trace.append(c)
        logits = self.head(h)
        return logits, torch.stack(hidden_trace, dim=1), torch.stack(cell_trace, dim=1)


class ManualRNNCell(nn.Module):
    """Elman RNN cell used as the baseline on the same memory task."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_to_hidden = nn.Linear(input_size, hidden_size)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.input_to_hidden(x_t) + self.hidden_to_hidden(h_prev))


class UnrolledRNNClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, n_classes: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = ManualRNNCell(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.hidden_size)
        hidden_trace = []
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
            hidden_trace.append(h)
        logits = self.head(h)
        return logits, torch.stack(hidden_trace, dim=1)


def make_first_token_memory(
    n: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same protocol as Chapter 14: label is 1 iff the first token is +1."""
    bits = torch.randint(0, 2, (n, seq_len, 1), device=device)
    signs = bits.float() * 2.0 - 1.0
    labels = (signs[:, 0, 0] > 0).long()
    return signs, labels


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().item())


def lstm_gate_walkthrough(device: torch.device) -> None:
    """Print gate values for a short hand-built sequence."""
    set_seed(7)
    cell = ManualLSTMCell(input_size=1, hidden_size=3).to(device)
    xs = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], device=device)
    h = torch.zeros(1, 3, device=device)
    c = torch.zeros(1, 3, device=device)
    print("--- LSTM gate walkthrough (hidden_size=3) ---")
    print(f"h_0={h[0].tolist()}  c_0={c[0].tolist()}")
    for t in range(xs.shape[0]):
        x_t = xs[t : t + 1]
        h, c, gates = cell(x_t, h, c)
        print(
            f"t={t + 1} x={float(xs[t, 0]):+.1f}  "
            f"i={_fmt(gates['input_gate'])}  "
            f"f={_fmt(gates['forget_gate'])}  "
            f"g={_fmt(gates['candidate'])}  "
            f"o={_fmt(gates['output_gate'])}"
        )
        print(f"     c_t={_fmt(c)}  h_t={_fmt(h)}")


def _fmt(t: torch.Tensor) -> str:
    vals = t.detach().cpu().reshape(-1).tolist()
    return "[" + ", ".join(f"{v:+.3f}" for v in vals) + "]"


def train_model(
    model: nn.Module,
    loader: DataLoader,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    device: torch.device,
    epochs: int,
    tag: str,
) -> tuple[list[float], float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            logits = out[0]
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.item())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)
        history.append(mean_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            acc = evaluate_acc(model, x_test, y_test)
            print(f"{tag} epoch {epoch:02d}  train_loss={mean_loss:.4f}  test_acc={acc:.3f}")
    final_acc = evaluate_acc(model, x_test, y_test)
    return history, final_acc


@torch.no_grad()
def evaluate_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    logits = model(x)[0]
    return accuracy_from_logits(logits, y)


def plot_compare(
    rnn_hist: list[float],
    lstm_hist: list[float],
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rnn_hist, linewidth=2, label="RNN")
    ax.plot(lstm_hist, linewidth=2, label="LSTM")
    ax.set_title("Train loss: RNN vs LSTM on first-token memory")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy")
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

    print("=== Chapter 15: LSTM Lab ===")
    print(f"device={device}")
    lstm_gate_walkthrough(device)

    x_train, y_train = make_first_token_memory(N_TRAIN, SEQ_LEN, device)
    x_test, y_test = make_first_token_memory(N_TEST, SEQ_LEN, device)
    print("\n--- Shared first-token memory task ---")
    print(f"seq_len={SEQ_LEN} train={tuple(x_train.shape)} test={tuple(x_test.shape)}")
    print("label = 1 iff first token is +1; remaining tokens are distractors")

    loader = DataLoader(
        TensorDataset(x_train.cpu(), y_train.cpu()),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    set_seed(42)
    rnn = UnrolledRNNClassifier(INPUT_SIZE, HIDDEN_SIZE, N_CLASSES).to(device)
    print("\n--- Train RNN baseline ---")
    rnn_hist, rnn_acc = train_model(
        rnn, loader, x_test, y_test, device, EPOCHS, tag="RNN "
    )

    set_seed(42)
    lstm = UnrolledLSTMClassifier(INPUT_SIZE, HIDDEN_SIZE, N_CLASSES).to(device)
    print("\n--- Train LSTM ---")
    lstm_hist, lstm_acc = train_model(
        lstm, loader, x_test, y_test, device, EPOCHS, tag="LSTM"
    )

    lstm.eval()
    with torch.no_grad():
        logits, h_trace, c_trace = lstm(x_test[:1])
        pred = int(logits.argmax(dim=1).item())
    print("\n--- LSTM traces on one test sequence ---")
    print(f"sequence={x_test[0, :, 0].tolist()}")
    print(f"true_label={int(y_test[0])} pred={pred}")
    print(
        "mean |c_t| per step:",
        [round(float(v), 4) for v in c_trace[0].abs().mean(dim=1).tolist()],
    )
    print(
        "mean |h_t| per step:",
        [round(float(v), 4) for v in h_trace[0].abs().mean(dim=1).tolist()],
    )

    print("\n--- Comparison ---")
    print(f"RNN  final test_acc={rnn_acc:.3f}")
    print(f"LSTM final test_acc={lstm_acc:.3f}")

    plot_compare(rnn_hist, lstm_hist, out_dir / "rnn_vs_lstm_loss.png")
    plot_curve(
        c_trace[0, :, 0].detach().cpu().tolist(),
        title="LSTM cell state unit 0 across time",
        xlabel="time step",
        ylabel="c_t[0]",
        save_path=out_dir / "cell_state_unit0.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
