"""Chapter 18 lab: tiny Transformer encoder built from modules, not nn.Transformer."""

from __future__ import annotations

import math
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


# Token ids: 0=PAD, 1=A, 2=B, 3=X, 4=Y
PAD, TOK_A, TOK_B, TOK_X, TOK_Y = 0, 1, 2, 3, 4
VOCAB_SIZE = 5
SEQ_LEN = 8
D_MODEL = 32
N_HEADS = 4
D_FF = 64
N_LAYERS = 2
N_TRAIN = 1024
N_TEST = 256
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.003
N_CLASSES = 2


class SinusoidalPositionalEncoding(nn.Module):
    """Classic sine/cosine position code added to token embeddings."""

    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pe[:, : x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention written with Linear maps and scaled dots.

    nn.MultiheadAttention implements the same computation. This class keeps the
    projections, head split, and softmax visible for study.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, v)
        merged = mixed.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.out_proj(merged), weights


class FeedForward(nn.Module):
    """Position-wise MLP: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Pre-norm encoder block: residual around MHA, then residual around FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, weights


class TinyTransformerEncoder(nn.Module):
    """Embedding + optional PE + stacked encoder layers + mean pool classifier."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        n_classes: int,
        use_positional_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.use_positional_encoding = use_positional_encoding
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(token_ids)
        if self.use_positional_encoding:
            x = self.pos(x)
        last_weights = x.new_zeros(1)
        for layer in self.layers:
            x, last_weights = layer(x)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        logits = self.head(pooled)
        return logits, last_weights


def make_order_task(
    n: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Label is 1 iff token A appears before token B. Both tokens always occur once.

    A bag-of-tokens model sees the same multiset either way; order needs positions.
    """
    tokens = torch.full((n, seq_len), TOK_X, dtype=torch.long, device=device)
    noise = torch.randint(0, 2, (n, seq_len), device=device)
    tokens = torch.where(noise == 0, torch.full_like(tokens, TOK_X), torch.full_like(tokens, TOK_Y))
    labels = torch.zeros(n, dtype=torch.long, device=device)
    for i in range(n):
        pos = torch.randperm(seq_len, device=device)[:2]
        p_a = int(pos[0].item())
        p_b = int(pos[1].item())
        # Randomly decide which chosen slot is A vs B so order is balanced.
        if torch.rand((), device=device).item() < 0.5:
            tokens[i, p_a] = TOK_A
            tokens[i, p_b] = TOK_B
            labels[i] = 1 if p_a < p_b else 0
        else:
            tokens[i, p_a] = TOK_B
            tokens[i, p_b] = TOK_A
            labels[i] = 1 if p_b < p_a else 0
    return tokens, labels


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def positional_encoding_demo() -> None:
    pe = SinusoidalPositionalEncoding(d_model=8, max_len=6)
    table = pe.pe[0, :6].detach().cpu()
    print("--- Sinusoidal positional encoding (d_model=8, first 6 positions) ---")
    for t in range(6):
        row = ", ".join(f"{v:+.3f}" for v in table[t].tolist())
        print(f"pos {t}: {row}")
    # Nearby positions should be more similar than distant ones.
    p0 = table[0]
    p1 = table[1]
    p5 = table[5]
    sim01 = float(nn.functional.cosine_similarity(p0, p1, dim=0))
    sim05 = float(nn.functional.cosine_similarity(p0, p5, dim=0))
    print(f"cosine(pos0, pos1)={sim01:.3f}  cosine(pos0, pos5)={sim05:.3f}")


def compare_with_builtin_mha(device: torch.device) -> None:
    """Show that a library MultiheadAttention module is the same family of op."""
    d_model, n_heads, seq_len, batch = 16, 4, 5, 2
    x = torch.randn(batch, seq_len, d_model, device=device)
    builtin = nn.MultiheadAttention(
        embed_dim=d_model, num_heads=n_heads, batch_first=True
    ).to(device)
    out, weights = builtin(x, x, x, need_weights=True, average_attn_weights=True)
    print("\n--- nn.MultiheadAttention shape check (library module, explained) ---")
    print(f"input {tuple(x.shape)} -> output {tuple(out.shape)} weights {tuple(weights.shape)}")
    print("This lab's encoder uses an explicit MultiHeadSelfAttention module instead.")


def train_encoder(
    model: TinyTransformerEncoder,
    loader: DataLoader,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    device: torch.device,
    tag: str,
) -> tuple[list[float], float]:
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += float(loss.item())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)
        history.append(mean_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            acc = evaluate_acc(model, x_test, y_test)
            print(f"{tag} epoch {epoch:02d}  train_loss={mean_loss:.4f}  test_acc={acc:.3f}")
    return history, evaluate_acc(model, x_test, y_test)


@torch.no_grad()
def evaluate_acc(model: TinyTransformerEncoder, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    logits, _ = model(x)
    return accuracy_from_logits(logits, y)


def plot_compare(with_pe: list[float], without_pe: list[float], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(with_pe, linewidth=2, label="with positional encoding")
    ax.plot(without_pe, linewidth=2, label="without positional encoding")
    ax.set_title("Tiny encoder train loss on A-before-B task")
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

    print("=== Chapter 18: Transformer Lab ===")
    print(f"device={device}")
    positional_encoding_demo()
    compare_with_builtin_mha(device)

    x_train, y_train = make_order_task(N_TRAIN, SEQ_LEN, device)
    x_test, y_test = make_order_task(N_TEST, SEQ_LEN, device)
    print("\n--- Order task: is A before B? ---")
    print(f"train tokens={tuple(x_train.shape)} labels={tuple(y_train.shape)}")
    print(f"example tokens={x_train[0].tolist()} label={int(y_train[0])} (1 means A before B)")
    print(f"positive rate train={float(y_train.float().mean()):.3f}")

    loader = DataLoader(
        TensorDataset(x_train.cpu(), y_train.cpu()),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    set_seed(42)
    model_pe = TinyTransformerEncoder(
        VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, N_CLASSES, use_positional_encoding=True
    ).to(device)
    print("\n--- Train encoder WITH positional encoding ---")
    hist_pe, acc_pe = train_encoder(
        model_pe, loader, x_test, y_test, device, tag="PE "
    )

    set_seed(42)
    model_nope = TinyTransformerEncoder(
        VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, N_CLASSES, use_positional_encoding=False
    ).to(device)
    print("\n--- Train encoder WITHOUT positional encoding ---")
    hist_nope, acc_nope = train_encoder(
        model_nope, loader, x_test, y_test, device, tag="noPE"
    )

    model_pe.eval()
    with torch.no_grad():
        logits, weights = model_pe(x_test[:1])
        pred = int(logits.argmax(dim=1).item())
    print("\n--- Inspection ---")
    print(f"tokens={x_test[0].tolist()} true={int(y_test[0])} pred={pred}")
    print(f"last-layer attention weights shape={tuple(weights.shape)} (B, heads, T, T)")
    print(f"WITH PE    test_acc={acc_pe:.3f}")
    print(f"WITHOUT PE test_acc={acc_nope:.3f}")

    plot_curve(
        hist_pe,
        title="Encoder with PE: train loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "encoder_pe_loss.png",
    )
    plot_compare(hist_pe, hist_nope, out_dir / "pe_vs_no_pe_loss.png")
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
