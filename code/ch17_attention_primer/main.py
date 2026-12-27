"""Chapter 17 lab: soft attention, alignment scores, and single-head QKV retrieval."""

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


N_SLOTS = 4
KEY_DIM = 4
VALUE_DIM = 3
N_TRAIN = 1024
N_TEST = 256
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.02


def softmax_np(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max()
    exps = np.exp(shifted)
    return exps / exps.sum()


def soft_attention_numpy_demo() -> None:
    """Hand-worked alignment: query dotted with three encoder keys."""
    query = np.array([1.0, 0.2, -0.1], dtype=np.float64)
    keys = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.1, 0.8, 0.2],
            [-0.4, 0.0, 0.7],
        ],
        dtype=np.float64,
    )
    values = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ],
        dtype=np.float64,
    )
    raw = keys @ query
    scale = np.sqrt(keys.shape[1])
    scaled = raw / scale
    weights = softmax_np(scaled)
    context = weights @ values
    print("--- Soft attention numeric demo ---")
    print(f"query={query.tolist()}")
    print(f"raw alignment scores={np.round(raw, 4).tolist()}")
    print(f"scaled scores ( / sqrt(d) )={np.round(scaled, 4).tolist()}")
    print(f"attention weights={np.round(weights, 4).tolist()}")
    print(f"context vector={np.round(context, 4).tolist()}")
    print(f"weights sum={weights.sum():.4f} (must be 1)")


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-head attention: softmax(Q K^T / sqrt(d)) V.

    Shapes: query (B, 1, D), key/value (B, S, D) -> context (B, 1, D), weights (B, 1, S).
    """
    d = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / (d ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    context = torch.matmul(weights, value)
    return context, weights


class SingleHeadRetriever(nn.Module):
    """Project memory slots into K/V and the cue into Q, then retrieve a value."""

    def __init__(self, key_dim: int, value_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(key_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(key_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(value_dim, attn_dim, bias=False)
        self.out = nn.Linear(attn_dim, value_dim)

    def forward(
        self,
        cue: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # cue: (B, key_dim); keys: (B, S, key_dim); values: (B, S, value_dim)
        q = self.q_proj(cue).unsqueeze(1)
        k = self.k_proj(keys)
        v = self.v_proj(values)
        context, weights = scaled_dot_product_attention(q, k, v)
        pred = self.out(context.squeeze(1))
        return pred, weights.squeeze(1)


def make_retrieval_batch(
    n: int,
    n_slots: int,
    key_dim: int,
    value_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each example stores n_slots random keys with one-hot values; cue matches one key.

    The model must place attention on the matching slot and copy that slot's value.
    """
    keys = torch.randn(n, n_slots, key_dim, device=device)
    keys = nn.functional.normalize(keys, dim=-1)
    slot = torch.randint(0, n_slots, (n,), device=device)
    values = torch.zeros(n, n_slots, value_dim, device=device)
    # Distinct value patterns: a one-hot of length value_dim, cycling by slot index.
    for s in range(n_slots):
        values[:, s, s % value_dim] = 1.0
        values[:, s, (s + 1) % value_dim] += 0.25
    cue = keys[torch.arange(n, device=device), slot]
    target = values[torch.arange(n, device=device), slot]
    return cue, keys, values, target, slot


def alignment_accuracy(weights: torch.Tensor, slot: torch.Tensor) -> float:
    pred_slot = weights.argmax(dim=-1)
    return float((pred_slot == slot).float().mean().item())


def plot_attention_heatmap(weights: np.ndarray, save_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(weights, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xlabel("memory slot")
    ax.set_ylabel("example")
    ax.set_title("Attention weights on retrieval test examples")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 17: Attention Primer Lab ===")
    print(f"device={device}")
    soft_attention_numpy_demo()

    cue_tr, keys_tr, values_tr, target_tr, slot_tr = make_retrieval_batch(
        N_TRAIN, N_SLOTS, KEY_DIM, VALUE_DIM, device
    )
    cue_te, keys_te, values_te, target_te, slot_te = make_retrieval_batch(
        N_TEST, N_SLOTS, KEY_DIM, VALUE_DIM, device
    )
    print("\n--- QKV retrieval task ---")
    print(
        f"slots={N_SLOTS} key_dim={KEY_DIM} value_dim={VALUE_DIM} "
        f"train={N_TRAIN} test={N_TEST}"
    )
    print(f"example cue={cue_tr[0].tolist()}")
    print(f"example keys=\n{keys_tr[0].detach().cpu().numpy()}")
    print(f"target slot={int(slot_tr[0])} target value={target_tr[0].tolist()}")

    loader = DataLoader(
        TensorDataset(
            cue_tr.cpu(),
            keys_tr.cpu(),
            values_tr.cpu(),
            target_tr.cpu(),
            slot_tr.cpu(),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    model = SingleHeadRetriever(KEY_DIM, VALUE_DIM, attn_dim=8).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    history: list[float] = []

    print("\n--- Train single-head retriever ---")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        n_batches = 0
        for cue, keys, values, target, _slot in loader:
            cue = cue.to(device)
            keys = keys.to(device)
            values = values.to(device)
            target = target.to(device)
            opt.zero_grad(set_to_none=True)
            pred, _weights = model(cue, keys, values)
            loss = loss_fn(pred, target)
            loss.backward()
            opt.step()
            total += float(loss.item())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)
        history.append(mean_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                pred, weights = model(cue_te, keys_te, values_te)
                mse = float(loss_fn(pred, target_te).item())
                acc = alignment_accuracy(weights, slot_te)
            print(
                f"epoch {epoch:02d}  train_mse={mean_loss:.4f}  "
                f"test_mse={mse:.4f}  align_acc={acc:.3f}"
            )

    model.eval()
    with torch.no_grad():
        pred, weights = model(cue_te, keys_te, values_te)
        mse = float(loss_fn(pred, target_te).item())
        acc = alignment_accuracy(weights, slot_te)
    print("\n--- Retrieval inspection ---")
    print(f"final test_mse={mse:.4f} align_acc={acc:.3f}")
    for i in range(3):
        w = weights[i].detach().cpu().numpy()
        print(
            f"ex{i}: true_slot={int(slot_te[i])}  "
            f"weights={np.round(w, 3).tolist()}  "
            f"pred={np.round(pred[i].cpu().numpy(), 3).tolist()}  "
            f"target={target_te[i].cpu().numpy().tolist()}"
        )

    plot_curve(
        history,
        title="QKV retrieval train MSE",
        xlabel="epoch",
        ylabel="MSE",
        save_path=out_dir / "retrieval_loss.png",
    )
    plot_attention_heatmap(
        weights[:12].detach().cpu().numpy(),
        out_dir / "attention_heatmap.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
