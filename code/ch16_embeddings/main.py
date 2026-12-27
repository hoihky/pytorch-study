"""Chapter 16 lab: embedding tables, cosine similarity, toy next-item prediction."""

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


# Synthetic catalog: three item families plus two glue tokens.
VOCAB = [
    "<pad>",
    "cat",
    "dog",
    "wolf",
    "fox",
    "car",
    "bus",
    "truck",
    "van",
    "apple",
    "bread",
    "rice",
    "soup",
    "the",
    "a",
]
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
FAMILIES = {
    "animal": ["cat", "dog", "wolf", "fox"],
    "vehicle": ["car", "bus", "truck", "van"],
    "food": ["apple", "bread", "rice", "soup"],
}

EMBED_DIM = 8
WINDOW = 2
N_SENTENCES = 900
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 0.05


class SkipGramEmbeddings(nn.Module):
    """Lookup table plus a linear decoder that scores every vocabulary item."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, embed_dim)
        self.decoder = nn.Linear(embed_dim, vocab_size, bias=False)
        nn.init.uniform_(self.table.weight, -0.5, 0.5)

    def forward(self, center_ids: torch.Tensor) -> torch.Tensor:
        vectors = self.table(center_ids)
        return self.decoder(vectors)

    def vector(self, token_id: int) -> torch.Tensor:
        idx = torch.tensor([token_id], device=self.table.weight.device)
        return self.table(idx)[0]


def make_family_sentences(n: int, rng: np.random.Generator) -> list[list[str]]:
    """Build short same-family sequences so skip-gram co-occurrence can cluster items.

    Glue tokens appear only rarely. If every sentence shared "the" and "a", those
    hubs would pull unrelated content words toward one another.
    """
    family_names = list(FAMILIES.keys())
    sentences: list[list[str]] = []
    for _ in range(n):
        family = family_names[int(rng.integers(0, len(family_names)))]
        words = FAMILIES[family]
        length = int(rng.integers(4, 7))
        sent = [words[int(rng.integers(0, len(words)))] for _ in range(length)]
        if rng.random() < 0.15:
            sent = ["the"] + sent
        sentences.append(sent)
    return sentences


def skipgram_pairs(
    sentences: list[list[str]], window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    centers: list[int] = []
    contexts: list[int] = []
    for sent in sentences:
        ids = [TOKEN_TO_ID[tok] for tok in sent]
        for i, center in enumerate(ids):
            left = max(0, i - window)
            right = min(len(ids), i + window + 1)
            for j in range(left, right):
                if j == i:
                    continue
                centers.append(center)
                contexts.append(ids[j])
    return torch.tensor(centers, dtype=torch.long), torch.tensor(contexts, dtype=torch.long)


def cosine_similarity_matrix(weight: torch.Tensor) -> np.ndarray:
    normed = nn.functional.normalize(weight, dim=1)
    sim = normed @ normed.T
    return sim.detach().cpu().numpy()


def nearest_neighbors(
    weight: torch.Tensor, token: str, k: int = 4
) -> list[tuple[str, float]]:
    idx = TOKEN_TO_ID[token]
    sim = cosine_similarity_matrix(weight)
    scores = sim[idx]
    order = np.argsort(-scores)
    out: list[tuple[str, float]] = []
    for j in order:
        if int(j) == idx:
            continue
        out.append((VOCAB[int(j)], float(scores[int(j)])))
        if len(out) >= k:
            break
    return out


def print_lookup_demo(model: SkipGramEmbeddings) -> None:
    print("--- Embedding table lookup ---")
    print(f"table shape={tuple(model.table.weight.shape)}  (vocab, dim)")
    for tok in ["cat", "car", "apple"]:
        vec = model.vector(TOKEN_TO_ID[tok]).detach().cpu().numpy()
        rounded = ", ".join(f"{v:+.3f}" for v in vec)
        print(f"id({tok})={TOKEN_TO_ID[tok]}  e={rounded}")


def plot_similarity(sim: np.ndarray, save_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(VOCAB)))
    ax.set_yticks(range(len(VOCAB)))
    ax.set_xticklabels(VOCAB, rotation=90, fontsize=8)
    ax.set_yticklabels(VOCAB, fontsize=8)
    ax.set_title("Cosine similarity of learned embeddings")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_pca_scatter(weight: torch.Tensor, save_path: Path) -> None:
    """Project embeddings to 2-D with a tiny PCA (NumPy SVD) for a visual check."""
    import matplotlib.pyplot as plt

    x = weight.detach().cpu().numpy()
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    coords = x @ vt[:2].T
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(coords[:, 0], coords[:, 1], s=36)
    for i, tok in enumerate(VOCAB):
        ax.text(coords[i, 0] + 0.02, coords[i, 1] + 0.02, tok, fontsize=8)
    ax.set_title("Embedding PCA (first two components)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


class NextItemPredictor(nn.Module):
    """Predict the next catalog item from the current item embedding."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.table(item_ids))


def make_next_item_pairs(
    n: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Within a family, the next item is a different member of the same family."""
    current: list[int] = []
    nxt: list[int] = []
    family_names = list(FAMILIES.keys())
    for _ in range(n):
        family = family_names[int(rng.integers(0, len(family_names)))]
        words = FAMILIES[family]
        i = int(rng.integers(0, len(words)))
        j = int(rng.integers(0, len(words) - 1))
        if j >= i:
            j += 1
        current.append(TOKEN_TO_ID[words[i]])
        nxt.append(TOKEN_TO_ID[words[j]])
    return torch.tensor(current, dtype=torch.long), torch.tensor(nxt, dtype=torch.long)


def train_next_item(device: torch.device, rng: np.random.Generator) -> NextItemPredictor:
    x, y = make_next_item_pairs(1200, rng)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    model = NextItemPredictor(len(VOCAB), EMBED_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    print("\n--- Toy next-item prediction ---")
    for epoch in range(1, 21):
        model.train()
        total = 0.0
        n_batches = 0
        correct = 0
        seen = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item())
            n_batches += 1
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            seen += int(yb.numel())
        if epoch == 1 or epoch % 5 == 0 or epoch == 20:
            print(
                f"epoch {epoch:02d}  loss={total / n_batches:.4f}  "
                f"train_acc={correct / seen:.3f}"
            )
    model.eval()
    with torch.no_grad():
        for tok in ["cat", "bus", "rice"]:
            idx = torch.tensor([TOKEN_TO_ID[tok]], device=device)
            logits = model(idx)[0]
            top = torch.topk(logits, k=3)
            names = [VOCAB[int(i)] for i in top.indices.tolist()]
            print(f"given {tok:>5s} -> top next items {names}")
    return model


def main() -> None:
    set_seed(42)
    device = get_device(prefer_cuda=True)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    print("=== Chapter 16: Embeddings Lab ===")
    print(f"device={device}")
    print(f"vocab_size={len(VOCAB)} tokens={VOCAB}")

    sentences = make_family_sentences(N_SENTENCES, rng)
    print("example sentences:")
    for sent in sentences[:4]:
        print(" ", " ".join(sent))

    centers, contexts = skipgram_pairs(sentences, WINDOW)
    print(f"skip-gram pairs={centers.numel()} window={WINDOW}")

    model = SkipGramEmbeddings(len(VOCAB), EMBED_DIM).to(device)
    print_lookup_demo(model)
    print("(vectors above are untrained initial values)")

    loader = DataLoader(
        TensorDataset(centers, contexts),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []

    print("\n--- Train skip-gram style embeddings ---")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)
        history.append(mean_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f"epoch {epoch:02d}  loss={mean_loss:.4f}")

    print("\n--- Nearest neighbors after training ---")
    weight = model.table.weight.detach()
    for tok in ["cat", "car", "apple", "the"]:
        neigh = nearest_neighbors(weight, tok, k=4)
        pretty = ", ".join(f"{name}({score:.2f})" for name, score in neigh)
        print(f"{tok:>5s} -> {pretty}")

    sim = cosine_similarity_matrix(weight)
    cat_dog = float(sim[TOKEN_TO_ID["cat"], TOKEN_TO_ID["dog"]])
    cat_car = float(sim[TOKEN_TO_ID["cat"], TOKEN_TO_ID["car"]])
    print(f"\ncosine(cat, dog)={cat_dog:.3f}")
    print(f"cosine(cat, car)={cat_car:.3f}")

    train_next_item(device, rng)

    plot_curve(
        history,
        title="Skip-gram training loss",
        xlabel="epoch",
        ylabel="cross-entropy",
        save_path=out_dir / "skipgram_loss.png",
    )
    plot_similarity(sim, out_dir / "cosine_heatmap.png")
    plot_pca_scatter(weight, out_dir / "embedding_pca.png")
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
