"""Chapter 04 lab: data preparation — splits, scaling, leakage, imbalance, Dataset transforms."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.seed import set_seed
from code.common.viz import plot_curve, plot_scatter_with_line


FEATURE_NAMES = ("soil_moisture", "canopy_temp_c", "leaf_count", "irrigation_hours")
N_SAMPLES = 480
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
BATCH_SIZE = 32
JITTER_STD = 0.04


def make_orchard_table(
    n: int = N_SAMPLES,
    minority_rate: float = 0.12,
    seasonal_shift: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic orchard table with mixed feature scales.

    When seasonal_shift is True, later rows are warmer and slightly higher
    quality, which makes a chronological split sensitive to scaler leakage.

    Returns
    -------
    features : (n, 4) float64
    quality : (n,) continuous harvest-quality score
    ready : (n,) binary harvest-ready label with class imbalance
    """
    soil = np.random.uniform(0.15, 0.85, size=n)
    temp = np.random.uniform(16.0, 38.0, size=n)
    leaves = np.random.uniform(20.0, 180.0, size=n)
    water = np.random.uniform(0.0, 7.5, size=n)
    if seasonal_shift:
        season = np.linspace(0.0, 1.0, n)
        temp = temp + 10.0 * season
        water = water + 1.2 * season
    features = np.stack([soil, temp, leaves, water], axis=1)

    quality = (
        18.0 * soil
        + 0.35 * (28.0 - np.abs(temp - 26.0))
        + 0.04 * leaves
        + 0.55 * water
        + np.random.normal(0.0, 1.2, size=n)
    )
    if seasonal_shift:
        quality = quality + 2.0 * np.linspace(0.0, 1.0, n)

    # Minority class: trees that are both moist and moderately warm.
    score = 1.6 * soil + 0.08 * (26.0 - np.abs(temp - 25.0)) + 0.01 * leaves
    threshold = np.quantile(score, 1.0 - minority_rate)
    ready = (score >= threshold).astype(np.int64)
    return features.astype(np.float64), quality.astype(np.float64), ready


def split_indices(
    n: int,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle once, then cut contiguous train / val / test index blocks."""
    order = np.random.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]
    return train_idx, val_idx, test_idx


def stratified_split_indices(
    labels: np.ndarray,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep class rates similar in train, val, and test."""
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        cls_idx = cls_idx[np.random.permutation(cls_idx.shape[0])]
        n_cls = cls_idx.shape[0]
        n_train = max(1, int(round(train_frac * n_cls)))
        n_val = max(1, int(round(val_frac * n_cls)))
        if n_train + n_val >= n_cls:
            n_val = max(1, n_cls - n_train - 1)
        train_parts.append(cls_idx[:n_train])
        val_parts.append(cls_idx[n_train : n_train + n_val])
        test_parts.append(cls_idx[n_train + n_val :])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    test_idx = np.concatenate(test_parts)
    return (
        train_idx[np.random.permutation(train_idx.shape[0])],
        val_idx[np.random.permutation(val_idx.shape[0])],
        test_idx[np.random.permutation(test_idx.shape[0])],
    )


def fit_standardizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-feature mean and std on the training rows only."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def ridge_fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Closed-form ridge regression with a bias column."""
    n, d = x.shape
    xb = np.concatenate([x, np.ones((n, 1))], axis=1)
    gram = xb.T @ xb + l2 * np.eye(d + 1)
    return np.linalg.solve(gram, xb.T @ y)


def ridge_predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    return xb @ weights


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def class_counts(labels: np.ndarray) -> dict[int, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def majority_baseline_metrics(y_true: np.ndarray, majority_label: int = 0) -> dict[str, float]:
    pred = np.full_like(y_true, fill_value=majority_label)
    acc = float(np.mean(pred == y_true))
    minority = y_true == 1
    recall_pos = float(np.mean(pred[minority] == 1)) if np.any(minority) else 0.0
    return {"accuracy": acc, "minority_recall": recall_pos}


def oversample_minority(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate minority rows until both classes have the same count."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if pos.size == 0 or neg.size == 0:
        return x, y
    if pos.size < neg.size:
        extra = np.random.choice(pos, size=neg.size - pos.size, replace=True)
        idx = np.concatenate([np.arange(y.shape[0]), extra])
    else:
        extra = np.random.choice(neg, size=pos.size - neg.size, replace=True)
        idx = np.concatenate([np.arange(y.shape[0]), extra])
    idx = idx[np.random.permutation(idx.shape[0])]
    return x[idx], y[idx]


def fit_linear_classifier(x: np.ndarray, y: np.ndarray, steps: int = 250, lr: float = 0.2) -> np.ndarray:
    """Tiny logistic regression trained with gradient descent."""
    n, d = x.shape
    xb = np.concatenate([x, np.ones((n, 1))], axis=1)
    w = np.zeros(d + 1, dtype=np.float64)
    y_f = y.astype(np.float64)
    for _ in range(steps):
        logits = xb @ w
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        grad = xb.T @ (probs - y_f) / n
        w -= lr * grad
    return w


def predict_linear_classifier(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    logits = xb @ w
    return (logits >= 0.0).astype(np.int64)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    acc = float(np.mean(y_true == y_pred))
    minority = y_true == 1
    recall_pos = float(np.mean(y_pred[minority] == 1)) if np.any(minority) else 0.0
    precision_den = np.sum(y_pred == 1)
    precision_pos = float(np.sum((y_pred == 1) & (y_true == 1)) / precision_den) if precision_den else 0.0
    return {
        "accuracy": acc,
        "minority_recall": recall_pos,
        "minority_precision": precision_pos,
    }


class StandardizeTransform:
    """Per-sample transform that applies training-set mean and std."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class JitterTransform:
    """Add small Gaussian noise. Use only on training rows."""

    def __init__(self, std: float = JITTER_STD) -> None:
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


class ComposeTransforms:
    def __init__(self, *transforms) -> None:
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for transform in self.transforms:
            x = transform(x)
        return x


class OrchardDataset(Dataset):
    """Map-style dataset wrapping orchard feature rows and quality targets."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        transform=None,
    ) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index]
        y = self.targets[index]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def describe_split(name: str, x: np.ndarray, y: np.ndarray) -> None:
    print(
        f"  {name:5s}  n={x.shape[0]:3d}  "
        f"feature_mean={np.array2string(x.mean(axis=0), precision=2, floatmode='fixed')}  "
        f"target_mean={y.mean():.3f}"
    )


def run_split_and_scale_demo(
    features: np.ndarray,
    quality: np.ndarray,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    print("--- 1. Shuffle split and train-only scaling ---")
    train_idx, val_idx, test_idx = split_indices(features.shape[0])
    x_train, y_train = features[train_idx], quality[train_idx]
    x_val, y_val = features[val_idx], quality[val_idx]
    x_test, y_test = features[test_idx], quality[test_idx]

    print("Raw feature ranges on the training split:")
    for j, name in enumerate(FEATURE_NAMES):
        print(
            f"  {name:18s}  min={x_train[:, j].min():7.2f}  "
            f"max={x_train[:, j].max():7.2f}  mean={x_train[:, j].mean():7.2f}"
        )

    mean, std = fit_standardizer(x_train)
    x_train_s = apply_standardizer(x_train, mean, std)
    x_val_s = apply_standardizer(x_val, mean, std)
    x_test_s = apply_standardizer(x_test, mean, std)

    print("\nSplit summary after train-only standardization:")
    describe_split("train", x_train_s, y_train)
    describe_split("val", x_val_s, y_val)
    describe_split("test", x_test_s, y_test)
    print(f"train mean after scaling ~ {x_train_s.mean(axis=0)}")
    print(f"train std  after scaling ~ {x_train_s.std(axis=0)}")

    plot_curve(
        x_train[:, 2],
        title="Raw leaf_count values (train order after shuffle)",
        xlabel="train row",
        ylabel="leaf_count",
        save_path=out_dir / "raw_leaf_count.png",
    )
    plot_curve(
        x_train_s[:, 2],
        title="Standardized leaf_count (train-only mean/std)",
        xlabel="train row",
        ylabel="z-score",
        save_path=out_dir / "scaled_leaf_count.png",
    )
    return x_train, y_train, x_val, y_val, x_test, y_test, mean, std


def chronological_split(
    n: int,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep table order: early rows train, later rows validate and test."""
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    idx = np.arange(n)
    return idx[:n_train], idx[n_train : n_train + n_val], idx[n_train + n_val :]


def run_leakage_demo() -> None:
    print("\n--- 2. Leakage demo: fit scaler on all rows vs train only ---")
    features, quality, _ = make_orchard_table(seasonal_shift=True)
    train_idx, _, test_idx = chronological_split(features.shape[0])
    x_train, y_train = features[train_idx], quality[train_idx]
    x_test, y_test = features[test_idx], quality[test_idx]
    print(
        f"Chronological split with seasonal drift: "
        f"train temp mean={x_train[:, 1].mean():.2f}  "
        f"test temp mean={x_test[:, 1].mean():.2f}"
    )

    honest_mean, honest_std = fit_standardizer(x_train)
    leak_mean, leak_std = fit_standardizer(features)

    print("Train-only mean:", np.array2string(honest_mean, precision=3, floatmode="fixed"))
    print("All-row   mean:", np.array2string(leak_mean, precision=3, floatmode="fixed"))
    print("Mean absolute gap:", float(np.mean(np.abs(honest_mean - leak_mean))))
    print(
        f"Honest scaled test canopy_temp mean={apply_standardizer(x_test, honest_mean, honest_std)[:, 1].mean():.3f}"
    )
    print(
        f"Leaky  scaled test canopy_temp mean={apply_standardizer(x_test, leak_mean, leak_std)[:, 1].mean():.3f}"
    )

    x_train_h = apply_standardizer(x_train, honest_mean, honest_std)
    x_test_h = apply_standardizer(x_test, honest_mean, honest_std)
    x_train_l = apply_standardizer(x_train, leak_mean, leak_std)
    x_test_l = apply_standardizer(x_test, leak_mean, leak_std)

    w_honest = ridge_fit(x_train_h, y_train)
    w_leak = ridge_fit(x_train_l, y_train)
    honest_test_mse = mse(y_test, ridge_predict(x_test_h, w_honest))
    leak_test_mse = mse(y_test, ridge_predict(x_test_l, w_leak))
    print(f"Honest test MSE (scaler fit on train): {honest_test_mse:.6f}")
    print(f"Leaky  test MSE (scaler fit on all):   {leak_test_mse:.6f}")
    print(
        "The two test scores differ because the leaky scaler peeked at "
        "later-season rows that should have stayed unseen."
    )

    # Target leakage: a column that is a noisy copy of the label.
    leak_col_train = y_train + np.random.normal(0.0, 0.15, size=y_train.shape[0])
    leak_col_test = y_test + np.random.normal(0.0, 0.15, size=y_test.shape[0])
    x_train_cheat = np.concatenate([x_train_h, leak_col_train[:, None]], axis=1)
    x_test_cheat = np.concatenate([x_test_h, leak_col_test[:, None]], axis=1)
    w_cheat = ridge_fit(x_train_cheat, y_train)
    cheat_mse = mse(y_test, ridge_predict(x_test_cheat, w_cheat))
    print(f"Target-leak test MSE (noisy label column included): {cheat_mse:.4f}")
    print("That drop is not model skill. The extra column already contains the answer.")


def run_imbalance_demo(features: np.ndarray, ready: np.ndarray, out_dir: Path) -> None:
    print("\n--- 3. Class imbalance and stratified splits ---")
    print("Full-table class counts:", class_counts(ready))
    train_idx, val_idx, test_idx = stratified_split_indices(ready)
    x_train, y_train = features[train_idx], ready[train_idx]
    x_val, y_val = features[val_idx], ready[val_idx]
    x_test, y_test = features[test_idx], ready[test_idx]
    print("Train counts:", class_counts(y_train))
    print("Val   counts:", class_counts(y_val))
    print("Test  counts:", class_counts(y_test))

    mean, std = fit_standardizer(x_train)
    x_train_s = apply_standardizer(x_train, mean, std)
    x_val_s = apply_standardizer(x_val, mean, std)
    x_test_s = apply_standardizer(x_test, mean, std)

    majority = majority_baseline_metrics(y_test, majority_label=0)
    print(
        f"Majority baseline on test: accuracy={majority['accuracy']:.3f}  "
        f"minority_recall={majority['minority_recall']:.3f}"
    )

    w_raw = fit_linear_classifier(x_train_s, y_train)
    raw_metrics = binary_metrics(y_test, predict_linear_classifier(x_test_s, w_raw))
    print(
        f"Logistic on raw train mix: accuracy={raw_metrics['accuracy']:.3f}  "
        f"minority_recall={raw_metrics['minority_recall']:.3f}  "
        f"minority_precision={raw_metrics['minority_precision']:.3f}"
    )

    x_bal, y_bal = oversample_minority(x_train_s, y_train)
    print("After minority oversampling, train counts:", class_counts(y_bal))
    w_bal = fit_linear_classifier(x_bal, y_bal)
    bal_metrics = binary_metrics(y_test, predict_linear_classifier(x_test_s, w_bal))
    print(
        f"Logistic after oversampling: accuracy={bal_metrics['accuracy']:.3f}  "
        f"minority_recall={bal_metrics['minority_recall']:.3f}  "
        f"minority_precision={bal_metrics['minority_precision']:.3f}"
    )
    val_metrics = binary_metrics(y_val, predict_linear_classifier(x_val_s, w_bal))
    print(
        f"Validation check after oversampling: accuracy={val_metrics['accuracy']:.3f}  "
        f"minority_recall={val_metrics['minority_recall']:.3f}"
    )

    # Plot class rates as a short bar-like curve of cumulative positives.
    plot_curve(
        np.cumsum(ready) / np.arange(1, ready.shape[0] + 1),
        title="Running minority rate in table order",
        xlabel="row",
        ylabel="fraction of class 1",
        save_path=out_dir / "imbalance_running_rate.png",
    )


def run_dataset_demo(
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    x_val_raw: np.ndarray,
    y_val: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_dir: Path,
) -> None:
    print("\n--- 4. Dataset, transforms, and DataLoader ---")
    scale = StandardizeTransform(mean, std)
    identity_ds = OrchardDataset(x_train_raw, y_train, transform=scale)
    jitter_ds = OrchardDataset(
        x_train_raw,
        y_train,
        transform=ComposeTransforms(scale, JitterTransform(std=JITTER_STD)),
    )
    val_ds = OrchardDataset(x_val_raw, y_val, transform=scale)

    train_loader = DataLoader(jitter_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    x0, y0 = identity_ds[0]
    x0_jit, _ = jitter_ds[0]
    print(f"Single train row shape={tuple(x0.shape)}  target={float(y0):.3f}")
    print(f"Same row after jitter: delta_norm={float(torch.norm(x0_jit - x0)):.4f}")

    batch_x, batch_y = next(iter(train_loader))
    print(f"Train batch features={tuple(batch_x.shape)}  targets={tuple(batch_y.shape)}")
    print(f"Train loader batches per epoch: {len(train_loader)}")
    print(f"Val   loader batches per epoch: {len(val_loader)}")

    batch_means = []
    for xb, _ in train_loader:
        batch_means.append(float(xb.mean()))
    plot_curve(
        batch_means,
        title="Mean feature value per training batch (with jitter)",
        xlabel="batch index",
        ylabel="batch mean",
        save_path=out_dir / "batch_feature_means.png",
    )

    # Show that a 1-D slice of quality still tracks soil moisture after prep.
    soil = apply_standardizer(x_train_raw, mean, std)[:, 0]
    order = np.argsort(soil)
    plot_scatter_with_line(
        soil,
        y_train,
        soil[order],
        y_train[order],
        title="Train quality vs standardized soil moisture",
        save_path=out_dir / "quality_vs_soil.png",
    )


def main() -> None:
    set_seed(42)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 04: Data Preparation Lab ===")
    features, quality, ready = make_orchard_table()
    print(f"Synthetic orchard table: n={features.shape[0]}  features={features.shape[1]}")
    print(f"Quality range: [{quality.min():.2f}, {quality.max():.2f}]")

    x_train_raw, y_train, x_val_raw, y_val, x_test_raw, y_test, mean, std = run_split_and_scale_demo(
        features, quality, out_dir
    )
    run_leakage_demo()
    run_imbalance_demo(features, ready, out_dir)
    run_dataset_demo(x_train_raw, y_train, x_val_raw, y_val, mean, std, out_dir)

    print(f"\nHeld-out test rows reserved for later chapters: {x_test_raw.shape[0]}")
    print(f"Test quality mean (untouched labels): {y_test.mean():.3f}")
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
