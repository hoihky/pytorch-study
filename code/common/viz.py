"""Lightweight plotting helpers for chapter demos."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_curve(
    values: Sequence[float],
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Plot a single 1-D curve (e.g., training loss)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.asarray(values), linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)


def plot_scatter_with_line(
    x: np.ndarray,
    y: np.ndarray,
    x_line: np.ndarray,
    y_line: np.ndarray,
    title: str,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Scatter observations and overlay a fitted line."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, y, alpha=0.6, label="data")
    ax.plot(x_line, y_line, color="crimson", linewidth=2, label="fit")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)


def plot_contour_path(
    xs: Iterable[float],
    ys: Iterable[float],
    title: str,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Plot an optimization trajectory in 2-D parameter space."""
    xs = list(xs)
    ys = list(ys)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.5)
    ax.scatter([xs[0]], [ys[0]], color="green", s=60, zorder=3, label="start")
    ax.scatter([xs[-1]], [ys[-1]], color="red", s=60, zorder=3, label="end")
    ax.set_title(title)
    ax.set_xlabel("w0")
    ax.set_ylabel("w1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
