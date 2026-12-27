"""Chapter 03 lab: tensors, devices, autograd, and manual SGD."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line


def demo_creation() -> None:
    """Show common ways to allocate tensors and inspect their metadata."""
    print("=== 1. Tensor creation ===")
    from_list = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    zeros = torch.zeros(2, 3)
    ones = torch.ones(2, 3)
    sequence = torch.arange(0, 6, dtype=torch.float32).reshape(2, 3)
    grid = torch.linspace(-1.0, 1.0, steps=5)
    noise = torch.randn(2, 3)

    print(f"from_list shape={tuple(from_list.shape)} dtype={from_list.dtype}")
    print(from_list)
    print(f"zeros={tuple(zeros.shape)} ones={tuple(ones.shape)}")
    print(f"arange reshaped:\n{sequence}")
    print(f"linspace={grid.tolist()}")
    print(f"randn sample shape={tuple(noise.shape)}")


def demo_device_and_dtype(device: torch.device) -> None:
    """Move tensors across devices and cast numeric dtypes."""
    print("\n=== 2. Device and dtype ===")
    cpu_tensor = torch.tensor([1.25, -0.5, 3.0], dtype=torch.float32)
    print(f"created on {cpu_tensor.device}, dtype={cpu_tensor.dtype}")

    moved = cpu_tensor.to(device)
    print(f"after .to({device}): device={moved.device}, dtype={moved.dtype}")

    as_float64 = cpu_tensor.to(dtype=torch.float64)
    as_int = torch.tensor([1, 0, 1], dtype=torch.int64)
    print(f"float64 dtype={as_float64.dtype}, values={as_float64.tolist()}")
    print(f"int64 mask dtype={as_int.dtype}, values={as_int.tolist()}")

    # Integer tensors cannot track gradients; keep trainable values in floating point.
    print(f"float32 requires_grad allowed later; int64 is for indices/masks")


def demo_indexing() -> None:
    """Slice rows, columns, and boolean masks the same way as NumPy."""
    print("\n=== 3. Indexing and slicing ===")
    table = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    print(f"table shape={tuple(table.shape)}")
    print(table)
    print(f"row 1 -> {table[1].tolist()}")
    print(f"column 2 -> {table[:, 2].tolist()}")
    print(f"top-left 2x2 ->\n{table[:2, :2]}")
    mask = table > 6
    print(f"values > 6 -> {table[mask].tolist()}")


def demo_broadcasting() -> None:
    """Compare a broadcasted add in PyTorch with the same NumPy expression."""
    print("\n=== 4. Broadcasting (PyTorch vs NumPy) ===")
    column = torch.tensor([[10.0], [20.0], [30.0]])  # shape (3, 1)
    row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])  # shape (1, 4)
    torch_sum = column + row
    numpy_sum = column.numpy() + row.numpy()
    print(f"column {tuple(column.shape)} + row {tuple(row.shape)} -> {tuple(torch_sum.shape)}")
    print(torch_sum)
    print(f"matches NumPy: {np.allclose(torch_sum.numpy(), numpy_sum)}")


def demo_numpy_interop() -> None:
    """Show shared-memory conversion and an explicit copy."""
    print("\n=== 5. NumPy interoperability ===")
    array = np.array([0.5, 1.5, 2.5], dtype=np.float32)
    shared = torch.from_numpy(array)
    copied = torch.tensor(array)
    print(f"array -> shared tensor {shared.tolist()}")

    array[0] = 9.0
    print(f"after NumPy write, shared={shared.tolist()} copied={copied.tolist()}")

    back = shared.numpy()
    shared[1] = 7.0
    print(f"after tensor write, NumPy view={back.tolist()}")

    restored = shared.detach().clone().numpy()
    print(f"independent clone={restored.tolist()}")


def demo_autograd() -> None:
    """Differentiate a tiny scalar graph and inspect leaf metadata."""
    print("\n=== 6. Autograd: requires_grad and backward ===")
    # y = (w * x + b)^2 with x fixed. Hand derivatives:
    # dy/dw = 2*(w*x+b)*x , dy/db = 2*(w*x+b)
    x = torch.tensor(2.0)
    w = torch.tensor(1.5, requires_grad=True)
    b = torch.tensor(-0.5, requires_grad=True)

    hidden = w * x + b
    y = hidden ** 2
    y.backward()

    print(f"x={x.item():.1f} (constant), w={w.item():.1f}, b={b.item():.1f}")
    print(f"hidden={hidden.item():.4f}, y={y.item():.4f}")
    print(f"w.is_leaf={w.is_leaf}, hidden.is_leaf={hidden.is_leaf}, y.is_leaf={y.is_leaf}")
    print(f"w.grad={w.grad.item():.4f}, b.grad={b.grad.item():.4f}")
    print(f"hidden.grad_fn={type(hidden.grad_fn).__name__}, y.grad_fn={type(y.grad_fn).__name__}")
    print("non-leaf .grad stays empty unless retain_grad() is requested")


def demo_grad_accumulation() -> None:
    """Show that .grad buffers add up until they are cleared."""
    print("\n=== 7. Gradient accumulation ===")
    w = torch.tensor(2.0, requires_grad=True)

    first = (w ** 2)
    first.backward()
    print(f"after first backward, w.grad={w.grad.item():.4f}  # d(w^2)/dw = 4")

    second = (3.0 * w)
    second.backward()
    print(f"after second backward without zeroing, w.grad={w.grad.item():.4f}  # 4+3=7")

    w.grad.zero_()
    third = (w ** 2)
    third.backward()
    print(f"after zero_ and a fresh backward, w.grad={w.grad.item():.4f}")


def demo_inplace_pitfall() -> None:
    """Catch the runtime error raised by an unsafe in-place write."""
    print("\n=== 8. In-place pitfall ===")
    w = torch.tensor(1.5, requires_grad=True)
    hidden = w * 2.0
    y = hidden ** 2
    try:
        hidden.add_(1.0)  # overwrites a buffer that y.backward() still needs
        y.backward()
        print("unexpected: in-place add did not fail")
    except RuntimeError as err:
        print("caught expected in-place error:")
        print(f"  {err}")

    # Safe pattern: out-of-place arithmetic, then backward.
    w2 = torch.tensor(1.5, requires_grad=True)
    hidden2 = w2 * 2.0
    safe = (hidden2 + 1.0) ** 2
    safe.backward()
    print(f"safe out-of-place path: w2.grad={w2.grad.item():.4f}")


def make_heater_readings(
    n: int = 90,
    true_w: float = 1.75,
    true_b: float = -0.60,
    noise_std: float = 0.28,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic lab-bench data: sensor reading vs heater voltage."""
    voltage = torch.linspace(-2.0, 2.0, n)
    noise = noise_std * torch.randn(n)
    reading = true_w * voltage + true_b + noise
    return voltage, reading


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error as a scalar tensor that still tracks the graph."""
    residual = pred - target
    return torch.mean(residual ** 2)


def train_linear_manual_sgd(
    voltage: torch.Tensor,
    reading: torch.Tensor,
    learning_rate: float = 0.08,
    steps: int = 160,
) -> tuple[torch.Tensor, torch.Tensor, list[float], list[float], list[float]]:
    """Fit reading ≈ w * voltage + b with hand-written SGD (no nn, no optim)."""
    weight = torch.tensor(0.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    losses: list[float] = []
    weight_hist: list[float] = []
    bias_hist: list[float] = []

    print("\n=== 9. Manual SGD linear model ===")
    print(f"voltage shape={tuple(voltage.shape)}, reading shape={tuple(reading.shape)}")
    print(f"start weight={weight.item():.4f}, bias={bias.item():.4f}")

    for step in range(steps):
        pred = weight * voltage + bias
        loss = mse_loss(pred, reading)
        loss.backward()

        with torch.no_grad():
            weight -= learning_rate * weight.grad
            bias -= learning_rate * bias.grad
            weight.grad.zero_()
            bias.grad.zero_()

        losses.append(float(loss.item()))
        weight_hist.append(float(weight.item()))
        bias_hist.append(float(bias.item()))

        if step in {0, 1, 9, 39, steps - 1}:
            print(
                f"step {step:3d}  loss={losses[-1]:.4f}  "
                f"w={weight.item():.4f}  b={bias.item():.4f}  "
                f"pred_shape={tuple(pred.shape)}"
            )

    return weight.detach(), bias.detach(), losses, weight_hist, bias_hist


def main() -> None:
    set_seed(42)
    device = get_device()
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Chapter 03: PyTorch Tensors Lab ===")
    print(f"selected device: {device}")

    demo_creation()
    demo_device_and_dtype(device)
    demo_indexing()
    demo_broadcasting()
    demo_numpy_interop()
    demo_autograd()
    demo_grad_accumulation()
    demo_inplace_pitfall()

    voltage, reading = make_heater_readings()
    # Keep the training tensors on the selected device; this lab stays tiny on CPU.
    voltage = voltage.to(device)
    reading = reading.to(device)
    weight, bias, losses, w_hist, b_hist = train_linear_manual_sgd(voltage, reading)

    print("\n--- Fit summary ---")
    print(f"estimated w={weight.item():.4f}, b={bias.item():.4f} (true ~ 1.75, -0.60)")
    print(f"final MSE={losses[-1]:.4f}")

    voltage_cpu = voltage.detach().cpu().numpy()
    reading_cpu = reading.detach().cpu().numpy()
    x_line = np.linspace(float(voltage_cpu.min()), float(voltage_cpu.max()), 100)
    y_line = weight.cpu().item() * x_line + bias.cpu().item()

    plot_curve(
        losses,
        title="Manual SGD: MSE vs step",
        xlabel="step",
        ylabel="MSE",
        save_path=out_dir / "sgd_loss.png",
    )
    plot_scatter_with_line(
        voltage_cpu,
        reading_cpu,
        x_line,
        y_line,
        title="Heater voltage vs sensor reading",
        save_path=out_dir / "linear_fit.png",
    )
    plot_contour_path(
        w_hist,
        b_hist,
        title="Manual SGD path in (w, b) space",
        save_path=out_dir / "sgd_path.png",
    )
    print(f"\nFigures written to {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
