# ch03_tensors

Companion lab for **Chapter 03 — PyTorch Tensors**.

The script creates tensors, inspects device and dtype, converts to and from NumPy, runs autograd demos (including gradient accumulation and an in-place pitfall), then fits a linear model with **manual SGD**. It does not use `nn.Module` or `torch.optim`.

## What it prints and saves

- Tensor shapes, dtypes, and devices
- Autograd values for a tiny scalar graph
- Training loss and parameter estimates
- Plots under `code/ch03_tensors/outputs/`:
  - `sgd_loss.png`
  - `linear_fit.png`
  - `sgd_path.png`

## Run (EN)

```bash
# from repository root
python -m code.ch03_tensors.main
```

CPU is enough. If CUDA is available, `get_device()` selects it; the training tensors are moved with `.to(device)`.

## 运行（中文）

```bash
# 在仓库根目录执行
python -m code.ch03_tensors.main
```
