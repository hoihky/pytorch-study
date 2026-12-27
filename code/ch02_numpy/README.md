# ch02_numpy

NumPy lab for Chapter 02: array metadata, indexing, broadcasting, vectorization, and a manual linear-regression mini project.

## What the script does

1. Builds small arrays and prints `shape`, `ndim`, `dtype`, and `size`.
2. Demonstrates slicing, boolean masks, and view-versus-copy behavior.
3. Centers a matrix by broadcasting a column-mean vector.
4. Times a Python nested loop against `X.mean(axis=0)`.
5. Shows matmul, reshape, and reductions.
6. Fits a two-feature linear model with vectorized gradient descent and saves plots.

Shared helpers: `code.common.seed.set_seed` and `code.common.viz` plot functions.

## Run (EN)

```bash
# from repository root
python -m code.ch02_numpy.main
```

If `python` is not on your PATH, use `python3` instead:

```bash
python3 -m code.ch02_numpy.main
```

Expected artifacts:

- `code/ch02_numpy/outputs/regression_loss.png`
- `code/ch02_numpy/outputs/pred_vs_actual.png`
- `code/ch02_numpy/outputs/weight_path.png`

The console prints array shapes, intermediate MSE values, recovered weights, and a least-squares sanity check.

## Files

| File | Role |
|------|------|
| `main.py` | Runnable lab entry point |
| `data.py` | Synthetic feature matrix and bias-column helper |
| `outputs/` | Plots written by the lab |

## 运行（中文）

```bash
# 在仓库根目录执行
python -m code.ch02_numpy.main
```
