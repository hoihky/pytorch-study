# ch08_multiple_regression

Multi-input, multi-output regression lab on synthetic harbor-ferry logs.
Compares an independent linear bank, a shared trunk with one multi-output
head, and a shared trunk with separate heads.

## Run

```bash
# from repository root
python -m code.ch08_multiple_regression.main
```

The script scales inputs and targets with training statistics, trains three
architectures, and writes figures under `code/ch08_multiple_regression/outputs/`.

## What to inspect

- Tensor shapes: `X` has 4 columns, `Y` has 3 columns
- Per-target MAE / RMSE in original units
- Parameter counts for each architecture
- Predicted-vs-true panels for the shared models
