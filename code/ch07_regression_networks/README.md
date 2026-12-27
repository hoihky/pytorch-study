# ch07_regression_networks

Single-output regression lab: linear model vs shallow MLP, MSE vs MAE, and
feature scaling on a synthetic greenhouse stem-length task. SGD on raw versus
standardized features shows why scale matters.

## Run

```bash
# from repository root
python -m code.ch07_regression_networks.main
```

The script seeds RNGs, selects CUDA when available, trains four variants, and
writes figures under `code/ch07_regression_networks/outputs/`.

## What to inspect

- Raw vs scaled feature ranges
- Validation MSE / MAE / RMSE for each variant
- Predicted-vs-true scatter plots
- Whether the shallow MLP beats the linear model on the curved term
