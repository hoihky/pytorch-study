# Chapter 11 lab: metrics and error analysis

This lab trains a three-class MLP and a small regressor on synthetic tables, then computes metrics from scratch: confusion matrix, precision/recall/F1, MAE/MSE/RMSE/R^2, a learning curve, and slice-wise errors.

No dataset download is required.

## Run

From the repository root:

```bash
python -m code.ch11_metrics_error_analysis.main
```

CPU is enough. Figures are written to `code/ch11_metrics_error_analysis/outputs/`.

## What the script does

1. Fits a softmax MLP on three Gaussian blobs.
2. Prints a confusion matrix and per-class precision, recall, and F1.
3. Measures accuracy on geometric slices (radius bands, one class, an upper band).
4. Retrains on growing prefixes of the training set to draw a learning curve.
5. Fits a regressor and reports MAE, MSE, RMSE, and R^2.
6. Shows that regression MAE grows on the noisier `|x0|` slices.

## Expected signals

- Overall accuracy can hide a weaker class (blob-C) and a weaker slice near the origin.
- Validation accuracy rises as the training set grows, while train accuracy stays high.
- A single RMSE is incomplete: outer `|x0|` rows carry larger absolute error.

## Files

- `main.py` — runnable lab
- `outputs/` — created on run
