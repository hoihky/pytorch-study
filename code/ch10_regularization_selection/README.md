# Chapter 10 lab: regularization and model selection

This lab shows how a high-capacity MLP can memorize a tiny two-moons training set, then compares early stopping, weight decay, a smaller network, and a small hyperparameter grid.

All data are generated in the script. No dataset download is required.

## Run

From the repository root:

```bash
python -m code.ch10_regularization_selection.main
```

CPU is enough. The script writes plots under `code/ch10_regularization_selection/outputs/`.

## What the script does

1. Builds a noisy two-moons classification set with a small training split.
2. Trains a wide MLP with no regularization and records train vs validation curves.
3. Retrains the same architecture with early stopping on validation loss.
4. Retrains with Adam weight decay.
5. Trains a tiny MLP as a capacity baseline.
6. Searches a 3 x 3 grid of learning rate and weight decay, selecting by validation loss.

## Expected signals

- Training loss on the wide MLP falls toward zero while validation loss later rises.
- Early stopping restores a checkpoint near the validation-loss minimum.
- Weight decay narrows the train/validation gap.
- Several grid points can share similar validation accuracy; validation loss breaks ties.

## Files

- `main.py` — runnable lab
- `outputs/` — created on run (loss curves, accuracy curves, search heatmap)
