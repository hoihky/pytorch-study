# Chapter 21 lab — Capstone mini project

Companion script for `book/en/21-capstone.md`.

The lab is a fictional crate-inspection project. Each lot has:

- four tabular sensor readings
- an 8×8 grayscale stamp image
- a 12-step humidity trace

The label is `keep` or `rework`. Stages are printed in order: generate, split/scale, tabular baseline, fusion model, test metrics, moisture-slice errors, checkpoint, and one-lot inference.

## Run

From the repository root:

```bash
python -m code.ch21_capstone.main
```

CPU is enough. Plots and `fusion_inspector.pt` land in `code/ch21_capstone/outputs/`.

## What to inspect

- Tabular scaling uses train statistics only.
- The linear baseline sees tabular features alone; the fusion net also sees the stamp and the humidity trace.
- Test accuracy, precision, recall, F1, and a confusion matrix are printed for both models.
- High-moisture and lower-moisture slices can disagree even when overall accuracy looks fine.
