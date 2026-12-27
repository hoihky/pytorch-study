# Chapter 19 lab — Debugging training runs

Companion script for `book/en/19-debugging-training.md`.

The lab trains a healthy three-class MLP, then injects three intentional bugs:

1. Shape mismatch (column labels and a short feature width)
2. NaNs / explosion from an oversized learning rate
3. Dead ReLU units from a large negative first-layer bias

Each demo prints a detection checklist and a repaired rerun.

## Run

From the repository root:

```bash
python -m code.ch19_debugging_training.main
```

CPU is enough. Figures land in `code/ch19_debugging_training/outputs/`.

## What to inspect

- Healthy loss should fall and validation accuracy should rise.
- Shape bugs should raise a readable `ValueError` or `RuntimeError` before a silent wrong train.
- The bad learning rate should produce non-finite loss or exploding gradient norms.
- The dead-ReLU sabotage should push the zero-activation fraction near 1.0 and stall accuracy.
- After each repair, the checklist should flip the failed rows back to `PASS`.
