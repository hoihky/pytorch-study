# Chapter 13 lab: in-lab transfer learning

This lab trains a tiny CNN backbone on a source shape task, saves those weights locally, then compares three target-task recipes: train from scratch, freeze the backbone and train a new head, and unfreeze for fine-tuning. No pretrained checkpoint is downloaded from the internet.

## Run

From the repository root:

```bash
python -m code.ch13_transfer_learning.main
```

CPU is enough. Figures and `pretrained_backbone.pt` are written to `code/ch13_transfer_learning/outputs/`.

## What the script does

1. Trains a source classifier on bars, crosses, and blobs.
2. Saves the convolutional backbone as an in-lab "pretrained" checkpoint.
3. Builds a small target set of diagonals, rings, and checkerboards (12 labeled images per class).
4. Trains a randomly initialized network from scratch.
5. Loads the backbone, freezes it, and trains only the new head.
6. Loads the backbone again and fine-tunes with a smaller learning rate on the trunk.

## Expected signals

- The frozen head starts from useful edge-like features and reaches high validation accuracy in the first epochs.
- Scratch training begins near chance and needs more epochs on the same tiny labeled set.
- Fine-tuning keeps the pretrained start and allows the trunk to adapt.
- Final accuracy can saturate on this toy task; compare early validation accuracy and epochs needed to reach 90%.

## Files

- `main.py` — runnable lab
- `outputs/` — source/target grids, comparison curves, local backbone checkpoint
