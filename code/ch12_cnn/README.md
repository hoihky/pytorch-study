# Chapter 12 lab: CNN from scratch on synthetic shapes

This lab draws tiny 16x16 grayscale images of bars, crosses, and squares, then trains a two-block CNN. A linear classifier on flattened pixels is included as a baseline. `torchvision` is not required, and nothing is downloaded.

## Run

From the repository root:

```bash
python -m code.ch12_cnn.main
```

CPU is enough. Figures are written to `code/ch12_cnn/outputs/`.

## What the script does

1. Prints convolution / pooling output-size arithmetic for the 16x16 pipeline.
2. Generates four shape classes with jitter and pixel noise.
3. Shows ASCII previews of one training image per class.
4. Trains a linear baseline on flattened pixels.
5. Trains `TinyCNN` (two conv-pool blocks plus a small MLP head).
6. Reports test accuracy overall and per class, and saves first-layer filters.

## Expected signals

- Spatial maps shrink from 16x16 to 8x8 to 4x4 after the two pooling stages.
- The CNN uses local filters and usually beats or matches the linear baseline with a clearer spatial inductive bias.
- A few noisy squares or crosses can still be confused; the script prints one miss as ASCII.

## Files

- `main.py` — runnable lab
- `outputs/` — sample grids, loss/accuracy curves, first-layer filters
