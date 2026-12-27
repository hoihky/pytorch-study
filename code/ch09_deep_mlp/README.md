# ch09_deep_mlp

Deeper MLP lab on a synthetic lantern-and-halo classification task. Compares a
linear baseline with deep networks, then sweeps activations, initialization,
BatchNorm, and Dropout. Decision-surface plots show the learned regions.

## Run

```bash
# from repository root
python -m code.ch09_deep_mlp.main
```

The script trains several small models on CPU or CUDA and writes figures under
`code/ch09_deep_mlp/outputs/`.

## What to inspect

- Linear vs deep validation accuracy
- Activation and initialization comparisons
- Hidden-activation standard deviation before training
- Decision surfaces: straight cut vs curved halo boundary
