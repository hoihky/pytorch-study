# Chapter 22 lab — Ethics and limitations audits

Companion script for `book/en/22-ethics-limitations.md`.

The lab runs four measurement demos:

1. Dataset bias: majority vs minority slice accuracy, with and without a spurious site-code feature
2. Overconfidence: mean predicted confidence versus test accuracy, plus reliability bins
3. Leakage: a copied label column inflates test accuracy until that column disappears at inference
4. Classical baseline: a linear model versus a wide MLP on a tiny, mostly linear table

## Run

From the repository root:

```bash
python -m code.ch22_ethics_limitations.main
```

CPU is enough. Figures land in `code/ch22_ethics_limitations/outputs/`.

## What to inspect

- Overall accuracy can hide a weaker minority slice.
- Mean confidence can sit well above accuracy even when argmax labels look acceptable.
- A leaked feature can produce a near-perfect score that collapses when the leak is missing.
- On tiny linear data, the wide MLP can win on train accuracy and lose on test accuracy.
