# ch05_ml_pipeline

Companion lab for Chapter 05. Trains a small `nn.Module` classifier on synthetic greenhouse readings with:

- train / validation / test loaders
- epoch logging of train loss, validation loss, and validation accuracy
- a best-validation checkpoint sketch
- restored-model evaluation on the held-out test split

Figures and `best_climate_mlp.pt` are written to `code/ch05_ml_pipeline/outputs/`.

## Run (EN)

```bash
# from repository root
python -m code.ch05_ml_pipeline.main
```

## 运行（中文）

```bash
# 在仓库根目录执行
python -m code.ch05_ml_pipeline.main
```
