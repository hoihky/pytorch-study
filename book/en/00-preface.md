# Preface and Study Guide

Welcome to **PyTorch Study**, an original bilingual tutorial repository and companion ebook for developers who are new to machine learning (ML) and deep learning (DL). This project teaches PyTorch by building understanding step by step—from mathematical intuition and NumPy, through tensors and training pipelines, to CNNs, RNNs, LSTMs, embeddings, attention, and Transformers.

All prose and source code in this repository are written specifically for this project.

## Who This Book Is For

- Software developers who know basic Python
- Learners who want a clear path from arrays to modern neural architectures
- Readers who prefer runnable scripts paired with long-form explanations

You do **not** need prior ML experience. You should be comfortable with variables, functions, loops, and installing packages with `pip`.

## What You Will Build

Across 22 teaching chapters you will:

1. Refresh the math that shows up in every training loop
2. Master NumPy array thinking
3. Learn PyTorch tensors and autograd
4. Prepare data without leaking future information
5. Assemble a complete train / validation / test pipeline
6. Understand losses and optimizers deeply
7. Build regression networks and deeper MLPs
8. Regularize models and analyze errors
9. Implement CNNs, transfer learning, RNNs, LSTMs, embeddings, attention, and Transformers
10. Debug training, save models, run inference, complete a capstone, and reflect on limitations

## How the Repository Is Organized

```text
pytorch-study/
├── book/en/          # English ebook chapters
├── book/zh/          # Simplified Chinese ebook chapters
├── code/             # Runnable labs per chapter
│   └── common/       # Shared seed, device, plotting helpers
├── exercises/        # Space for your own solutions
├── requirements.txt
└── README.md
```

Each teaching chapter has:

- A long-form Markdown explanation (English and Chinese)
- A matching folder under `code/chXX_*`
- Diagrams (Mermaid and ASCII) inside the chapter text

## Recommended Study Method

```mermaid
flowchart LR
  read[Read chapter concepts] --> run[Run companion script]
  run --> modify[Change one hyperparameter]
  modify --> predict[Predict what will change]
  predict --> verify[Verify by re-running]
  verify --> exercises[Do chapter exercises]
```

1. Read the English or Chinese chapter (or both).
2. Run the companion script from the repository root.
3. Change one setting at a time and re-run.
4. Complete the exercises before moving on.

## Environment Setup

```bash
cd pytorch-study
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run a lab:

```bash
python -m code.ch01_math_warmup.main
```

CPU is enough for every Phase 1 lab. Later vision chapters remain runnable on CPU with small synthetic data.

## Chapter Map

| Ch | Topic |
|----|-------|
| 01 | Math warm-up for ML |
| 02 | NumPy basics |
| 03 | PyTorch tensors |
| 04 | Data preparation |
| 05 | ML training and test pipeline |
| 06 | Loss functions and optimizers |
| 07 | Regression neural networks |
| 08 | Multiple regression networks |
| 09 | Basic deep MLP networks |
| 10 | Regularization and model selection |
| 11 | Metrics and error analysis |
| 12 | CNN |
| 13 | Transfer learning |
| 14 | RNN |
| 15 | LSTM |
| 16 | Vector embeddings |
| 17 | Attention primer |
| 18 | Transformer |
| 19 | Debugging training runs |
| 20 | Save, inference, deployment notes |
| 21 | Capstone mini project |
| 22 | Ethics and limitations |

## Bilingual Glossary (EN / 简体中文)

| English | 简体中文 |
|---------|----------|
| tensor | 张量 |
| batch | 批次 |
| epoch | 轮次 / 训练轮 |
| learning rate | 学习率 |
| loss function | 损失函数 |
| optimizer | 优化器 |
| gradient | 梯度 |
| backpropagation | 反向传播 |
| overfitting | 过拟合 |
| underfitting | 欠拟合 |
| activation | 激活函数 |
| embedding | 嵌入 / 向量嵌入 |
| attention | 注意力 |
| convolution | 卷积 |
| pooling | 池化 |
| feature | 特征 |
| label | 标签 |
| training set | 训练集 |
| validation set | 验证集 |
| test set | 测试集 |
| checkpoint | 检查点 |
| inference | 推理 |
| regularization | 正则化 |
| weight decay | 权重衰减 |
| dropout | Dropout（随机失活） |
| batch normalization | 批归一化 |
| transfer learning | 迁移学习 |
| fine-tuning | 微调 |

## Conventions Used in Code

- Python 3.10+
- Explicit device selection: CUDA when available, otherwise CPU
- Fixed random seeds via `code.common.set_seed`
- Named hyperparameters (no unexplained magic numbers)
- Clear stage logging: shapes, losses, and final metrics

## A Note on Originality

Examples, toy datasets, variable names, diagrams, and explanations are authored for this repository. They are designed for teaching clarity, not for copying external tutorials.

## Next Step

Begin with [Chapter 01 — Math Warm-up for Machine Learning](01-math-warmup.md).
