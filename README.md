# PyTorch Study

Original bilingual (English + Simplified Chinese) tutorial repository and companion ebook for learning PyTorch from beginner ML/DL foundations through modern network architectures.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Example lab
python -m code.ch01_math_warmup.main
```

## How to study

1. Read a chapter in [`book/en/`](book/en/) or [`book/zh/`](book/zh/).
2. Run the matching lab under [`code/`](code/).
3. Change one hyperparameter, re-run, and complete the chapter exercises.

Chinese overview: [README.zh-CN.md](README.zh-CN.md)

## Curriculum (22 chapters)

| Ch | English chapter | Code lab |
|----|-----------------|----------|
| 00 | [Preface](book/en/00-preface.md) | — |
| 01 | [Math warm-up](book/en/01-math-warmup.md) | `code/ch01_math_warmup` |
| 02 | [NumPy basics](book/en/02-numpy-basics.md) | `code/ch02_numpy` |
| 03 | [PyTorch tensors](book/en/03-pytorch-tensors.md) | `code/ch03_tensors` |
| 04 | [Data preparation](book/en/04-data-preparation.md) | `code/ch04_data_preparation` |
| 05 | [ML pipeline](book/en/05-ml-pipeline.md) | `code/ch05_ml_pipeline` |
| 06 | [Loss & optimizers](book/en/06-loss-and-optimizers.md) | `code/ch06_loss_and_optimizers` |
| 07 | [Regression networks](book/en/07-regression-networks.md) | `code/ch07_regression_networks` |
| 08 | [Multiple regression](book/en/08-multiple-regression.md) | `code/ch08_multiple_regression` |
| 09 | [Deep MLP](book/en/09-deep-mlp.md) | `code/ch09_deep_mlp` |
| 10 | [Regularization](book/en/10-regularization-selection.md) | `code/ch10_regularization_selection` |
| 11 | [Metrics & errors](book/en/11-metrics-error-analysis.md) | `code/ch11_metrics_error_analysis` |
| 12 | [CNN](book/en/12-cnn.md) | `code/ch12_cnn` |
| 13 | [Transfer learning](book/en/13-transfer-learning.md) | `code/ch13_transfer_learning` |
| 14 | [RNN](book/en/14-rnn.md) | `code/ch14_rnn` |
| 15 | [LSTM](book/en/15-lstm.md) | `code/ch15_lstm` |
| 16 | [Embeddings](book/en/16-embeddings.md) | `code/ch16_embeddings` |
| 17 | [Attention primer](book/en/17-attention-primer.md) | `code/ch17_attention_primer` |
| 18 | [Transformer](book/en/18-transformer.md) | `code/ch18_transformer` |
| 19 | [Debugging training](book/en/19-debugging-training.md) | `code/ch19_debugging_training` |
| 20 | [Save & inference](book/en/20-save-infer-deploy.md) | `code/ch20_save_infer_deploy` |
| 21 | [Capstone](book/en/21-capstone.md) | `code/ch21_capstone` |
| 22 | [Ethics & limits](book/en/22-ethics-limitations.md) | `code/ch22_ethics_limitations` |

## Requirements

- Python 3.10+
- `numpy`, `torch`, `matplotlib` (see `requirements.txt`)

## Ebook HTML sites (MDWeb)

Build static sites in the same style as other MDWeb ebooks (sidebar, search, TOC, Mermaid):

```bash
# Requires sibling checkout: ../MDWeb (built)
cd ../MDWeb && dotnet build
cd ../pytorch-study
chmod +x ./build-sites.sh
./build-sites.sh
```

Then open:

- Project intro (English): [`docs/index.html`](docs/index.html)
- Project intro (简体中文): [`docs/index-chi.html`](docs/index-chi.html)
- English ebook: `docs/site-en/index.html`
- Simplified Chinese ebook: `docs/site-chi/index.html`

`build-sites.sh` stages `book/en` and `book/zh` into `.site-src/`, then runs MDWeb with the default theme.

## Delivery status

- All **22 teaching chapters** are available in English (`book/en/`) and Simplified Chinese (`book/zh/`), each with 500+ lines of teaching content.
- Matching runnable labs live under `code/ch01_*` … `code/ch22_*`.
- Shared helpers: `code/common/` (`set_seed`, device selection, plotting).

## License / originality

Teaching prose and lab source code are written for this project for personal learning use.
