# PyTorch Study（中文说明）

面向机器学习 / 深度学习初学者的**双语**（英文 + 简体中文）PyTorch 教程仓库与配套电子书。内容从数学直觉与 NumPy，讲到张量、训练流水线，再到 CNN、RNN、LSTM、嵌入、注意力与 Transformer。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 示例实验
python -m code.ch01_math_warmup.main
```

## 学习方法

1. 阅读 [`book/zh/`](book/zh/) 或 [`book/en/`](book/en/) 中的章节。
2. 运行 [`code/`](code/) 下对应实验。
3. 每次只改一个超参数，重新运行，并完成章末练习。

英文总览见：[README.md](README.md)

## 课程大纲（22 章）

| 章 | 中文章节 | 代码目录 |
|----|----------|----------|
| 00 | [前言](book/zh/00-preface.md) | — |
| 01 | [数学热身](book/zh/01-math-warmup.md) | `code/ch01_math_warmup` |
| 02 | [NumPy 基础](book/zh/02-numpy-basics.md) | `code/ch02_numpy` |
| 03 | [PyTorch 张量](book/zh/03-pytorch-tensors.md) | `code/ch03_tensors` |
| 04 | [数据准备](book/zh/04-data-preparation.md) | `code/ch04_data_preparation` |
| 05 | [训练流水线](book/zh/05-ml-pipeline.md) | `code/ch05_ml_pipeline` |
| 06 | [损失与优化器](book/zh/06-loss-and-optimizers.md) | `code/ch06_loss_and_optimizers` |
| 07 | [回归网络](book/zh/07-regression-networks.md) | `code/ch07_regression_networks` |
| 08 | [多元回归网络](book/zh/08-multiple-regression.md) | `code/ch08_multiple_regression` |
| 09 | [深度 MLP](book/zh/09-deep-mlp.md) | `code/ch09_deep_mlp` |
| 10 | [正则化与选择](book/zh/10-regularization-selection.md) | `code/ch10_regularization_selection` |
| 11 | [指标与误差分析](book/zh/11-metrics-error-analysis.md) | `code/ch11_metrics_error_analysis` |
| 12 | [CNN](book/zh/12-cnn.md) | `code/ch12_cnn` |
| 13 | [迁移学习](book/zh/13-transfer-learning.md) | `code/ch13_transfer_learning` |
| 14 | [RNN](book/zh/14-rnn.md) | `code/ch14_rnn` |
| 15 | [LSTM](book/zh/15-lstm.md) | `code/ch15_lstm` |
| 16 | [向量嵌入](book/zh/16-embeddings.md) | `code/ch16_embeddings` |
| 17 | [注意力入门](book/zh/17-attention-primer.md) | `code/ch17_attention_primer` |
| 18 | [Transformer](book/zh/18-transformer.md) | `code/ch18_transformer` |
| 19 | [训练调试](book/zh/19-debugging-training.md) | `code/ch19_debugging_training` |
| 20 | [保存与推理](book/zh/20-save-infer-deploy.md) | `code/ch20_save_infer_deploy` |
| 21 | [综合项目](book/zh/21-capstone.md) | `code/ch21_capstone` |
| 22 | [伦理与局限](book/zh/22-ethics-limitations.md) | `code/ch22_ethics_limitations` |

## 环境要求

- Python 3.10+
- `numpy`、`torch`、`matplotlib`（见 `requirements.txt`）

## 电子书 HTML 站点（MDWeb）

使用与其他 MDWeb 电子书相同的默认主题（侧边栏、搜索、目录、Mermaid）构建静态站点：

```bash
# 需要同级目录中的 ../MDWeb（已编译）
cd ../MDWeb && dotnet build
cd ../pytorch-study
chmod +x ./build-sites.sh
./build-sites.sh
```

然后打开：

- 项目介绍（英文）：[`docs/index.html`](docs/index.html)
- 项目介绍（简体中文）：[`docs/index-chi.html`](docs/index-chi.html)
- 英文电子书：`docs/site-en/index.html`
- 简体中文电子书：`docs/site-chi/index.html`

`build-sites.sh` 会把 `book/en` 与 `book/zh` 暂存到 `.site-src/`，再用 MDWeb 默认主题生成站点。

## 完成状态

- **22 个教学章节**均已提供英文（`book/en/`）与简体中文（`book/zh/`）版本，每章教学正文均超过 500 行。
- 对应可运行实验位于 `code/ch01_*` … `code/ch22_*`。
- 共享工具：`code/common/`（随机种子、设备选择、绘图）。

## 原创说明

本仓库教学文稿与实验源代码均为本项目原创，供个人学习使用。
