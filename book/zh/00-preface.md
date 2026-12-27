# 前言与学习指南

欢迎阅读 **PyTorch Study**——面向机器学习（ML）与深度学习（DL）初学者的双语教程仓库与配套电子书。本项目从数学直觉与 NumPy 出发，经张量与训练流水线，逐步讲到 CNN、RNN、LSTM、向量嵌入、注意力机制与 Transformer。

本仓库中的讲解文字与源代码均为本项目原创撰写。

## 适合谁读

- 具备基础 Python 能力的软件开发者
- 希望从数组思维一路走到现代神经网络结构的学习者
- 喜欢“长文讲解 + 可运行脚本”学习方式的读者

你**不需要**已有机器学习经验，但应熟悉变量、函数、循环，并能用 `pip` 安装依赖。

## 你将学到什么

在 22 个教学章节中，你将：

1. 复习训练循环中反复出现的数学概念
2. 掌握 NumPy 的数组思维方式
3. 学会 PyTorch 张量与自动求导
4. 在不泄漏未来信息的前提下准备数据
5. 搭建完整的训练 / 验证 / 测试流水线
6. 深入理解损失函数与优化器
7. 构建回归网络与更深的 MLP
8. 做正则化与误差分析
9. 实现 CNN、迁移学习、RNN、LSTM、嵌入、注意力与 Transformer
10. 调试训练、保存模型、做推理、完成综合项目，并思考局限与伦理

## 仓库结构

```text
pytorch-study/
├── book/en/          # 英文电子书章节
├── book/zh/          # 简体中文电子书章节
├── code/             # 各章可运行实验
│   └── common/       # 共享的随机种子、设备与绘图工具
├── exercises/        # 供你存放自己的练习解答
├── requirements.txt
└── README.md
```

每一章通常包含：

- 长文 Markdown 讲解（英文与中文）
- `code/chXX_*` 下的配套代码
- 文中的 Mermaid / ASCII 图示

## 推荐学习方法

```mermaid
flowchart LR
  read[阅读章节概念] --> run[运行配套脚本]
  run --> modify[只改一个超参数]
  modify --> predict[预测会发生什么]
  predict --> verify[重新运行验证]
  verify --> exercises[完成章末练习]
```

1. 阅读英文或中文章节（也可对照阅读）。
2. 在仓库根目录运行配套脚本。
3. 每次只改一个设置并重新运行。
4. 完成练习后再进入下一章。

## 环境配置

```bash
cd pytorch-study
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

运行实验：

```bash
python -m code.ch01_math_warmup.main
```

Phase 1 全部实验在 CPU 上即可完成。后续视觉章节也会用小型合成数据保证 CPU 可跑。

## 章节一览

| 章 | 主题 |
|----|------|
| 01 | 机器学习数学热身 |
| 02 | NumPy 基础 |
| 03 | PyTorch 张量基础 |
| 04 | 数据准备与特征工程 |
| 05 | 机器学习训练与测试流水线 |
| 06 | 损失函数与优化器 |
| 07 | 回归神经网络 |
| 08 | 多元 / 多输出回归网络 |
| 09 | 基础深度 MLP 网络 |
| 10 | 正则化与模型选择 |
| 11 | 评估指标与误差分析 |
| 12 | CNN |
| 13 | 迁移学习 |
| 14 | RNN |
| 15 | LSTM |
| 16 | 向量嵌入网络 |
| 17 | 注意力入门 |
| 18 | Transformer |
| 19 | 训练过程调试 |
| 20 | 保存、推理与轻量部署 |
| 21 | 综合小项目 |
| 22 | 伦理与局限 |

## 双语术语表（EN / 简体中文）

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

## 代码约定

- Python 3.10+
- 明确选择设备：有 CUDA 用 CUDA，否则用 CPU
- 通过 `code.common.set_seed` 固定随机种子
- 超参数全部命名，避免无说明的魔法数字
- 清晰的阶段日志：形状、损失与最终指标

## 关于原创性

示例、玩具数据集、变量命名、图示与讲解均为本仓库原创，服务于教学清晰度，而非转载外部教程。

## 下一步

请开始阅读 [第 01 章 — 机器学习数学热身](01-math-warmup.md)。
