# 第 21 章 — 综合小项目

> 配套代码：`code/ch21_capstone/main.py`  
> 在仓库根目录运行：`python -m code.ch21_capstone.main`

前面各章各自隔离了一项技能：张量、数据划分、训练循环、CNN、迁移、循环、嵌入、注意力、调试，以及检查点。真实项目要求这些技能在同一份脚本里一起工作。本综合项目是一项虚构的**木箱检验**任务。每一批货物到达时，带着四个表格传感器值、一张 8×8 灰度印章图，以及一条短湿度轨迹。决策是二分类：把这批货物**保留**，或者送去**返工**。

实验打印八个阶段。它生成 640 批合成货物，把它们划分成训练、验证和测试，只用训练统计量缩放表格特征，拟合线性表格基线，训练一个读取全部三种模态的融合模型，报告测试指标，按湿度切片误差，保存检查点，并草拟单批推理。重点是流水线，而不是竞赛分数。只用表格特征的基线是必需的，因为额外模态必须证明自己配得上复杂度。

## 学习目标

学完本章后，你应当能够：

- 把一个多模态样本描述为表格特征、一张微型图像和一条短序列
- 生成带标签的合成数据集，其风险分数混合若干信号
- 把货物划分成训练、验证和测试，而不让测试行泄漏进缩放
- 只在训练划分上拟合表格均值和标准差
- 构建一个为每批货物返回四个张量的 `Dataset`
- 在同一组加载器上训练线性表格基线和融合检验器
- 为返工类阅读准确率、精确率、召回率、F1 和混淆矩阵
- 按湿度分箱切片测试准确率，并报告两个切片
- 保存包含融合权重和表格缩放器统计量的检查点
- 用 softmax 概率运行单批推理草图

## 动机：一次决策，多种证据

仓库检验员很少只看见一张表。质量、湿度、月台温度和装箱后天数坐在一行里。印章图像可能显示一块类似碰伤的斑点。湿度记录仪可能显示运输途中的一次尖峰。保留还是返工的决策，可以依赖全部三种证据。

表格基线回答一个必要问题：四个传感器值单独能走多远？如果融合模型在留出测试划分上无法胜过该基线，图像编码器和序列编码器就还没有配得上它们的复杂度。

```mermaid
flowchart LR
  tab[4 个表格传感器] --> base[线性基线]
  tab --> fuse[融合检验器]
  img[8x8 印章] --> fuse
  seq[湿度轨迹] --> fuse
  base --> cmp[比较测试指标]
  fuse --> cmp
  cmp --> slice[湿度切片]
  slice --> ckpt[检查点]
```

实验的类别名是 `keep` 和 `rework`。对精确率、召回率和 F1 而言，返工是正类。

## 合成货物

`make_crate_lots` 抽取 640 批货物。对每一批，它采样：

| 信号 | 生成器 | 角色 |
|--------|-----------|------|
| 质量 | 围绕 18 的正态 | 表格特征 0 |
| 湿度 | 围绕 0.42 的正态 | 表格特征 1，也是切片键 |
| 月台温度 | 围绕 16 的正态 | 表格特征 2 |
| 装箱后天数 | 均匀 0.5 到 9 | 表格特征 3 |
| 碰伤 | Beta(2, 5) | 隐藏的图像因子 |
| 湿度尖峰 | 伯努利 0.28 | 隐藏的序列因子 |

湿度轨迹是一条轻微波浪的基线加上噪声。以概率 0.28，某一个内部步会收到大小为 0.18 到 0.32 的尖峰。印章是一个高斯斑点，其半径和强度随碰伤因子增大。

标签是对隐藏风险分数的阈值：

```text
risk = 1.6 * (moisture - 0.40)
     + 1.1 * bruise
     + 0.08 * (days - 4.0)
     + 0.55 * spike
     - 0.03 * (mass - 18.0)
rework if risk > 0.55 else keep
```

湿度、碰伤、天数和尖峰提高风险。更大的质量略微降低风险。月台温度被记录，并且**不**进入风险公式。模型仍可能给它一个很小的权重；生成器并不需要它。

```text
one lot
-------
tabular:  [mass, moisture, dock_temp, days]
image:    1 x 8 x 8 stamp, brighter/larger if bruise is high
sequence: 12 humidity readings, maybe one spike
label:    keep or rework
slice:    moisture_bin = 1 if moisture > 0.48 else 0
```

```mermaid
flowchart TD
  draw[采样传感器、碰伤、尖峰]
  draw --> tab[表格行]
  draw --> img[斑点印章]
  draw --> seq[湿度轨迹]
  draw --> risk[隐藏风险分数]
  risk --> y[保留或返工]
  tab --> moisture[湿度分箱]
```

一次有代表性的生成打印：

```text
=== Stage 1: generate synthetic lots ===
n=640  tabular=(640, 4)  images=(640, 1, 8, 8)  seq=(640, 12, 1)
rework rate=0.486
```

返工率接近一半，因此准确率在没有严重类别不平衡时可以解读。三种模态具有融合模型所期望的形状：秩为 2 的表、稍后秩为 4 的图像批次、秩为 3 的序列。

### 为什么隐藏因子重要

表格基线看见湿度、天数和质量。它**不**直接看见碰伤或尖峰。那些因子只泄漏进图像和序列。如果 CNN 从印章读出碰伤、GRU 从轨迹读出尖峰，融合就可以获胜。这就是实验设计。

## 数据集、划分与仅训练缩放

`CrateLotDataset` 存储四个对齐的张量，并一次返回一批货物：

```python
return self.tabular[idx], self.images[idx], self.sequences[idx], self.labels[idx]
```

`split_indices` 打乱 640 个索引，切出 96 批测试货物、96 批验证货物和 448 批训练货物。

```text
=== Stage 2: split and scale tabular features on train only ===
train=448 val=96 test=96
tabular mean=[17.925, 0.407, 16.028, 4.779]
```

打印出的均值接近生成器中心：质量接近 18，湿度接近 0.42，月台温度接近 16，天数接近 0.5 到 9 的中点。

缩放只使用训练行：

```python
mean, std = fit_tabular_scaler(data["tabular"][train_idx])
tabular_scaled = apply_tabular_scaler(data["tabular"], mean, std)
```

验证表和测试表用训练均值和标准差变换。图像和序列已经大致处在单位尺度上，本实验不对它们做标准化。生产视觉流水线也可能归一化像素；这里的教学点是第 04 章的表格泄漏规则。

```mermaid
flowchart LR
  all[640 批货物] --> split[打乱并切开]
  split --> tr[448 训练]
  split --> va[96 验证]
  split --> te[96 测试]
  tr --> stats[拟合均值与标准差]
  stats --> scale[缩放全部表格行]
  scale --> loaders[三个 DataLoader]
```

训练加载器打乱。验证和测试加载器保持固定顺序。批次大小为 32。

## 表格基线

`TabularBaseline` 是从 4 个特征到 2 个 logits 的单层线性映射：

```python
self.linear = nn.Linear(in_features, n_classes)
```

它的 `forward` 接受未使用的图像和序列参数，这样同一个 `run_epoch` 循环可以调用两个模型：

```python
logits = model(tabular, images, sequences)
```

基线忽略额外模态。这就是表格基线的定义。

一次有代表性的 10 轮基线运行：

```text
=== Stage 3: tabular linear baseline ===
  epoch 01  train_loss=0.6171  val_loss=0.5986  val_acc=0.729
  epoch 02  train_loss=0.5761  val_loss=0.5946  val_acc=0.760
  epoch 05  train_loss=0.5689  val_loss=0.5969  val_acc=0.760
  epoch 10  train_loss=0.5668  val_loss=0.5980  val_acc=0.729
```

验证准确率停在大约 0.73 到 0.76。线性模型学会了风险分数的表格部分，然后进入平台。湿度和天数在表里可见。碰伤和尖峰不可见。

```text
baseline val acc
0.76 |   *     *
0.73 | *         *
     +------------ epoch
      1  2  5   10
```

`baseline_loss.png` 存储训练损失曲线。损失只适度下降，这与在部分隐藏的风险规则上的线性模型相符。

## 融合检验器

`FusionInspector` 有三个编码器和一个头。

**表格分支。** 带 ReLU 的两层线性层把 4 个特征映射成 12 维向量。

**图像分支。** 一个微型 CNN：

```text
Conv 1->6, ReLU, MaxPool 2,
Conv 6->8, ReLU, AdaptiveAvgPool 1x1
```

8×8 印章变成 8 维向量。

**序列分支。** `nn.GRU(input_size=1, hidden_size=10, batch_first=True)` 读取湿度轨迹。最后隐藏状态是 10 维向量。

**头。** 拼接 12 + 8 + 10 = 30 个特征，然后 `Linear 30->16`、ReLU、`Linear 16->2`。

```mermaid
flowchart TB
  tab[表格 4] --> tmlp[MLP 到 12]
  img[图像 1x8x8] --> cnn[微型 CNN 到 8]
  seq[序列 12x1] --> gru[GRU 到 10]
  tmlp --> cat[拼接 30]
  cnn --> cat
  gru --> cat
  cat --> head[MLP 头]
  head --> logits[保留 / 返工]
```

```python
tab_h = self.tab(tabular)
img_h = self.cnn(images).flatten(1)
_, seq_h = self.seq(sequences)
seq_h = seq_h.squeeze(0)
fused = torch.cat([tab_h, img_h, seq_h], dim=1)
return self.head(fused)
```

`nn.GRU` 返回 `(output, h_n)`。实验使用 `h_n`，即最终隐藏状态，并挤压层轴。`batch_first=True` 匹配数据集布局 `(batch, time, 1)`。

自适应平均池化使 CNN 输出宽度与池化后剩下的小空间尺寸无关。展平随后产生 `(batch, 8)`。

一次有代表性的融合运行：

```text
=== Stage 4: fusion model (tabular + tiny image + short sequence) ===
  epoch 01  train_loss=0.6349  val_loss=0.5901  val_acc=0.698
  epoch 02  train_loss=0.5837  val_loss=0.5351  val_acc=0.802
  epoch 07  train_loss=0.4244  val_loss=0.5147  val_acc=0.729
  epoch 12  train_loss=0.2721  val_loss=0.4144  val_acc=0.865
  epoch 14  train_loss=0.2876  val_loss=0.3407  val_acc=0.875
```

融合从接近基线开始，然后拉开差距。到第 14 轮，验证准确率达到 0.875。训练损失比基线损失下降得更多，这是预期的：融合模型能看见碰伤和尖峰证据。

```text
val acc
0.88 |                    fusion *
0.80 |   fusion *
0.73 | baseline plateau
     +--------------------------- epoch
```

`fusion_loss.png` 存储融合训练损失曲线。融合使用学习率为 `0.03` 的 Adam，训练 14 轮。基线使用学习率为 `0.05` 的 Adam，训练 10 轮。那些设置是实验默认值，并不是声称每一个融合模型都需要不同的优化器家族。

## 共享的训练与评估循环

`run_epoch` 是共享的：

1. 设置训练或评估模式
2. 把四个张量移到设备
3. 计算 logits 和交叉熵
4. 如果在训练，反向传播并更新
5. 收集预测和标签

`train_model` 每一轮记录训练损失、验证损失和验证准确率。`predict_loader` 在训练后收集测试预测。

综合项目的设备辅助函数使用 `prefer_cuda=False`，因此代表性数字是 CPU 数字。种子是 7，这与许多更早的实验不同。生成器和划分都依赖该种子。

## 指标：准确率不够

`classification_report` 构建一个 2×2 混淆矩阵，行是真实标签，列是预测，顺序为 `[keep, rework]`。

```text
                 pred keep    pred rework
true keep           TN            FP
true rework         FN            TP
```

精确率、召回率和 F1 以返工为正类：

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

一份有代表性的测试报告：

```text
=== Stage 5: test metrics ===

--- baseline test ---
acc=0.729  precision=0.789  recall=0.625  f1=0.698
confusion matrix rows=true, cols=pred  [keep, rework]
  [40, 8]
  [18, 30]

--- fusion test ---
acc=0.854  precision=1.000  recall=0.708  f1=0.829
confusion matrix rows=true, cols=pred  [keep, rework]
  [48, 0]
  [14, 34]
```

先读基线矩阵。在 48 批真实保留货物中，40 批被保留，8 批被送去返工。在 48 批真实返工货物中，30 批被抓住，18 批被漏掉。召回率 0.625 意味着基线漏掉了相当一部分返工货物。

融合矩阵保留了全部 48 批真实保留货物，并抓住了 48 批返工货物中的 34 批。精确率是 1.000：每一个被预测为返工的货物确实需要返工。召回率是 0.708：仍有 14 批返工货物被漏掉。准确率 0.854 和 F1 0.829 都胜过基线。

```text
fusion errors on this draw
--------------------------
false rework:  0
missed rework: 14
```

剩下的错误是漏掉的返工货物。如果仓库更在意抓住坏木箱、而不是避免额外检验，召回率是要盯住的数字。如果额外检验很贵，精确率更重要。实验两者都打印。

```mermaid
flowchart TD
  pred[测试预测] --> cm[混淆矩阵]
  cm --> acc[准确率]
  cm --> pr[精确率与召回率]
  pr --> f1[F1]
  pred --> sl[湿度切片]
```

## 按湿度的切片分析

总体准确率可以藏住一个较弱的切片。阶段 6 按生成时存储的湿度分箱拆分测试货物：

```text
=== Stage 6: slice error analysis on moisture bins ===
  slice low/medium moisture: n=71 acc=0.845
  slice high moisture: n=25 acc=0.880
```

两个切片都接近总体 0.854。高湿度切片很小，只有 25 批，因此它的准确率噪声更大。这个习惯仍然重要：每一个切片都打印 `n`。五批货物的切片无法支撑强结论。

湿度在这里是公平的切片键，因为它在决策时可用，并且参与风险分数。第 22 章将在一张有偏的表上按组别成员切片，并展示更大的差距。

## 检查点与单批推理

阶段 7 保存：

```python
{
    "state_dict": model.state_dict(),
    "tabular_mean": mean,
    "tabular_std": std,
    "metrics": {k: v for k, v in metrics.items() if k != "cm"},
}
```

混淆矩阵不进入文件，因为它是用于打印的 NumPy 数组。标量指标随权重一起走。表格缩放器也一起走，正如第 20 章所要求的。

阶段 8 在第一个测试索引上草拟单批推理：

```text
=== Stage 8: single-lot inference sketch ===
true=rework  probs={keep:0.063, rework:0.937}
```

模型处于评估模式。三种模态被 unsqueeze 到批次大小 1。Softmax 把 logits 变成概率。在这批货物上，真实标签是返工，模型给返工分配了 0.937。

```mermaid
sequenceDiagram
  participant Main
  participant Data
  participant Base
  participant Fuse
  Main->>Data: 生成、划分、缩放
  Main->>Base: 训练表格基线
  Main->>Fuse: 训练融合检验器
  Main->>Fuse: 测试指标与切片
  Main->>Fuse: 保存检查点
  Main->>Fuse: 给一批测试货物打分
```

### 实验写出的文件

- `baseline_loss.png`
- `fusion_loss.png`
- `fusion_inspector.pt`

## 八个阶段的逐步走读

打开 `code/ch21_capstone/main.py`，对照本节，跟随打印出的阶段横幅。

**阶段 1。** 确认形状 `(640, 4)`、`(640, 1, 8, 8)` 和 `(640, 12, 1)`。确认返工率接近 0.5。

**阶段 2。** 确认 448 / 96 / 96。确认表格均值是在划分之后计算的。

**阶段 3。** 观察基线验证准确率在 0.73 附近进入平台。

**阶段 4。** 观察融合验证准确率爬过基线，在代表性运行上达到 0.875。

**阶段 5。** 比较混淆矩阵。如果图像和序列分支在做有用的工作，融合应当减少错误。

**阶段 6。** 阅读两个湿度切片及其计数。

**阶段 7。** 确认 `fusion_inspector.pt` 存在。

**阶段 8。** 确认单批概率之和为 1，并且在模型有把握时与打印出的真实标签一致。

```text
pipeline checklist
------------------
generate -> split -> scale on train -> baseline -> fusion
        -> test metrics -> slices -> checkpoint -> one-lot score
```

## 一个风险计算示例

取一批虚构货物：

```text
moisture = 0.55
bruise   = 0.60
days     = 8.0
spike    = 1
mass     = 17.0
```

隐藏风险是：

```text
1.6 * (0.55 - 0.40) = 0.240
1.1 * 0.60          = 0.660
0.08 * (8.0 - 4.0)  = 0.320
0.55 * 1            = 0.550
-0.03 * (17.0 - 18) = 0.030
risk                = 1.800
```

`1.800 > 0.55`，因此标签是返工。表格基线看见湿度、天数和质量。它看不见碰伤或尖峰。那两项贡献了风险中的 `0.660 + 0.550 = 1.210`。这块缺失的量，就是融合能胜过仅表格模型的原因。

也手算一个保留例子。低湿度、小碰伤、少天数、无尖峰，以及普通质量，应当把风险推到 `0.55` 以下。如果你的手算与 `make_crate_lots` 不一致，缺陷在生成器或阈值。

```text
tabular-visible terms: moisture, days, mass
hidden terms:          bruise -> image, spike -> sequence
```

## 融合过程中的张量形状

对 32 批货物的一个批次：

| 张量 | 形状 |
|--------|-------|
| 表格 | `(32, 4)` |
| 图像 | `(32, 1, 8, 8)` |
| 序列 | `(32, 12, 1)` |
| 标签 | `(32,)` |
| 表格 MLP 输出 | `(32, 12)` |
| 展平后的 CNN 输出 | `(32, 8)` |
| 挤压前的 GRU `h_n` | `(1, 32, 10)` |
| 挤压后的 GRU 向量 | `(32, 10)` |
| 拼接后的融合 | `(32, 30)` |
| logits | `(32, 2)` |

```mermaid
flowchart LR
  t["表格 (B,4)"] --> t12["(B,12)"]
  i["图像 (B,1,8,8)"] --> i8["(B,8)"]
  s["序列 (B,12,1)"] --> s10["(B,10)"]
  t12 --> c["(B,30)"]
  i8 --> c
  s10 --> c
  c --> y["logits 形状 (B,2)"]
```

如果拼接失败，打印那六个编码器形状。常见缺陷是 GRU 隐藏状态仍带有前导层轴，或者图像批次丢失了通道轴。

## 阅读代表性混淆矩阵

基线测试矩阵：

```text
true keep    ->  40 keep,  8 rework
true rework  ->  18 keep, 30 rework
```

十八批漏掉的返工货物是基线的主要代价。融合的矩阵：

```text
true keep    ->  48 keep,  0 rework
true rework  ->  14 keep, 34 rework
```

在这次抽样上，融合消除了误报返工，并多抓住了四批真实返工货物。仍有十四批返工货物被漏掉。如果仓库漏掉返工的代价很高，下一次实验是对 `P(rework)` 设阈值，而不是更大的 CNN。降低决策阈值可以提高召回率并降低精确率。实验的 argmax 规则是 softmax 排序之后 logits 相等时的默认阈值。

```text
argmax decision: predict rework if P(rework) >= P(keep)
```

在你自己的分析中，对错误行打印两个概率。`P(rework)=0.49` 的漏掉返工是一次接近的失误。`P(rework)=0.05` 的漏掉返工是一次有把握的错误，也是更好的调试目标。

## 你可以辩护的设计选择

**合成数据。** 生成器完全可见。你可以指出碰伤和尖峰是表所缺少的隐藏因子。

**微型图像和短序列。** CPU 训练很快结束。CNN 和 GRU 仍然必须编码空间和时间模式。

**线性基线。** 弱基线会让融合显得更好看。在有信息量的表格特征上的线性模型，是公平的第一对手。

**共享循环。** 基线和融合看见相同的批次和相同的损失。比较保持配对。

**正类 = 返工。** 精确率和召回率随后回答仓库问题：我们标记的货物中，有多少需要返工；需要返工的货物中，我们抓住了多少？

## 值得改动的超参数

| 名称 | 实验取值 | 你应当观察到什么 |
|------|-----------|-------------------------|
| `EPOCHS` | 14 | 更少的融合轮次可能在后期跃升之前停止 |
| `LR` | 0.03 | 大得多的速率可能使融合不稳定 |
| `BATCH_SIZE` | 32 | 主要改变训练噪声 |
| 尖峰概率 | 0.28 | 更稀有的尖峰使序列分支更不有用 |
| 碰伤影响 | 风险分数中的 1.1 | 更弱的碰伤使图像分支更不有用 |
| 种子 | 7 | 划分和生成器改变；重新阅读全部指标 |
| 湿度阈值 | 0.48 | 切片大小改变 |

改一个名称，预测融合是否仍胜过基线，然后运行。

## 常见错误与调试提示

**用完整数据集缩放表格特征。**  
只在训练索引上拟合均值和标准差。

**让基线意外看见图像。**  
基线前向必须忽略图像和序列张量。

**在不同划分上比较基线和融合。**  
实验构建一组加载器并复用它们。

**只报告融合准确率。**  
始终在同一测试划分上打印基线。

**阅读精确率却不点名正类。**  
这里正类是返工。

**切片却不打印 `n`。**  
五批货物上的高准确率是弱结果。

**忘记对 GRU 隐藏状态做 `squeeze(0)`。**  
对单层 GRU，`h_n` 的形状是 `(1, batch, 10)`。拼接需要 `(batch, 10)`。

**喂入没有通道轴的图像。**  
CNN 期望 `(batch, 1, 8, 8)`。

**保存权重却不保存表格缩放器。**  
单批推理必须用训练统计量缩放。

**在训练模式下运行阶段 8。**  
草图调用 `fusion.eval()`。

**把月台温度当作已知的返工原因。**  
生成器在风险分数中并不使用它。

**从第 1 轮就宣布融合无用。**  
代表性融合运行从验证准确率 0.698 开始，后来达到 0.875。

一份简短的调试清单：

```text
1. print modality shapes and the rework rate
2. confirm train/val/test sizes and train-only scaler stats
3. train the tabular baseline and record test F1
4. train fusion and require a paired test comparison
5. print confusion matrices, not only accuracy
6. print slice n and accuracy, then save scaler plus weights
```

## 练习

1. **手算风险。** 虚构一批货物：湿度 0.55、碰伤 0.6、天数 8、尖峰为真、质量 17。计算隐藏风险和标签。

2. **形状日志。** 对批次大小 32，写出表格、图像、序列、每个编码器输出、拼接向量和 logits 的形状。

3. **缩放器泄漏。** 在全部 640 行上拟合表格缩放器并重新训练融合。把测试准确率与诚实运行比较。解释泄漏。

4. **只看湿度的基线。** 只在湿度列上训练线性模型。它能多接近四特征基线？

5. **去掉 CNN。** 把图像分支置零，或用零替换图像。融合是否仍胜过基线？

6. **去掉 GRU。** 用零替换序列并重新训练融合。你去掉了哪一个隐藏因子？

7. **聚焦召回率。** 从融合混淆矩阵计算漏掉返工的数量。提出一个对 `P(rework)` 的阈值改动，它可能提高召回率。

8. **按尖峰切片。** 在生成器中存储尖峰标志，并按有尖峰与无尖峰切片融合测试准确率。

9. **重新加载检查点。** 写一份短脚本，加载 `fusion_inspector.pt`，重建 `FusionInspector`，并给一批测试货物打分。

10. **轮次预算。** 在第 7 轮停止融合并报告测试指标。你会不会得出融合几乎没有胜过基线的结论？

## 小结

综合项目把本书的流水线接到一个木箱检验项目里。每批货物带着表格传感器、一张 8×8 印章和一条湿度轨迹。隐藏风险分数使用湿度、碰伤、天数、尖峰和质量。月台温度被记录，生成器并不使用它。

线性表格基线达到测试准确率 0.729 和返工召回率 0.625。融合检验器带有表格 MLP、微型 CNN 和 GRU，在代表性运行上达到测试准确率 0.854、精确率 1.000 和召回率 0.708。湿度切片保持接近总体准确率。检查点存储了融合权重、表格缩放器统计量和标量指标。单批草图返回带名称的概率。

实用习惯是：保留基线，只在训练行上缩放，在同一划分上比较模型，阅读混淆矩阵，带计数切片，并把预处理与权重一起保存。

## 第 22 章预告：伦理与局限

胜过基线的融合模型，仍然可能不适合上线。第 22 章把评估变成审计。你将在有偏的表上测量切片差距，把预测置信度与经验命中率比较，观察泄漏的标签列如何产生虚假的完美分数，并看到在微型、大体线性的任务上，线性基线胜过宽 MLP。

记住综合项目的指标。准确率、F1 和湿度切片是负责任报告的起点。第 22 章加上校准、泄漏测试，以及这条规则：当切片或缺失特征检查失败时，总体分数不够。
