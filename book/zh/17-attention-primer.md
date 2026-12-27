# 第 17 章 — 注意力入门

> 配套代码：`code/ch17_attention_primer/main.py`  
> 在仓库根目录运行：`python -m code.ch17_attention_primer.main`

## 学习目标

学完本章后，你应当能够：

- 把软注意力解释为带有学到的或计算出的权重的加权平均
- 计算对齐分数、对它们缩放，并用 softmax 把它们变成一个分布
- 在检索图景中区分查询、键和值
- 用矩阵乘法实现单头缩放点积注意力
- 训练一个小型 QKV 检索器，从匹配的记忆槽复制值
- 从实验中阅读注意力权重与对齐准确率
- 看清这种查找如何成为第 18 章 Transformer 块的核心

## 如何学习本章

```mermaid
flowchart LR
  bottleneck[RNN 记忆瓶颈] --> soft[软注意力权重]
  soft --> scores[对齐分数]
  scores --> qkv[查询、键、值]
  qkv --> run[运行第 17 章实验]
  run --> heat[阅读注意力热力图]
  heat --> exercises[完成练习]
```

在训练任何东西之前，先用计算器或一小段 Python 做完第 4 节的数值演示。实验的第一段打印就是同一套算术。

---

## 1. 动机：固定隐藏状态是一根窄管子

RNN 或 LSTM 读取一个序列，并把它压缩成宽度为 H 的隐藏向量。对短记忆任务，这种压缩可以成功。对长源句、字幕编码器，或带有许多槽的记忆库，一个向量会变成瓶颈。

```text
x_1, x_2, ..., x_T  -->  RNN  -->  h_T  -->  decoder
                              ^
                              |
                     all past must fit here
```

注意力提供另一种接口。保留一组向量，每个源位置或记忆槽一个。当模型需要信息时，它构造一个**查询**，把该查询与每一个**键**比较，并混合对应的**值**。

```text
memory slots:   (k_1, v_1), (k_2, v_2), (k_3, v_3), (k_4, v_4)
query:          q  matches  k_3
weights:        small, small, large, small
output:         mostly v_3
```

```mermaid
flowchart TD
  q[查询] --> cmp[与每一个键比较]
  k1[键 1] --> cmp
  k2[键 2] --> cmp
  k3[键 3] --> cmp
  cmp --> w[Softmax 权重]
  v1[值 1] --> mix[加权求和]
  v2[值 2] --> mix
  v3[值 3] --> mix
  w --> mix
  mix --> ctx[上下文向量]
```

这种混合是**软**的。每个槽都可以贡献一点。软权重可微，因此梯度下降可以训练这种比较。硬选择（挑出单个最佳槽）更容易描述、更难训练，因为 argmax 几乎处处梯度为零。

本章停留在一个查询、一个头。第 18 章把许多查询、许多头和位置编码叠成一个 Transformer 编码器。

---

## 2. 软注意力的一个方程

给定查询向量 q 以及源状态列表 s_1 ... s_S：

```text
score_j     = align(q, s_j)
weight_j    = softmax(score)_j
context     = sum_j weight_j * s_j
```

如果源状态同时扮演键角色和值角色，这就是对编码器输出的经典加性或点积注意力。QKV 形式把这些角色拆开：

```text
key_j   = K_proj(source_j)
value_j = V_proj(source_j)
query   = Q_proj(cue)
```

然后，同样的三行在投影后的向量上运行。

```text
        keys                 values
     k1 k2 k3 k4          v1 v2 v3 v4
      \ |  | /              \ |  | /
       scores vs q           weighted by softmax
            |                      |
         softmax weights ----------+
                                   |
                                context
```

需要记住的性质：

- 权重非负
- 权重之和为 1
- 上下文与一个值向量宽度相同
- 尖锐的分布复制一个值；平坦的分布对许多值取平均

---

## 3. 对齐分数

对齐分数回答：这个查询与这个键匹配得有多好？

### 3.1 点积

```text
score(q, k) = q · k
```

如果两个向量都做了长度归一化，点积就等于第 16 章的余弦相似度。未归一化的点积也会随向量长度增大，这可能让 softmax 饱和。

### 3.2 缩放点积

Transformer 惯例除以键宽度 D 的平方根：

```text
score(q, k) = (q · k) / sqrt(D)
```

如果 q 和 k 的坐标大致独立、方差为 1，原始点积的方差大约是 D。除以 `sqrt(D)` 把方差拉回 1 附近，使 softmax 停在敏感区间。

```text
D=4,   sqrt(D)=2
raw scores:     [0.92, 0.24, -0.47]
scaled scores:  [0.46, 0.12, -0.235]
```

实验的数值演示使用 D=3，因此它除以 `sqrt(3)`。

### 3.3 加性对齐

更早的 seq2seq 模型使用一个小型 MLP：

```text
score(q, k) = v^T tanh(W_q q + W_k k)
```

当 q 和 k 宽度不同时，加性分数可以工作得很好。缩放点积主导现代 Transformer 代码，因为它们能映射到快速矩阵乘法。本章教授缩放点积，并提到加性分数，好让更早的图仍然可读。

```mermaid
flowchart LR
  q[查询] --> dot[点积]
  k[键] --> dot
  dot --> scale[除以 sqrt D]
  scale --> soft[在键上做 Softmax]
```

---

## 4. 手算数值演示

实验从一个固定查询、三个键和三个二维值开始：

```text
query = [1.0, 0.2, -0.1]

keys:
  k1 = [ 0.9, 0.1, 0.0]
  k2 = [ 0.1, 0.8, 0.2]
  k3 = [-0.4, 0.0, 0.7]

values:
  v1 = [1.0, 0.0]
  v2 = [0.0, 1.0]
  v3 = [0.5, 0.5]
```

与查询的原始点积：

```text
q·k1 = 1.0*0.9 + 0.2*0.1 + (-0.1)*0.0 = 0.92
q·k2 = 1.0*0.1 + 0.2*0.8 + (-0.1)*0.2 = 0.24
q·k3 = 1.0*(-0.4) + 0.2*0.0 + (-0.1)*0.7 = -0.47
```

按 `sqrt(3) ≈ 1.732` 缩放：

```text
scaled ≈ [0.531, 0.139, -0.271]
```

Softmax（先做通常的减最大值以保持稳定）：

```text
weights ≈ [0.471, 0.318, 0.211]
sum     = 1.000
```

上下文：

```text
context = 0.471*v1 + 0.318*v2 + 0.211*v3
        ≈ [0.576, 0.424]
```

```text
weight
  0.47 |  *
  0.32 |      *
  0.21 |          *
       +----------------
         k1   k2   k3
```

查询偏向 k1，因此上下文偏向 v1 = `[1, 0]`，同时仍有可观质量落在 v2 和 v3 上。除非匹配分数占压倒优势，软注意力很少产生纯粹的独热。

自己重算 softmax：

```text
exp(0.531) ≈ 1.701
exp(0.139) ≈ 1.149
exp(-0.271) ≈ 0.763
sum ≈ 3.613
weights ≈ [0.471, 0.318, 0.211]
```

实验打印同样的四舍五入数字。如果你的手算值在第三位小数漂移，检查你是否在 softmax 之前做了缩放。

---

## 5. Softmax 作为可微查找

硬字典查找返回一个值。软注意力返回一种混合。这种混合有用，原因有二：

1. 梯度流入分数，因此模型可以学会“匹配”意味着什么。
2. 当提示有噪声时，部分匹配仍可贡献。

```mermaid
flowchart TD
  scores[对齐分数] --> stable[减去最大值]
  stable --> exp[取指数]
  exp --> norm[除以总和]
  norm --> w[权重]
  w --> mix[混合各个值]
```

温度是分数上可选的额外除数。更高的温度使权重变平。更低的温度使它们变尖。实验在 `sqrt(D)` 缩放之后使用温度 1。

掩码是 softmax 的另一位常见同伴。在 softmax 之前把禁止位置设成很大的负分数，它们的权重就会变成约 0。第 18 章的填充掩码和因果掩码正是这个技巧。第 17 章的记忆库没有填充，因此每个槽都可见。

---

## 6. 查询、键和值

这三个名称来自信息检索：

| 角色 | 日常类比 | 实验中的张量 |
|------|-------------------|-------------------|
| 查询 | 搜索短语 | 投影到注意力宽度的提示 |
| 键 | 每条记录上的索引卡 | 每个记忆键的投影 |
| 值 | 记录正文 | 每个记忆值的投影 |

图书馆检索不会先把短语与书的全文比较。它把短语与目录键比较，然后返回匹配的书。QKV 注意力就是用向量实现的这种模式。

```text
cue  --Q_proj--> q
keys --K_proj--> K
vals --V_proj--> V

weights = softmax(q K^T / sqrt(D))
context = weights V
pred    = out_proj(context)
```

为什么还要投影？原始提示和原始键可能已经生活在有用的空间里，数值演示就是如此。学到的投影让模型选择比较空间和值空间。在自注意力中，同一批词元向量通过三个映射产生 Q、K 和 V。第 18 章使用那种自注意力形式。

```mermaid
flowchart LR
  cue[提示] --> Q[Q 投影]
  keys[键] --> K[K 投影]
  vals[值] --> V[V 投影]
  Q --> attn[缩放点积注意力]
  K --> attn
  V --> attn
  attn --> out[输出投影]
```

实验对 Q、K 和 V 使用无偏置线性映射，注意力宽度 8，键宽度 4，值宽度 3。

---

## 7. 单头检索任务

每个训练样本构造四个记忆槽。

- 键是随机的 4 维向量，并做 L2 归一化。
- 槽 s 存储基于宽度 3 独热的值模式，再向下一个坐标溢出 0.25。
- 目标槽均匀抽取。
- 提示是该槽键的一份拷贝。
- 目标是该槽的值。

```text
slot 0 key:  random unit vector    value: [1.00, 0.25, 0.00]
slot 1 key:  random unit vector    value: [0.00, 1.00, 0.25]
slot 2 key:  random unit vector    value: [0.25, 0.00, 1.00]
slot 3 key:  random unit vector    value: [1.00, 0.25, 0.00]
cue = key of the chosen slot
target = value of the chosen slot
```

模型从不接收槽索引。它必须把提示与键比较，把注意力放在匹配槽上，并重建该值。

```mermaid
flowchart TD
  gen[采样四个键] --> pick[挑选目标槽]
  pick --> cue[提示 = 匹配的键]
  pick --> tgt[目标 = 匹配的值]
  cue --> model[单头检索器]
  keys[全部键] --> model
  vals[全部值] --> model
  model --> mse[与目标的 MSE]
  model --> acc[权重 argmax 与真实槽比较]
```

两项指标重要：

- 预测值与目标值之间的 **MSE**
- **对齐准确率**：`argmax(weights)` 是否等于真实槽

一次有代表性的 CPU 运行：

```text
epoch 01  test_mse ≈ 0.111  align_acc ≈ 0.977
epoch 05  test_mse ≈ 0.012  align_acc ≈ 1.000
epoch 30  test_mse ≈ 0.004  align_acc ≈ 1.000
```

训练之后，打印出的权重在真实槽上几乎呈独热，预测值与目标模式匹配。

```text
ex0: true_slot=1  weights=[0.0, 1.0, 0.0, 0.0]
ex1: true_slot=3  weights=[0.0, 0.0, 0.0, 1.0]
```

图像 `outputs/attention_heatmap.png` 显示 12 行测试样本。成功的热力图是：每一行在真实槽上有一个亮格，其余格子是暗的。

```text
example \ slot   0    1    2    3
0                .    #    .    .
1                .    .    .    #
2                #    .    .    .
```

---

## 8. 单头注意力的矩阵形式

对一行查询和 S 个键：

```text
Q: (1, D)
K: (S, D)
V: (S, D_v)

scores  = Q K^T / sqrt(D)     # (1, S)
weights = softmax(scores)     # (1, S)
context = weights V           # (1, D_v)
```

实验用批次维写出这一点：

```python
def scaled_dot_product_attention(query, key, value):
    d = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / (d ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    context = torch.matmul(weights, value)
    return context, weights
```

检索器中的形状：

```text
cue:     (B, key_dim)
keys:    (B, S, key_dim)
values:  (B, S, value_dim)
q:       (B, 1, attn_dim)
k:       (B, S, attn_dim)
v:       (B, S, attn_dim)
weights: (B, S)
pred:    (B, value_dim)
```

把这些形状打印一次。注意力故障通常是 `K^T` 乘法里轴被对调。

```text
Q (B, 1, D)  x  K^T (B, D, S)  -> scores (B, 1, S)
weights (B, 1, S)  x  V (B, S, D) -> context (B, 1, D)
```

---

## 9. 自注意力与交叉注意力

本章的检索器是一种**交叉注意力**：查询来自提示，键/值来自记忆库。

**自注意力**从同一序列构造 Q、K 和 V。每个位置查询每一个位置。

```text
cross-attention:
  Q from decoder or cue
  K, V from encoder or memory

self-attention:
  Q, K, V from one sequence
```

```mermaid
flowchart TB
  subgraph cross [交叉注意力检索]
    cue2[提示] --> q2[Q]
    mem[记忆] --> kv[K 与 V]
    q2 --> mix2[上下文]
    kv --> mix2
  end
  subgraph self [自注意力]
    seq[序列] --> qkv[由同一批词元产生 Q K V]
    qkv --> mix3[每个位置读取整个序列]
  end
```

编码器自注意力让词元 3 一跳就能读到词元 7。RNN 需要若干次循环步进才能混合那些位置。这种一跳混合，是 Transformer 在许多 NLP 系统中取代循环编码器的核心原因。第 18 章实现编码器形式。

因果自注意力加上掩码，使位置 t 不能读取大于 t 的位置。第 17 章实验没有因果掩码，因为检索被允许检查每一个槽。

---

## 10. 注意力作为软字典查找

你可以把记忆库当作一本可微字典：

```text
dictionary = { key_s : value_s  for s in slots }
query      = cue
result     = soft_lookup(dictionary, query)
```

硬字典需要键完全相等。软查找使用相似度，因此只要投影学会忽略噪声，有噪声的提示仍能检索。实验里提示是某一个键的精确拷贝，这让任务干净。做完练习之后，给提示加上一点高斯噪声，并观察对齐准确率。

```text
exact cue:   align_acc high, weights sharp
noisy cue:   align_acc may drop, weights spread
```

这个实验把注意力连回余弦相似度：只要提示仍比干扰键更接近真实键，检索就会成功。

---

## 11. 实验逐步导读

运行：

```bash
python -m code.ch17_attention_primer.main
```

### 阶段 A — 数值软注意力

把打印出的原始分数、缩放分数、权重和上下文与第 4 节对照。确认权重之和为 1。

### 阶段 B — 检索张量

阅读示例提示、4 乘 4 键矩阵、目标槽和目标值。检查提示是否等于目标槽的键行。

### 阶段 C — 训练

观察 MSE 下降、对齐准确率上升。对齐常常在 MSE 到达地板之前就达到 1.0，因为 argmax 可以已经正确，而复制出的值仍略有偏差。

### 阶段 D — 检查

阅读三个测试样本。权重应当在真实槽上达到峰值。预测应当靠近目标三元组。

### 阶段 E — 图像

- `outputs/retrieval_loss.png`
- `outputs/attention_heatmap.png`

共享辅助函数：`set_seed`、`get_device`、`plot_curve`。仓库根目录在 `sys.path` 上，与第 01 章一致。

```mermaid
flowchart TB
  A[数值演示] --> B[构造检索批次]
  B --> C[训练 QKV 检索器]
  C --> D[打印权重与预测]
  D --> E[保存损失曲线与热力图]
```

---

## 12. 多头注意力预告

一个头产生一组权重。多头注意力并行运行若干组 QKV 投影，每组宽度更小，然后把各头输出拼接起来。

```text
head 1:  maybe match on identity
head 2:  maybe match on a secondary cue
concat + output projection -> mixed vector
```

```mermaid
flowchart LR
  x[输入] --> h1[头 1]
  x --> h2[头 2]
  x --> h3[头 3]
  x --> h4[头 4]
  h1 --> cat[拼接]
  h2 --> cat
  h3 --> cat
  h4 --> cat
  cat --> proj[输出投影]
```

头可以专门化。在检索玩具上，一个头就够了，因为单一提示就能识别槽。在语言上，一个头可能跟踪句法，另一个头跟踪共指。第 18 章在宽度 32 的编码器上使用四个头。

每个头内部的缩放规则使用**头**维度，而不是完整模型宽度。如果 `d_model=32` 且 `n_heads=4`，每个头宽度为 8，除数是 `sqrt(8)`。

---

## 13. 注意力不会自动提供什么

注意力混合内容。它本身并不编码顺序。如果你打乱记忆槽，并连同值一起打乱，同一个提示仍会检索到同一个值。无序查找对字典是优点，对意义依赖位置的序列则是弱点。

因此第 18 章在编码器堆叠之前加上位置编码。没有那些编码，A-在-B-之前的玩具任务会停在接近随机猜测。

注意力也不会创造值所缺乏的信息。如果每个值都是零，无论权重多么尖锐，上下文都是零。

最后，注意力权重是有用的诊断，却是不完整的解释。高权重意味着该头强烈混合了那个槽。它并不能证明，在后续层之后，该槽导致了最终类别决定。

---

## 14. 常见错误

1. **在错误的轴上做 Softmax。** Softmax 必须在槽（键）上运行，而不是在特征通道上。

2. **忘记 `sqrt(D)`。** 未缩放的点积可能让 softmax 在初始化时极度尖锐，并拖慢早期梯度。

3. **在分数乘法里使用未转置的 `K`。** 检查分数形状是否为 `(..., n_queries, n_keys)`。

4. **把键宽度和值宽度混在一起。** 分数比较 Q 与 K。混合使用 V。那些宽度可以不同；实验有意让它们保持区分。

5. **只报告 MSE。** 模型可以通过预测平均值来降低 MSE。对齐准确率检查是否找到了正确的槽。

6. **解读未训练的权重。** 随机投影会产生杂乱的热力图。先训练。

7. **把槽索引泄漏进模型。** 提示必须是键向量，而不是整数槽 id。

8. **假定注意力取代了对损失的需要。** 权重是中间量。实验仍用重建值上的 MSE 训练。

9. **在应当完全可见的检索库上施加因果掩码。** 掩码编码约束。只在约束真实存在时使用它们。

10. **在没有投影的情况下比较宽度不同的查询和键。** 点积需要最后一维相等。

11. **丢掉输出投影，却期望从注意力宽度的上下文得到值宽度的输出。** 实验的 `out` 层把注意力宽度映射回值宽度。

12. **把注意力当成循环状态。** 每个查询直接读取记忆库。除非你额外加上，否则没有隐藏状态的传递。

---

## 15. 迷你参考卡

```text
score:     (q · k) / sqrt(D)
weights:   softmax(scores) over keys
context:   sum_j weight_j * value_j
QKV:       q = Q(cue), k = K(keys), v = V(values)
lab slots: 4
lab heads: 1
metrics:   MSE and alignment accuracy
success:   weights peak on the true slot
next:      multi-head self-attention in Ch 18
```

实验检索器的 ASCII：

```text
cue ---- Q_proj ---- q --+
                         |  scores / sqrt(D) -> softmax -> weights
keys --- K_proj ---- K --+
values - V_proj ---- V -------- weighted sum -> context -> out -> pred
```

---

## 16. 练习

1. 从缩放分数重算第 4 节的 softmax 权重。写出指数。

2. **不**除以 `sqrt(D)`，重复数值演示。权重如何变化？

3. 给检索提示加上标准差为 0.05 的高斯噪声。报告对齐准确率。

4. 把 `N_SLOTS` 从 4 增加到 8，并按需加宽值规则。对齐还能保持很高吗？

5. 去掉 Q/K/V 投影，把值填充到宽度 4 之后，用原始键和值做注意力。会发生什么？

6. 用加性分数 MLP 替换缩放点积。在同一种子上匹配对齐准确率。

7. 在评估时强制均匀权重。你观察到什么 MSE，为什么？

8. 在第 1 轮之后和最后一轮之后，绘制测试集上最大注意力权重的直方图。

9. 为第五个键为零的虚拟槽实现填充掩码。确认训练后它的权重保持接近零。

10. 当 `query` 为 `(B, T, D)`、`key` 为 `(B, S, D)` 时，写出 `scores` 的批次形状。这是第 18 章使用的自注意力形状。

11. 解释为什么对齐准确率可以是 1.0，而 MSE 仍高于零。

12. 数值演示的上下文大约是 `[0.576, 0.424]`。如果权重塌缩成 k1 上的独热，你会期望哪个值向量？

---

## 17. 小结

软注意力把一个查询与一组键比较，把分数变成权重，并返回值的加权和。缩放点积让 softmax 停在稳定区间。第 17 章实验先打印一个完全数值化的三键例子，然后在四槽记忆库上训练单头 QKV 检索器。训练之后，注意力质量集中在匹配槽上，预测值复制所存储的模式。

这种查找是 Transformer 的计算核心。第 18 章加上多个头、前馈块、残差路径、LayerNorm 和位置编码，然后在一个仅凭顺序就能解决的序列任务上训练小型编码器。

## 通向第 18 章

```mermaid
flowchart LR
  primer[第 17 章单头 QKV] --> mha[第 18 章多头自注意力]
  mha --> block[残差、FFN、LayerNorm]
  block --> pe[位置编码]
  pe --> toy[A-在-B-之前的编码器任务]
```

请记住分数—softmax—混合这个循环。Transformer 层对每个位置运行这个循环，然后在每个位置应用一个小型 MLP。
