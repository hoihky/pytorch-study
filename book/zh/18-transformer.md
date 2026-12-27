# 第 18 章 — Transformer 网络

> 配套代码：`code/ch18_transformer/main.py`  
> 在仓库根目录运行：`python -m code.ch18_transformer.main`

## 学习目标

学完本章后，你应当能够：

- 把 Transformer 编码器描述为注意力、前馈映射、残差与 LayerNorm 的堆叠块
- 解释正弦位置编码，以及为什么无序注意力需要它们
- 用线性映射和缩放点积实现多头自注意力
- 把该实现与 `nn.MultiheadAttention` 联系起来，而不把 `nn.Transformer` 当成黑盒
- 在 A-在-B-之前的顺序任务上训练小型编码器
- 比较带位置编码与不带位置编码的运行
- 从实验中阅读注意力权重形状与测试准确率

## 如何学习本章

```mermaid
flowchart LR
  attn[第 17 章 QKV 查找] --> mha[多头自注意力]
  mha --> block[编码器块]
  block --> pe[位置编码]
  pe --> run[运行第 18 章实验]
  run --> compare[有 PE 与无 PE 的准确率]
  compare --> exercises[完成练习]
```

第 17 章用一个查询从记忆库检索一个值。本章让序列中的每个位置查询每一个其他位置，然后要求编码器判断词元 A 是否出现在词元 B 之前。

---

## 1. 动机：一跳混合每一个位置

循环编码器沿一条链传递信息。位置 1 要经过七次单元更新才能到达位置 8。注意力让位置 8 直接读取位置 1。

```text
RNN mixing:
  t1 -> t2 -> t3 -> t4 -> t5 -> t6 -> t7 -> t8

Self-attention mixing:
  t8 can read t1, t2, t3, t4, t5, t6, t7, t8 in one layer
```

```mermaid
flowchart LR
  t1((t1)) --- t8((t8))
  t2((t2)) --- t8
  t3((t3)) --- t8
  t4((t4)) --- t8
  t5((t5)) --- t8
  t6((t6)) --- t8
  t7((t7)) --- t8
  t8 --- t8
```

这种一跳混合很强，也不完整。注意力权重依赖内容。如果两个序列包含相同词元但顺序不同，除非位置被标记，否则一袋内容向量看起来完全一样。实验的玩具任务就建立在这个事实上：

```text
sequence:  X Y Y A Y B Y Y     A before B  -> label 1
sequence:  X Y Y B Y A Y Y     B before A  -> label 0
```

两个序列都包含一个 A、一个 B，以及同类填充。忽略顺序的模型看到的是同一个多重集。位置编码打破这种平局。

因此第 18 章实验训练两个小型编码器：

- 带正弦位置编码
- 不带位置编码

一次有代表性的 CPU 运行：

```text
WITH PE     test_acc ≈ 1.000
WITHOUT PE  test_acc ≈ 0.484
```

这个差距就是本章的经验结果。

---

## 2. 编码器概览

一个最小的编码器分类器有五个阶段：

1. 词元嵌入
2. 加上位置编码
3. 编码器层堆叠
4. 沿时间池化
5. 线性类别头

```text
token ids (B, T)
    -> Embedding (B, T, D)
    -> + positional code
    -> EncoderLayer x N
    -> LayerNorm
    -> mean pool over T
    -> Linear -> class logits
```

```mermaid
flowchart TD
  ids[词元 id] --> emb[嵌入表]
  emb --> add[加上位置编码]
  add --> L1[编码器层 1]
  L1 --> L2[编码器层 2]
  L2 --> norm[最终 LayerNorm]
  norm --> pool[均值池化]
  pool --> head[分类头]
```

实验使用：

| 设置 | 取值 |
|---------|--------|
| 词表 | PAD, A, B, X, Y |
| 序列长度 | 8 |
| d_model | 32 |
| 头数 | 4 |
| 前馈宽度 | 64 |
| 层数 | 2 |
| 训练 / 测试 | 1024 / 256 |
| 轮次 | 25 |
| 优化器 | Adam，lr = 0.003 |

这是一个教学编码器。生产模型使用更大的宽度、更多的层，以及仔细调过的日程。代数是一样的。

实验用模块搭建每一块。它**不会**把 `nn.Transformer` 或 `nn.TransformerEncoder` 当作密封盒子来调用。你可以在 `code/ch18_transformer/main.py` 里读到残差相加、LayerNorm 和注意力矩阵乘法。

---

## 3. 位置编码

自注意力只通过内容对置换敏感。如果你置换词元，并以同样方式置换输出，这一层会跟随该置换。位置必须被注入。

### 3.1 正弦编码

位置 `pos` 与维度索引 `i` 的经典编码是：

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / D))
PE(pos, 2i+1) = cos(pos / 10000^(2i / D))
```

偶数通道用正弦。奇数通道用余弦。低维振荡得快。高维振荡得慢。得到的向量是一只多尺度时钟。

```text
pos 0:  +0.000, +1.000, +0.000, +1.000, ...
pos 1:  +0.841, +0.540, +0.100, +0.995, ...
pos 2:  +0.909, -0.416, +0.199, +0.980, ...
```

实验打印 `d_model=8` 的前六个位置，并报告：

```text
cosine(pos0, pos1) ≈ 0.884
cosine(pos0, pos5) ≈ 0.790
```

邻近位置比远处位置更相似，这给编码器一种平滑的局部性观念，同时仍让每个索引保持唯一。

```mermaid
flowchart LR
  pos[位置索引] --> angles[各通道上的频率]
  angles --> sincos[偶数用正弦，奇数用余弦]
  sincos --> pe[PE 向量]
  tok[词元嵌入] --> sum[词元 + PE]
  pe --> sum
```

编码是相加，而不是拼接：

```text
x = embedding(token_ids) + PE[:T]
```

相加保持宽度 D。拼接会加宽张量，并迫使后面每一层都改变。

### 3.2 学到的位置嵌入

另一种常见选择是对位置 `0..T-1` 使用 `nn.Embedding(max_len, d_model)`。当训练序列始终落在 `max_len` 之内时，学到的位置工作得很好。正弦可以在未见过的位置上求值，这就是原始 Transformer 论文使用它们的原因。实验使用正弦，好让时钟公式保持可见。

### 3.3 没有位置时会发生什么

没有 PE 时，对一个置换等变的编码器再加上均值池化，A-在-B-之前的任务几乎不可解。均值池化丢掉顺序。没有位置的注意力仍可能利用初始化中的偶然不对称，但实验的无 PE 运行停在接近随机猜测。这是预期的教学结果。

```text
same tokens, two orders:

  A ... B     label 1
  B ... A     label 0

content multiset: identical
position pattern: different
```

---

## 4. 多头自注意力

第 17 章为一个查询计算一个头。编码器自注意力对每个位置做如下事情：

1. 把序列投影到 Q、K 和 V
2. 把每一个拆成 `n_heads` 块
3. 在每个头内部运行缩放点积注意力
4. 拼接各个头
5. 应用输出投影

```text
x: (B, T, D)
qkv = Linear(x) -> (B, T, 3D)
split into Q, K, V each (B, T, D)
reshape to (B, n_heads, T, d_head) with d_head = D / n_heads
scores = Q K^T / sqrt(d_head)          # (B, n_heads, T, T)
weights = softmax(scores over keys)
mixed = weights V
merge heads -> (B, T, D)
output = Linear(mixed)
```

```mermaid
flowchart TD
  x[序列 x] --> qkv[线性映射到 Q K V]
  qkv --> split[拆分各个头]
  split --> scores[缩放点积]
  scores --> sm[Softmax 归一化]
  sm --> mix[混合 V]
  mix --> merge[合并各个头]
  merge --> out[输出投影]
```

实验的 `MultiHeadSelfAttention` 模块严格遵循这份清单。头宽度必须整除 `d_model`。D=32、4 个头时，每个头宽度为 8，缩放是 `sqrt(8)`。

### 4.1 为什么要多个头

一个头产生一个 T 乘 T 的权重矩阵。多个头产生多个矩阵。一个头可以聚焦 A 词元，另一个头聚焦附近的填充。拼接之后，输出投影混合这些视角。

```text
head 0 weights:  T x T
head 1 weights:  T x T
head 2 weights:  T x T
head 3 weights:  T x T
```

实验对一条测试序列打印 `last-layer attention weights shape=(1, 4, 8, 8)`：批次 1、四个头、八个查询、八个键。

### 4.2 `nn.MultiheadAttention` 属于同一运算家族

PyTorch 提供：

```python
mha = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
out, weights = mha(x, x, x, need_weights=True, average_attn_weights=True)
```

把 `x` 传入三次意味着自注意力：查询、键和值都来自 `x`。库模块把投影、拆头、softmax 和输出映射打包成融合实现。实验仍写出显式模块，好让你看见这些步骤。它还对 `nn.MultiheadAttention` 做一次形状检查：

```text
input (2, 5, 16) -> output (2, 5, 16) weights (2, 5, 5)
```

当你想要速度和经过测试的边界情况时，在生产代码里使用库模块。学习期间使用显式模块。两者都实现多头注意力。两者本身都不是完整的 Transformer：你仍然需要残差、LayerNorm、前馈块和位置。

### 4.3 掩码

实验任务上的编码器自注意力不使用掩码。每个位置都可以读取每一个位置，包括自己。解码器自注意力会加上因果掩码，使一个位置不能读取未来。填充掩码隐藏 PAD 键。掩码以 softmax 之前对分数加上很大的负数进入，这与第 17 章提到的技巧相同。

```text
scores[forbidden] = -1e9
softmax -> weight near 0
```

---

## 5. 逐位置前馈网络

注意力在时间上混合信息之后，每个位置仍需要一次局部非线性变换。前馈网络（FFN）是在每个 t 上独立应用的 MLP：

```text
FFN(x_t) = Linear_2( GELU( Linear_1(x_t) ) )
```

`Linear_1` 把 D 加宽到 `d_ff`（实验中从 32 到 64）。`Linear_2` 投影回 D。权重在位置之间共享，这是 1 乘 1 卷积在序列上的对应物。

```text
position t:  D -> d_ff -> D
position t+1 uses the same two matrices
```

```mermaid
flowchart LR
  xt[词元向量] --> up[线性层：D 到 d_ff]
  up --> act[GELU]
  act --> down[线性层：d_ff 到 D]
```

注意力回答“我应当读谁？”FFN 回答“读完之后，我应当怎样改写自己的向量？”两者都需要。只由注意力构成的编码器，更接近输入的线性混合。FFN 提供通道混合与非线性。

原始 Transformer 使用 ReLU。实验使用 GELU，这是后来编码器堆叠中常见的平滑替代。对这个玩具任务，两种激活都可以接受。

---

## 6. 残差与 LayerNorm

当每个子层学习一次残差修正时，深层堆叠训练得更可靠：

```text
x = x + Sublayer(Norm(x))     # pre-norm, used by the lab
```

原始论文使用 post-norm：

```text
x = Norm(x + Sublayer(x))
```

Pre-norm 从输入到输出保留一条干净的恒等路径，这有助于更深堆叠中的梯度。实验使用 pre-norm，并在最后一层之后加一次最终 LayerNorm。

```mermaid
flowchart TD
  x[输入 x] --> n1[层归一化]
  n1 --> attn[多头自注意力]
  attn --> add1[加上残差]
  x --> add1
  add1 --> n2[层归一化]
  n2 --> ffn[前馈]
  ffn --> add2[加上残差]
  add1 --> add2
  add2 --> y[层输出]
```

一层编码器的 ASCII：

```text
x ----------------------+
 |                      |
 LayerNorm              |
 |                      |
 Multi-head attention   |
 |                      |
 + <--------------------+
 |
 +----------------------+
 |                      |
 LayerNorm              |
 |                      |
 FFN                    |
 |                      |
 + <--------------------+
 y
```

### 6.1 为什么用 LayerNorm 而不是 BatchNorm

LayerNorm 沿每个词元向量的特征轴做归一化。它不依赖批次中的其他样本。序列模型会看到可变填充和小批次，因此逐词元归一化器是自然的选择。BatchNorm 在 CNN 中仍然常见（第 12 章）。

对宽度为 D 的向量 u：

```text
mean = average(u)
var  = average((u - mean)^2)
u_hat = (u - mean) / sqrt(var + eps)
out = gamma * u_hat + beta
```

`gamma` 和 `beta` 是学到的长度为 D 的参数。`nn.LayerNorm(d_model)` 实现这一点。

### 6.2 残差保留一条梯度高速公路

相加 `x + Sublayer(...)` 给反向传播一条跳过子层的路径。这条路径是 Transformer 对第 15 章 LSTM 细胞高速公路的对应物。注意力仍可混合内容；如果子层几乎没有可加的东西，残差让原来的词元向量存活下来。

---

## 7. A-在-B-之前任务

词表 id：

```text
0 PAD   (reserved, unused in the generated sequences)
1 A
2 B
3 X
4 Y
```

生成规则：

- 长度 T=8
- 填充是 X 或 Y
- 恰好一个 A 和一个 B 占据两个不同位置
- 若 A 的索引小于 B 的索引，标签为 1
- 否则标签为 0

```text
example tokens: [3, 4, 4, 4, 3, 1, 2, 4]
                 X  Y  Y  Y  X  A  B  Y
label 1 because A sits before B
```

```mermaid
flowchart TD
  fill[用 X/Y 噪声填满序列] --> place[把 A 和 B 放到两个位置]
  place --> lab["若 pos(A) < pos(B)，标签为 1"]
  lab --> enc[小型编码器]
  enc --> acc[测试准确率]
```

正类比例停在 0.5 附近，因此随机猜测准确率大约是 0.5，随机猜测交叉熵大约是 0.693。

编码器之后的均值池化是允许的，因为位置编码已经把顺序写进词元向量。池化随后汇总一个向量已经知道自己坐在哪里的序列。

---

## 8. 小型编码器实现地图

按这个顺序阅读 `main.py`：

1. `SinusoidalPositionalEncoding` — 构造 `(1, max_len, D)` 缓冲区，并加上它的一段前缀
2. `MultiHeadSelfAttention` — QKV 线性、头 reshape、缩放点积、合并、输出投影
3. `FeedForward` — 两个带 GELU 的线性层
4. `EncoderLayer` — pre-norm 残差注意力，然后 pre-norm 残差 FFN
5. `TinyTransformerEncoder` — 嵌入、可选 PE、堆叠层、最终归一化、均值池化、分类头

```text
TinyTransformerEncoder
  embed
  pos
  layers[0]: EncoderLayer
  layers[1]: EncoderLayer
  final_norm
  mean over time
  head
```

标志 `use_positional_encoding` 让同一个类训练两个对照模型。当标志为假时，编码器看到的是没有时钟的内容。

实验宽度下的参数直觉：

```text
embedding:     5 * 32
one attn QKV:  32 * 96 + biases
one attn out:  32 * 32
one FFN:       32*64 + 64*32
LayerNorms:    small
head:          32*2
```

这个模型小到能在 CPU 上几秒训完，又大到在位置存在时能解决顺序任务。

---

## 9. 实验逐步导读

运行：

```bash
python -m code.ch18_transformer.main
```

### 阶段 A — 位置编码打印

检查位置 0 的偶数通道从 0 开始、奇数通道从 1 开始，与 `sin(0)=0` 和 `cos(0)=1` 一致。确认邻近位置余弦大于远处位置余弦。

### 阶段 B — 库 MHA 形状检查

阅读打印出的形状。这个阶段存在，是为了把显式实验模块与 `nn.MultiheadAttention` 连接起来。训练中的编码器并不调用库模块。

### 阶段 C — 任务张量

确认示例中有一个 A 和一个 B，并确认标签与它们的顺序匹配。检查训练正类比例接近 0.5。

### 阶段 D — 带 PE 训练

准确率应当迅速上升。一次有代表性的运行在第 5 轮达到 1.000。

### 阶段 E — 不带 PE 训练

准确率应当在第 25 轮之前一直停在接近随机猜测。损失停在 0.693 附近。

### 阶段 F — 检查

实验打印一条测试序列、真实标签、PE 模型的预测，以及最后一层注意力形状 `(B, heads, T, T)`。然后打印两个最终准确率。

图像：

- `outputs/encoder_pe_loss.png`
- `outputs/pe_vs_no_pe_loss.png`

```mermaid
flowchart TB
  A[PE 数值演示] --> B[MHA 形状检查]
  B --> C[构造顺序任务]
  C --> D[带 PE 训练]
  D --> E[不带 PE 训练]
  E --> F[比较准确率]
```

共享辅助函数与更早的实验一致：`set_seed`、`get_device`、`plot_curve`，以及第 01 章的 `sys.path` 模式。

---

## 10. 阅读注意力图

权重张量 `(heads, T, T)` 可以画成热力图。第 i 行是查询位置。第 j 列是键位置。亮格意味着查询 i 强烈混合了键 j。

```text
query \ key  0  1  2  3  4  5  6  7
0            .  .  .  .  .  #  .  .
1            .  .  .  .  .  .  #  .
...
```

在 A-在-B-之前任务上，一个有用的头常常把质量放在 A 和 B 的位置上。不要期望每个头都看起来可解释。有些头跟踪填充。有些头保持弥散。把图当作诊断，然后用留出准确率支持科学主张。

你可以在评估时把某个头的切片清零，并测量准确率下降，从而对该头做消融。大幅下降意味着分类器在这个玩具任务上依赖那个头。

---

## 11. 编码器、解码器与完整 Transformer

本章实现一个**编码器**：每个位置可以读取每一个位置，输出是池化后的类别分数。

**解码器**加上：

- 因果自注意力
- 对编码器输出的交叉注意力
- 通常还有一个下一词元头

```text
encoder:  bidirectional self-attention + FFN
decoder:  causal self-attention + cross-attention + FFN
```

```mermaid
flowchart LR
  src[源词元] --> enc[编码器堆叠]
  enc --> mem[记忆键与值]
  tgt[目标词元] --> dec[解码器堆叠]
  mem --> dec
  dec --> next[下一词元 logits]
```

机器翻译使用完整的编码器—解码器。分类和嵌入模型常常使用仅编码器堆叠。自回归语言模型常常使用带因果掩码的仅解码器堆叠。实验的编码器是正确的第一座建筑，因为顺序任务需要双向读取和一个单一标签。

`nn.Transformer` 打包编码器和解码器堆叠。在不理解这些块的情况下调用它，会把残差、归一化和掩码藏起来。当你能画出一个 `EncoderLayer` 之后，库类就变成便利，而不再是谜。

---

## 12. 小型 Transformer 的训练说明

### 学习率

注意力堆叠对大学习率敏感。实验使用 0.003 的 Adam，并把梯度裁剪到最大范数 1.0。如果损失变成 NaN，先降低学习率，再改架构。

### 深度

对 T=8，两层就够。额外的层帮助更难的任务，并需要更仔细的归一化。如果你在练习里加层，pre-norm 已经就位。

### 宽度与头数

保持 `d_model % n_heads == 0`。如果你在 `d_model=32` 时设置 `n_heads=3`，实验会故意报错。

### 池化选择

均值池化很简单。另一种常见选择是在序列前加上专用的 CLS 词元，分类器只读取那个位置。CLS 池化需要额外的嵌入和位置。这里均值池化就够了。

### 数据规模

一旦位置存在，顺序任务就很容易。1024 条训练序列绰绰有余。如果你把训练集缩到 64，观察过拟合，并报告测试准确率。

---

## 13. 从 RNN 记忆到 Transformer 混合

| 主题 | RNN / LSTM | Transformer 编码器 |
|-------|------------|---------------------|
| 混合过去 | 循环传递 | 自注意力 |
| 顺序 | 内建于时间循环 | 由位置编码注入 |
| 路径长度 | 随 T 增长 | 每层一跳 |
| 沿 T 的并行 | 受循环限制 | 高，所有位置同时 |
| 长 T 的记忆 | 门控状态，仍然被压缩 | 每个位置仍可寻址 |

```mermaid
flowchart LR
  rnn[第 14 章 RNN] --> lstm[第 15 章 LSTM]
  lstm --> emb[第 16 章嵌入]
  emb --> attn[第 17 章注意力]
  attn --> xf[第 18 章 Transformer 编码器]
```

Transformer 并没有让循环变得无用。流式传感器、微型设备和某些在线滤波器仍然偏好循环单元。Transformer 主导许多文本和视觉场景，因为并行混合和直接的长程读取能在现代加速器上很好地扩展。

本书的教学路径是累积的：你需要隐藏状态来理解记忆，需要嵌入来喂入离散词元，需要 QKV 注意力来理解每个编码器层所做的混合。

---

## 14. 常见错误

1. **调用 `nn.Transformer` 并跳过块图。** 先学会残差注意力—FFN 模式。

2. **在依赖顺序的任务上忘记位置编码。** 实验的无 PE 运行是警示基线。

3. **设置不能被 `n_heads` 整除的 `d_model`。** 头 reshape 会失败。

4. **在特征轴上做 Softmax。** Softmax 属于 T 乘 T 分数的键轴。

5. **用 `sqrt(d_model)` 而不是 `sqrt(d_head)` 缩放。** 每个头的点积使用头宽度。

6. **丢掉残差。** 深层堆叠变得难以训练，恒等路径消失。

7. **不加小心地在序列批次上使用 BatchNorm。** 这里 LayerNorm 是默认的词元归一化器。

8. **对无 PE 编码器做均值池化，却期望顺序准确率。** 池化无法发明位置。

9. **阅读 `nn.MultiheadAttention` 权重时不检查 `average_attn_weights`。** 对各头取平均会改变返回形状。

10. **通过词元身份泄漏标签。** 任务在每个序列里同时使用 A 和 B，因此分类器不能仅靠检测存在性成功。

11. **只训练 PE 模型并跳过消融。** 对照才是位置重要的证据。

12. **假定注意力图是对决策的完整解释。** 后续 FFN 层和池化也会塑造 logits。

---

## 15. 迷你参考卡

```text
input:        token ids (B, T)
embed + PE:   (B, T, D)
MHA:          Q,K,V split into heads; softmax(QK^T / sqrt(d_head)) V
FFN:          D -> d_ff -> D at each position
block:        residual + LayerNorm around MHA and FFN
pool:         mean over T
lab task:     label 1 iff A appears before B
lab result:   PE succeeds; no PE stays near chance
library note: nn.MultiheadAttention matches the MHA family
```

实验编码器的 ASCII：

```text
ids -> Embed -> +PE -> [MHA + FFN] -> [MHA + FFN] -> Norm -> mean -> logits
                         ^ residual      ^ residual
                         ^ LayerNorm     ^ LayerNorm
```

---

## 16. 练习

1. 对 `d_model=4`，用手算 `PE(0)` 和 `PE(1)`。使用第 3 节的公式。

2. 把 `N_LAYERS` 从 2 改成 1。PE 模型还能解决任务吗？

3. 用学到的 `nn.Embedding(SEQ_LEN, D_MODEL)` 替换正弦 PE。比较测试准确率。

4. 插入 CLS 词元之后，把均值池化换成“只读位置 0”。报告准确率。

5. 设置 `use_positional_encoding=False`，并把独热位置 id 拼到每个嵌入上。消融能恢复吗？

6. 在 `EncoderLayer` 内部用 `nn.MultiheadAttention` 替换显式的 `MultiHeadSelfAttention`。匹配 PE 准确率。

7. 给每个序列追加两个 PAD 词元之后加上填充掩码。确认形状仍然对齐。

8. 对 A 在索引 1、B 在索引 6 的测试序列，可视化某一个头的 8 乘 8 注意力矩阵。

9. 用实验宽度统计 `TinyTransformerEncoder` 的参数。写出嵌入、注意力、FFN 和分类头的贡献。

10. 分别用 `N_HEADS=1` 和 `N_HEADS=8` 训练。保持 `d_model=32`。比较速度和准确率。

11. 解释为什么无 PE 模型不能把“A 存在”当作特征来解决任务。

12. 画出 post-norm 和 pre-norm 残差图。标出每种图里 LayerNorm 坐在哪里。

---

## 17. 小结

Transformer 编码器嵌入词元，加上位置编码，并堆叠结合多头自注意力、逐位置前馈网络、残差连接和 LayerNorm 的层。自注意力让每个位置一跳就能读取每一个其他位置。位置编码提供仅靠内容的注意力所缺少的顺序。

第 18 章实验用模块搭建该编码器，对照 `nn.MultiheadAttention` 检查形状，并在 A-在-B-之前任务上训练。带位置编码时，测试准确率达到 1.000。没有它们时，准确率停在接近随机猜测。这次消融表明，Transformer 不只是一次注意力调用：周围的时钟、残差、归一化和前馈映射都是架构的一部分。

你现在拥有本书序列模型的脊梁：RNN 记忆、LSTM 门、嵌入、注意力，以及一个小型 Transformer 编码器。后面各章转向调试、保存，以及这些系统的局限。

## 通向第 19 章

```mermaid
flowchart LR
  xf[第 18 章小型编码器] --> dbg[第 19 章调试训练]
  dbg --> shapes[形状、NaN、死单元]
  shapes --> triage[学习率分诊]
```

当一次 Transformer 运行失败时，第一批嫌疑与更早各章相同：张量形状、不稳定的 logits，以及过大的学习率。第 19 章组织那次分诊。
