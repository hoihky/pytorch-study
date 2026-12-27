# 第 16 章 — 向量嵌入

> 配套代码：`code/ch16_embeddings/main.py`  
> 在仓库根目录运行：`python -m code.ch16_embeddings.main`

## 学习目标

学完本章后，你应当能够：

- 解释为什么离散词元在神经网络能够混合它们之前，需要先变成稠密向量
- 把嵌入表描述成一次可训练的查找
- 计算两行嵌入之间的余弦相似度
- 在合成目录词表上训练一个 skip-gram 风格模型
- 阅读最近邻列表和相似度热力图
- 训练一个使用同一张表思路的玩具下一物品预测器
- 避开常见嵌入错误：冻结的随机 id、泄漏填充行，以及在未归一化向量上用原始欧氏距离做判断

## 如何学习本章

```mermaid
flowchart LR
  ids[词元 id] --> table[嵌入查找]
  table --> sim[余弦相似度]
  sim --> train[训练 skip-gram 实验]
  train --> nn[最近邻]
  nn --> next[下一物品预测]
  next --> exercises[完成练习]
```

第 14 章和第 15 章处理的是数值脉冲。本章转向离散名称：`cat`、`car`、`apple`，以及少量虚词。名称本身从不进入矩阵乘法。进入矩阵乘法的是它们的行索引。

---

## 1. 动机：名称不是数字

网络做的是矩阵乘法。词元 `cat` 不是矩阵。你可以规定 `cat -> 1`、`dog -> 2`、`car -> 5`，但这些整数会发明一种虚假几何：

```text
id(cat)=1, id(dog)=2, id(car)=5
|1 - 2| = 1
|1 - 5| = 4
```

算术说 `cat` 比 `car` 更接近 `dog`，只是因为你输入词表的顺序。交换字典里的两行，几何就会改变。模型学到的会是一份 Python 列表的文书顺序。

独热向量去掉了这种假顺序，却留下另一个问题。词表大小 V=15 时，`cat` 变成一个长度为 15、只有一个 1 的向量。独热行彼此正交：任意两个不同词元的余弦相似度都是 0。这种表示说 `cat` 与 `dog` 无关，也与 `car` 无关。当 V 涨到数万时，它还浪费空间。

**嵌入**给每个词元分配一个短而稠密的向量，例如长度为 8。相似词元可以共享方向。不相似词元可以坐得更远。这些向量从随机开始，通过训练变得有用。

```text
one-hot cat:  [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
embed   cat:  [+0.19, +0.47, -0.07, -0.00, -0.12, -0.42, +0.24, -0.50]
```

```mermaid
flowchart TD
  token["词元字符串: cat"] --> id["整数 id: 1"]
  id --> row["表 E 的第 1 行"]
  row --> vec["稠密向量 e_cat，属于 R^d"]
  vec --> model[RNN、MLP、注意力或解码器]
```

嵌入是从符号通向周边各章序列模型的标准桥梁。RNN 单元需要特征向量 `x_t`。嵌入表从词元 id 产生这个向量。

---

## 2. 嵌入表

设 V 为词表大小，D 为嵌入维度。这张表是一个矩阵：

```text
E in R^{V x D}
```

对一批 id 的查找就是选行：

```text
ids:     [1, 5, 9]          # cat, car, apple
vectors: [E[1], E[5], E[9]] # shape (3, D)
```

在 PyTorch 中：

```python
table = nn.Embedding(num_embeddings=15, embedding_dim=8)
ids = torch.tensor([1, 5, 9])
vectors = table(ids)   # shape (3, 8)
```

`nn.Embedding` 把 `weight` 存成形状 `(V, D)`。前向传播对选中的行可微。本批次从未出现的行，在这一步得到零梯度。

```text
        dim 0   dim 1   dim 2  ...  dim D-1
id 0    e00     e01     e02         e0,D-1     <pad>
id 1    e10     e11     e12         e1,D-1     cat
id 2    ...
id V-1  ...
```

ASCII 查找示意：

```text
ids ----> [ 按行收集 ] ----> vectors
              ^
              |
         table E (V, D)
```

### 2.1 填充索引

序列批次常常用一个保留 id（通常是 0）去填充较短样本。`nn.Embedding(..., padding_idx=0)` 把那一行保持为零，并阻断它的梯度。第 16 章词表包含 `<pad>`，尽管 skip-gram 句子并未填充，这样你可以在邻居列表里看到那一行保留行。

### 2.2 初始化

实验从 `[-0.5, 0.5]` 均匀抽样。其他常见选择是小的正态分布。具体抽到什么，不如后来的训练信号重要。未训练的邻居没有意义；实验会打印三行未训练向量，方便你与训练后的邻居列表对照。

### 2.3 参数量

```text
parameters = V * D
```

一个 50,000 词元、D=128 的词表，已经持有 640 万个嵌入参数。嵌入常常是文本模型里最大的一张表。第 16 章实验保持 V=15、D=8，以便每一行都能打印出来。

---

## 3. 相似度：先看余弦

词元一旦变成向量，“相似”就需要一个数值定义。两种标准分数：

**点积**

```text
dot(u, v) = sum_i u_i v_i
```

**余弦相似度**

```text
cos(u, v) = dot(u, v) / (||u|| * ||v||)
```

余弦忽略长度，比较方向。两个指向同一方向的向量得分为 1。正交向量得分为 0。反向向量得分为 -1。

```text
        ^ v
        |   /
        |  /  夹角很小 -> 余弦接近 1
        | /
        |/______> u

        ^ v
        |
        |______> u     直角 -> 余弦接近 0
```

实验先对每一行做 L2 归一化，再把矩阵与其转置相乘：

```python
normed = F.normalize(weight, dim=1)
sim = normed @ normed.T
```

`sim[i, j]` 是词元 i 与词元 j 的余弦相似度。对角线为 1。

```mermaid
flowchart LR
  E[嵌入矩阵] --> N[对行做 L2 归一化]
  N --> S[S = N N^T]
  S --> heat[热力图]
  S --> knn[查询行的最近邻]
```

词元 q 的最近邻，是其余各行中与 q 余弦最高的那些。一次成功的目录训练之后，实验会报告：

```text
cat   -> wolf, dog, fox, ...
car   -> bus, van, truck, ...
apple -> soup, bread, rice, ...
cosine(cat, dog) ≈ 0.99
cosine(cat, car) ≈ -0.13
```

这些数字是教学检查。同一家族的物品应当聚在一起。跨家族的配对应当明显更低。

### 3.1 为什么不用原始欧氏距离

如果两个向量指向同一方向，其中一个长度是另一个的两倍，余弦仍为 1，而欧氏距离会变大。嵌入训练并不总是控制长度。在给邻居排序之前先归一化，或者直接使用余弦。

### 3.2 相似度不是人类对意义的定义

实验里的家族是动物、车辆和食物，因为合成句子把这些词放在一起。嵌入学到的是**分布**相似度：共享上下文的词元会得到相似向量。在真实语料里，`cat` 和 `dog` 会共享宠物、食物、睡觉这类上下文。在本实验里，它们共享由脚本生成的家族序列。

---

## 4. 合成目录词表

实验词表是：

```text
<pad>
animals:  cat dog wolf fox
vehicles: car bus truck van
foods:    apple bread rice soup
glue:     the a
```

句子是短的同家族序列，长度为 4 到 6，偶尔带一个开头的 `the`：

```text
the wolf dog dog fox cat wolf
truck van truck van truck car
apple apple rice soup apple
```

```mermaid
flowchart TD
  pick[挑选一个家族] --> draw[有放回地抽取 4 到 6 个物品]
  draw --> glue{加上开头的 the?}
  glue -->|很少| sent[句子]
  glue -->|通常| sent
  sent --> pairs[Skip-gram 配对]
```

同家族生成是有意为之。如果每句都用模板 `the X a a Y`、虚词到处出现，枢纽词 `the` 和 `a` 就会与每一个实词共现。skip-gram 随后会把动物、车辆和食物拉向同一个共享方向。目录模型的第一稿可能因为这个数据原因失败，即使优化器本身是健康的。因此实验让虚词保持稀少。

运行实验时打印几句。确认一句里从不会把 `cat` 和 `car` 混在一起。

---

## 5. Skip-Gram 风格训练

Skip-gram 要求中心词元去预测附近的上下文词元。窗口大小为 2 时，句子

```text
truck van truck van truck
```

会产生诸如下面的配对：

```text
center=van  context=truck
center=van  context=truck
center=van  context=van
...
```

```text
window = 2

index:  0      1     2      3     4
token:  truck  van   truck  van   truck
                 ^
              center
         |------|------|
         left          right
```

实验模型是：

```python
vectors = table(center_ids)          # (B, D)
logits  = decoder(vectors)           # (B, V)
loss    = cross_entropy(logits, context_ids)
```

`decoder` 是从 D 到 V、没有偏置的线性映射。词表很小时，对全部词元做完整 softmax 很便宜。大词表常常使用负采样或层次 softmax。那些技巧减少计算量。它们并不改变几何目标：共享上下文的中心词应当落在彼此附近。

```mermaid
flowchart LR
  center[中心 id] --> emb[嵌入行]
  emb --> dec[线性解码器]
  dec --> logits[每个词表项的分数]
  logits --> ce[与真实上下文 id 的交叉熵]
  ce --> upd[更新表与解码器]
```

实验中的训练设置：

| 设置 | 取值 |
|------|------|
| 句子数 | 900 |
| 窗口 | 2 |
| 嵌入维度 | 8 |
| 批次大小 | 64 |
| 轮次 | 25 |
| 优化器 | Adam，lr = 0.05 |

一次有代表性的运行会把 skip-gram 损失从大约 1.58 降到大约 1.51。绝对损失停在零以上，因为一个中心词有若干个合理的家族邻居，目标分布并不是单一确定词元。邻居质量比把损失压到零更重要。

### 5.1 解码器学到了什么

解码器的行可以读作输出嵌入。有些 word2vec 写法会保留分开的输入表和输出表。实验为了清晰，使用 `nn.Embedding` 加上 `nn.Linear`。训练之后，邻居搜索使用输入表 `model.table.weight`。

### 5.2 CBOW 作为反向任务

连续词袋（CBOW）对上下文嵌入取平均，并预测中心词。Skip-gram 从中心词预测上下文。两者都能产生有用的表。实验实现 skip-gram，因为配对构造容易打印、容易计数。

```text
skip-gram:  center  -> each context token
CBOW:       mean(context tokens) -> center
```

---

## 6. 玩具下一物品预测

实验的第二阶段把目录当作下一物品问题。给定当前物品，预测同一家族里的另一个物品：

```text
cat  -> dog or wolf or fox
bus  -> car or van or truck
rice -> apple or bread or soup
```

模型仍然是一张表加上一个线性头：

```python
logits = head(table(item_ids))
```

这一阶段更接近推荐系统或下一词元分类器。准确率会保持中等，因为有三个后继都有效，标签在它们之间均匀抽样。有用的检查是 top-3 列表：

```text
given   cat -> dog, wolf, fox
given   bus -> car, van, truck
given  rice -> bread, soup, apple
```

如果这些列表都留在家族内部，嵌入加预测头的流水线就已经学会了目录规则。

```mermaid
flowchart TD
  cur[当前物品 id] --> row[查找嵌入]
  row --> head[词表上的线性分数]
  head --> top[Top-3 下一物品]
  top --> check{同一家族?}
```

Skip-gram 与下一物品预测共享一条道理：**这张表是可复用的表示**。一种训练目标塑造这些行；另一个头可以消费它们。第 13 章用预训练视觉骨干讲过类似的一点。这里的骨干是一张查找表。

---

## 7. 从嵌入到序列模型

一步词元 RNN 看起来像这样：

```text
id_t  ->  e_t = E[id_t]  ->  h_t = RNNCell(e_t, h_{t-1})
```

```text
ids:     1    2    4    3
embed:  e1   e2   e4   e3
         |    |    |    |
RNN:    h1 -> h2 -> h3 -> h4 -> readout
```

嵌入可以与 RNN 联合训练，也可以从 skip-gram 表初始化后再微调。联合训练让任务重塑这些向量。当带标签序列稀缺、无标签文本充足时，预训练会有帮助。

第 18 章的 Transformer 也从一张嵌入表开始。它们加上位置编码，因为仅靠注意力并不知道顺序。嵌入回答“这是哪个词元？”位置回答“它坐在哪里？”

```mermaid
flowchart LR
  ids[词元 id] --> E[嵌入]
  E --> plus[加上位置编码]
  plus --> enc[编码器或 RNN]
```

---

## 8. 实验逐步导读

运行：

```bash
python -m code.ch16_embeddings.main
```

### 阶段 A — 词表与句子

确认 `vocab_size=15`。阅读四句示例，检查家族纯度。

### 阶段 B — 未训练查找

实验打印 `cat`、`car` 和 `apple` 的 id 与 8 维向量。这些行是随机的。不要解读它们。

### 阶段 C — skip-gram 训练

观察损失。然后阅读最近邻。实词应当检索到同家族伙伴。虚词的邻居更弱、更没有意义，因为它们出现得很少。

### 阶段 D — 余弦检查

```text
cosine(cat, dog)  高，接近 1
cosine(cat, car)  低或为负
```

如果两个数字都很高，检查句子生成器。混家族句子或占主导的虚词是常见原因。

### 阶段 E — 下一物品 top-3

每个探测都应当返回三个同家族名称。这三个之间的精确顺序可以变化。

### 阶段 F — 图像

- `outputs/skipgram_loss.png` — 训练曲线
- `outputs/cosine_heatmap.png` — V 乘 V 的相似度
- `outputs/embedding_pca.png` — 带词元标签的二维 PCA 散点

在热力图上，寻找对角线上对应动物、车辆和食物的三块亮区。在 PCA 图上，寻找三个簇。

```text
热力图草图（亮 = 相似）：

         cat dog wolf fox car bus ...
cat       1   *   *    *   .   .
dog       *   1   *    *   .   .
wolf      *   *   1    *   .   .
fox       *   *   *    1   .   .
car       .   .   .    .   1   *
bus       .   .   .    .   *   1
```

共享辅助函数：`set_seed`、`get_device`、`plot_curve`，再加上本地热力图和 PCA 图。PCA 使用 NumPy SVD，这样实验仍停留在仓库已有依赖之内。

---

## 9. 训练之后的几何

一张训练好的 8 维表很难直接想象。两种降维有帮助：

1. **相似度矩阵** — 保留全部两两余弦。
2. **PCA 散点** — 把各行投影到方差最大的两个方向上。

PCA 可能把在 8 维里分开的簇重叠在一起。先相信最近邻和余弦配对。把散点当作视觉辅助。

```mermaid
flowchart TD
  table[训练后的表] --> cos[余弦邻居]
  table --> heat[热力图]
  table --> pca[PCA 散点]
  cos --> decision[家族是否聚在一起？]
  heat --> decision
  pca --> decision
```

你也可以测量一个简单的家族分数：动物配对之间的平均余弦，减去动物与车辆之间的平均余弦。正的差距意味着几何与目录相符。

---

## 10. PyTorch 实现说明

### 整数 dtype

嵌入 id 必须是 `torch.long`。浮点 id 会报错。在对索引做任何算术之后再转换。

### 设备移动

把表和 id 张量移到同一设备。实验里的 `get_device` 在 CUDA 可用时选择 CUDA。

### 越界 id

等于 V 或更大的 id 会崩溃。用给表定尺寸的同一份 `VOCAB` 列表来构建 `TOKEN_TO_ID`。

### 权重绑定

语言模型有时让嵌入矩阵与输出投影共享。绑定节省参数，并把输入几何与输出几何耦合在一起。skip-gram 实验保留单独的解码器，好让两种角色保持可见。

### 冻结

设置 `table.weight.requires_grad = False` 可以冻结一张预训练表。下游集合很小时，冻结有用。第 16 章实验会训练这张表，因此梯度保持开启。

### 稀疏梯度

`nn.Embedding(..., sparse=True)` 产生稀疏梯度。稀疏优化器可以帮助巨大的表。实验使用默认的稠密梯度。

---

## 11. 词以外的嵌入

同一套查找适用于任何离散 id：

| 领域 | 词元 | 典型邻居含义 |
|------|------|----------------|
| 文本 | 词或子词 | 用法相似 |
| 目录 | 商品 id | 共同浏览或共同购买的物品 |
| 音乐 | 曲目 id | 共享播放列表 |
| 代码 | 操作码或 API 名称 | 相似的调用点 |
| 生物学 | 离散事件编码 | 共现的测量 |

第 16 章目录是这些领域的替身。“下一物品预测”是下一词元预测在目录上的对应物。

子词词表（词的片段）减少未知词元问题。实验使用整词词元，因为 V 很小，并且每个词元都已知。

真实系统里的未知词元需要一种策略：一行保留的 `<unk>`、子词回退，或哈希技巧。选定一种策略，并在训练时与服务时保持完全一致。

---

## 12. 常见错误

1. **把原始整数 id 直接送进线性层。** 该层会把 id 5 当成 id 1 的五倍。请使用嵌入查找。

2. **评判未训练的邻居。** 随机行会产生随机朋友。先训练。

3. **在余弦排序之前忘记归一化。** 实验在 `cosine_similarity_matrix` 内部做归一化。

4. **让虚词主导语料。** 枢纽词元会扭曲几何。检查句子模板。

5. **在合成生成器里混入家族，却仍期望干净的簇。** 训练数据定义了相似度。

6. **使用 `float` id。** 转换成 `long`。

7. **把词表不同的模型当成行已经对齐来比较。** 第 3 行是 `wolf`，只因为本实验列表的顺序。

8. **忽略填充行。** 如果 pad 参与 skip-gram 配对，它会变成一个假邻居。除非你有意建模它，否则把 pad 排除在配对构造之外。

9. **期望下一物品准确率接近 1.0。** 三个后继都有效。阅读 top-3 的家族归属。

10. **在解码器矩阵上评估余弦，却报告输入表邻居。** 选定一张矩阵并点名它。

11. **把 PCA 当作唯一的质量检查。** 始终为几个查询词元打印邻居。

12. **用窗口 0 训练。** 窗口为零不会产生任何配对。实验使用窗口 2。

---

## 13. 迷你参考卡

```text
table:        E shape (V, D)
lookup:       vectors = E[ids]
cosine:       dot(u, v) / (||u|| ||v||)
neighbors:    highest cosine, excluding the query itself
skip-gram:    center predicts context inside a window
lab V, D:     15, 8
lab window:   2
success:      cat near dog; cat far from car
next-item:    top-3 stay inside the family
```

ASCII 流水线：

```text
sentence tokens
    -> ids
    -> skip-gram pairs (center, context)
    -> Embedding + Linear decoder
    -> cross-entropy
    -> trained rows
    -> cosine neighbors and heatmap
```

---

## 14. 练习

1. 按实验词表顺序，写出 `bus` 的独热向量。

2. 手算 `[1, 0, 0]` 与 `[1, 1, 0]` 之间的余弦相似度。

3. 把 `EMBED_DIM` 从 8 改成 2。家族邻居还能保住吗？检查 PCA 图。

4. 把 `WINDOW` 从 2 改成 1。描述邻居列表的变化。

5. 把句子模板 `the X a a Y` 加回生成器，重新运行，并报告 `cosine(cat, car)`。

6. 在训练后冻结 skip-gram 表，并在冻结行之上拟合一个新的下一物品头。

7. 实现 CBOW：对上下文嵌入取平均，并预测中心词元。

8. 测量家族内平均余弦与跨家族平均余弦。报告差距。

9. 从邻居搜索中去掉 L2 归一化，改按原始点积排序。顶部邻居会变吗？

10. 加入一个 `<unk>` 词元，并在评估时把一个动物名替换成 `<unk>`。会出现哪些最近邻？

11. 对句子 `cat dog wolf fox`、窗口为 2，统计 skip-gram 配对数量。

12. 解释为什么长度为 V 的独热表是嵌入的一种特例：其行固定且彼此正交。

---

## 15. 小结

离散词元通过嵌入表变成神经网络输入：每个 id 选出一行稠密向量。余弦相似度按方向比较这些行。当词元共享附近上下文时，skip-gram 训练把它们拉到一起。在实验的合成目录上，动物、车辆和食物形成分开的邻域，下一物品头则预测同家族后继。

嵌入供给 RNN、LSTM、注意力层和 Transformer。它们回答身份。它们本身并不回答哪一个记忆槽与查询匹配。第 17 章把软注意力介绍为对一组向量的可微查找。

## 通向第 17 章

```mermaid
flowchart LR
  emb[第 16 章词元向量] --> keys[记忆中的键与值]
  keys --> attn[第 17 章软注意力]
  attn --> qkv[单头 QKV 检索]
```

请记住余弦相似度。注意力分数是另一种方式：把一个查询向量与一组键向量比较，再混合匹配到的值。
