# 第 06 章 — 损失函数与优化器

> 配套代码：`code/ch06_loss_and_optimizers/main.py`  
> 在仓库根目录运行：`python -m code.ch06_loss_and_optimizers.main`

第 05 章构建了一条训练流水线：小批量、一个 `nn.Module`、一种损失、一个优化器、验证，以及一个检查点。其中两块仍然值得更近地看一看。**损失**定义“错误”意味着什么。**优化器**决定在自动求导填入梯度之后，参数如何移动。改动其中任何一个，同一架构就可以走上不同的路径。

配套实验是一连串小型的全批量演示。全批量训练让比较容易阅读：每一步都看见整个玩具集合，因此曲线变化是因为损失或优化器变了。后面的章节会回到小批量。仪器保持不变。

## 学习目标

学完本章后，你应当能够：

- 为回归残差写出 MSE 和 MAE，并解释异常值如何拉动每一种拟合。
- 用 `BCEWithLogitsLoss` 训练二分类器，并且只在评估时把 logits 转成概率。
- 用 `CrossEntropyLoss` 训练多分类器，并展示它与作用在 `log_softmax` logits 上的 `NLLLoss` 一致。
- 在同一个小型 MLP 和同一份数据上对照 SGD 与 Adam。
- 应用 `StepLR` 调度，并从 `optimizer.param_groups` 读取学习率。
- 计算全局梯度 L2 范数，并用 `nn.utils.clip_grad_norm_` 裁剪它。
- 让 logits、目标和损失模块保持在每种损失所期望的形状和 dtype 上。
- 根据任务选择损失，再选择能让曲线下降的优化器和学习率。

## 如何运行实验

在仓库根目录、安装好 `requirements.txt` 之后：

```bash
python -m code.ch06_loss_and_optimizers.main
```

脚本为这次运行设定种子，打印六个演示，并在 `code/ch06_loss_and_optimizers/outputs/` 下写出曲线。请对照本章阅读控制台输出。

```mermaid
flowchart LR
  seed[set_seed] --> mse[MSE 对 MAE]
  mse --> bce[带 logits 的二分类 BCE]
  bce --> ce[交叉熵对 NLL]
  ce --> opt[SGD 对 Adam]
  opt --> sched[StepLR 调度]
  sched --> clip[梯度裁剪]
```

## 动机：更新规则有两项工作

一次训练步骤总是看起来像这样：

```text
prediction = model(x)
loss_value = loss(prediction, target)
loss_value.backward()
optimizer.step()
```

模型决定什么可以被表示。损失决定哪些错误是昂贵的。优化器决定在给定该损失梯度时，要移动多远。

```text
同样的数据，同样的模型
        |
        +-- MSE  --> 一条拟合直线
        +-- MAE  --> 另一条拟合直线
        |
        +-- SGD  --> 一条损失曲线
        +-- Adam --> 另一条损失曲线
```

```mermaid
flowchart TD
  task{目标是什么？}
  task -->|连续数字| reg[MSE 或 MAE]
  task -->|两个类别| bce[带 logits 的 BCE]
  task -->|三个或更多类别| ce[交叉熵]
  reg --> opt{如何步进？}
  bce --> opt
  ce --> opt
  opt --> sgd[SGD]
  opt --> adam[Adam]
  sgd --> extra[可选的调度与裁剪]
  adam --> extra
```

如果损失与任务不匹配，一条下降的曲线仍然可能是错误的胜利。如果优化器或学习率匹配得很差，正确的损失也可能停滞或爆炸。本章用小型、可检查的例子训练这两种判断。

## 核心概念

### 残差、MSE 与 MAE

回归残差是 `pred - target`。两种常见的归约把残差向量变成一个标量。

**均方误差**

```text
MSE = mean( (pred - target)^2 )
```

**平均绝对误差**

```text
MAE = mean( |pred - target| )
```

平方让残差 4 贡献 16，而残差 1 贡献 1。绝对误差让这些贡献变成 4 和 1。因此 MSE 把更多注意力花在最差的失误上。MAE 更均匀地对待每一单位误差。

```text
残差         |r|     r^2
    0.2      0.2     0.04
    1.0      1.0     1.00
    4.0      4.0    16.00
```

```mermaid
flowchart TD
  pred[预测] --> res[残差]
  tgt[目标] --> res
  res --> mae[取绝对值，再平均]
  res --> mse[先平方，再平均]
  mse --> pull[大失误主导]
  mae --> even[失误按线性计入]
```

实验构建一条直线 `y = 1.8 x - 0.4` 加上很小的噪声，然后把 120 个点中的 10 个踢开若干单位。那些异常值就是教学装置。MSE 拟合愿意朝它们倾斜，因为它们的平方残差巨大。MAE 拟合更愿意留在大多数普通点旁边。

一次带种子的运行打印了：

```text
MSE fit: w=1.758  b=-0.471  (true w=1.8, b=-0.4)
MAE fit: w=1.813  b=-0.437
final MSE-loss value=1.6149  final MAE-loss value=0.5198
```

两个最终损失值彼此不可比：一个是均方，另一个是平均绝对误差。把每一种拟合与真实斜率和截距比较，并查看散点图 `mse_fit.png` 和 `mae_fit.png`。在这次带种子的抽样上，MAE 斜率更接近 `1.8`。如果你的异常值碰巧落在不同位置，后面的表可能把这个排名反过来。耐久的课是机制。

```text
MSE 直线，卡通

  y |  o                 o  异常值
    |     *  *  *
    |  *           *          拟合直线被抬向异常值
    |                 o
    +---------------------- x

MAE 直线，卡通

  y |  o                 o
    |     *  *  *
    |  *           *          拟合直线留在条带里
    |
    +---------------------- x
```

PyTorch 名称：

| 数学 | 模块 | 说明 |
|------|------|------|
| MSE | `nn.MSELoss()` | 默认归约是 mean |
| MAE | `nn.L1Loss()` | L1 是绝对误差的名称 |

`fit_linear_torch` 使用 `nn.Linear(1, 1)` 和 SGD。输入和目标被 unsqueeze 成形状 `(n, 1)`，好让线性层和损失看见匹配的列。MSE 运行使用学习率 `0.08`。MAE 运行使用 `0.05`，步长略小，因为绝对误差梯度不会随残差变小而缩小。

### 二分类与带 logits 的 BCE

二分类器可以为每个样本发出一个 logit。逻辑 sigmoid 把那个 logit 变成概率：

```text
p = 1 / (1 + exp(-logit))
```

二元交叉熵随后把 `p` 与 `{0, 1}` 中的目标比较：

```text
BCE = - [ y log p + (1 - y) log (1 - p) ]
```

`nn.BCEWithLogitsLoss` 接收 **logit**，在内部施加数值稳定的 sigmoid，并返回 BCE。这就是实验使用的模块。把你已经通过 sigmoid 的概率喂给它，会把挤压施加两次。

```mermaid
flowchart LR
  x[二维特征] --> lin[Linear 2 到 1]
  lin --> logit[logit]
  logit --> loss[BCEWithLogitsLoss]
  y[目标 0 或 1] --> loss
  logit --> sig[评估时 sigmoid]
  sig --> acc[阈值 0.5]
```

`train_binary_bce` 构建两团高斯斑块，训练 `nn.Linear(2, 1)` 共 80 步，然后在把 sigmoid 概率以 0.5 为阈值之后报告准确率。一次带种子的运行打印了：

```text
binary accuracy after 80 steps: 0.985
```

```text
logit     sigmoid     若阈值为 0.5 的类别
 -4.0      0.018       0
  0.0      0.500       1   （实验中的边界约定是 >= 0.5）
  3.2      0.961       1
```

这个损失的形状规则：

```text
logits: (B,) or (B, 1)
targets: same shape, float32, values 0.0 or 1.0
```

实验把线性输出从 `(B, 1)` 挤成 `(B,)`，并把 `y` 保持为零和一组成的浮点向量。整数标签属于 `CrossEntropyLoss`。混用这两种约定，是第一周常见的错误。

### 多分类交叉熵与 NLL 恒等式

多分类模型为每个类别发出一个 logit。Softmax 把 logit 向量变成总和为 1 的概率向量。交叉熵是分配给真实类别的概率的负对数：

```text
p = softmax(logits)
CE = - log p[true_class]
```

`nn.CrossEntropyLoss` 期望形状为 `(B, C)` 的 logits 和形状为 `(B,)` 的整数标签。它在内部施加 log-softmax。

同一个数字可以写成两步：

```text
log_probs = log_softmax(logits, dim=1)
loss = NLLLoss(log_probs, labels)
```

实验用 `CrossEntropyLoss` 训练，然后在训练之后同时评估 `CE` 和 `NLLLoss(log_softmax(logits))`。一次带种子的运行打印了：

```text
after training: CE=0.275470  NLL(log_softmax)=0.275470
multiclass accuracy=0.946  matching NLL=0.2755
```

两个值在打印出的位数上一致。那个恒等式，就是检查你是否理解 `CrossEntropyLoss` 计算什么的方法。

```mermaid
flowchart TD
  logits["logits (B, 3)"] --> ce[CrossEntropyLoss]
  labels["labels (B,) int64"] --> ce
  logits --> lsm[log_softmax dim=1]
  lsm --> nll[NLLLoss]
  labels --> nll
  ce --> same[同一个标量]
  nll --> same
```

```text
一个样本，三个类别

logits:     [ 2.0,  0.5, -1.0]
softmax:    [ 0.79, 0.18, 0.04]     示意
真实类别：  0
CE:         -log(0.79) ≈ 0.24
```

不要在 `CrossEntropyLoss` 前面放一层 softmax。除非你有意使用另一套 API，否则不要传入独热浮点标签。实验的 `make_multiclass_blobs` 返回 `{0, 1, 2}` 中的整数标签。

### SGD：逆着梯度迈步

本书使用的随机梯度下降形式，按下面的方式更新每个参数：

```text
param <- param - lr * param.grad
```

实验的 `torch.optim.SGD(model.parameters(), lr=lr)` 做的正是这件事，没有动量。学习率 `lr` 是步长。太小，曲线就会爬行。太大，损失就会振荡或爬升。

```text
损失
  | *
  |  *
  |    *
  |      **
  |        ****
  +---------------- 步     健康的 SGD

损失
  | *     *
  |   * *   *
  |  *   *    *              学习率过大
  +---------------- 步
```

SGD 容易推理，因为更新就是梯度本身，再乘以 `lr`。特征尺度、损失尺度和批量大小都会改变典型梯度幅度，因此有用的学习率会随那些选择而改变。第 07 章会在一张混合单位的回归表上展示这种依赖。

### Adam：按参数自适应的步长

Adam 为每个参数保持两个滑动平均：近期梯度的均值，以及近期平方梯度的均值。更新会除以第二个平均的平方根，因此历史上梯度较大的参数迈出相对更小的步，梯度较小的参数迈出相对更大的步。

```text
SGD:   step = lr * grad
Adam:  step ≈ lr * mean(grad) / (sqrt(mean(grad^2)) + eps)
```

```mermaid
flowchart TD
  g[梯度] --> m[g 的滑动均值]
  g --> v[g 平方的滑动均值]
  m --> upd[自适应更新]
  v --> upd
  lr[学习率] --> upd
  upd --> p[参数]
```

实验在同一批多分类斑块上把同一个 `TinyClassifier` 训练两次：两个输入，隐藏宽度 16，`Tanh`，三个 logits。SGD 使用 `lr=0.08`。Adam 使用 `lr=0.05`。一次带种子的运行打印了：

```text
SGD  start=1.1963  end=0.3619
Adam start=1.0950  end=0.0739
```

经过 40 个全批量 epoch 之后，Adam 到达了更低的训练交叉熵。这个结果在小型 MLP 上很常见，但并不是定律。在更大的网络上，Adam 的默认学习率常常接近 `1e-3`；实验使用更大的速率，因为玩具问题很小，epoch 预算也很短。始终把学习率当作优化器选择的一部分。

Adam 还存储优化器状态：那两个滑动平均。第 05 章出于这个原因在检查点里保存了 `optim_state`。一次没有那些缓冲区的 Adam 恢复运行，在最初几步里是另一个优化器。

### 学习率调度

调度在训练期间改变学习率。一种常见模式以较大速率开始，好让模型快速移动，然后降低速率，好让后面的步骤能够安定下来。

实验使用 `StepLR`：

```python
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
```

每 10 个 epoch，学习率乘以 `0.5`。初始速率是 `0.12`。实验在 `scheduler.step()` **之前**记录速率，因此打印出的值是那个 epoch 所使用的速率：

```text
epoch 01  lr=0.1200  loss=1.3136
epoch 10  lr=0.1200  loss=0.5771
epoch 11  lr=0.0600  loss=0.5428
epoch 20  lr=0.0600  loss=0.4292
epoch 21  lr=0.0300  loss=0.4195
epoch 30  lr=0.0300  loss=0.3809
epoch 31  lr=0.0150  loss=0.3771
epoch 40  lr=0.0150  loss=0.3608
```

```text
lr
  | ****
  |     ****
  |         ****
  |             ****
  +---------------- epoch
    1    11   21   31
```

```mermaid
flowchart LR
  ep[Epoch 更新] --> rec[记录当前 lr]
  rec --> step[scheduler.step]
  step --> next[下一个 epoch 使用新的 lr]
```

在本实验中，每个 epoch 调用一次 `scheduler.step()`，并且放在优化器步进之后。如果每个批次都调用它，速率会下降得过快。记录日志时，从 `opt.param_groups[0]["lr"]` 读取当前速率。

`schedule_loss.png` 和 `schedule_lr.png` 应当放在一起读。学习率下降常常表现为更安静的损失曲线。

### 梯度裁剪

有时一个批次会产生巨大的梯度。优化器随后迈出巨大的一步，下一步损失就会爆炸。裁剪在全局范数超过上限时重新缩放梯度：

```text
if ||g|| > max_norm:
    g <- g * (max_norm / ||g||)
```

方向保持不变。长度变成 `max_norm`。

实验的 `gradient_l2_norm` 遍历每一个参数，把它的梯度条目平方后求和，再开平方。`grad_clip_demo` 构建一个故意陡峭的问题：输入放大 8 倍，MSE，SGD 且 `lr=0.35`。它记录原始范数，裁剪到 `max_norm=1.0`，记录裁剪后的范数，然后步进。

一次带种子的运行打印了：

```text
raw grad norms:     [54.431, 83.351, 54.465, 83.317, 54.497, 83.286, 54.529, 83.255, 54.558, 83.226, 54.587, 83.199]
clipped grad norms: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

每一个原始范数都远高于 1，因此每一个裁剪后的范数都落在上限上。

```text
原始范数     裁剪后范数
  54.4    ->    1.0
  83.4    ->    1.0
   0.4    ->    0.4     （裁剪会让小梯度保持不变）
```

```mermaid
flowchart TD
  bwd[loss.backward] --> raw[测量原始 L2 范数]
  raw --> clip["clip_grad_norm_(params, 1.0)"]
  clip --> after[测量裁剪后范数]
  after --> step[optimizer.step]
```

把裁剪放在 `backward` **之后**、`optimizer.step` **之前**。在步进之后裁剪就太晚了。实验的调用是：

```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
```

裁剪是一条安全护栏。它并不能替代合理的学习率或缩放后的输入。如果每一步都撞上上限，先问一问原始范数为什么这么大。

## 完整示例：走一遍实验

打开 `code/ch06_loss_and_optimizers/main.py`，放在本节旁边。

### 步骤 1 — 种子与全批量说明

`main` 调用 `set_seed(42)` 并打印 `BATCH_NOTE`。本实验中的每一次比较，每一步都使用整个玩具集合。这个选择从曲线中去掉了小批量噪声。

### 步骤 2 — MSE 对 MAE

`make_regression_with_outliers` 把 `x` 和 `y` 作为 `float32` 向量返回。两次调用 `fit_linear_torch` 训练分开的 `nn.Linear(1, 1)` 模型。该函数返回学到的权重、偏置和损失历史。实验随后画出一条稠密的 `x_line`，并把每条拟合直线叠在散点上。另外两张图展示训练曲线。MSE 和 MAE 曲线使用不同的纵轴单位；请各自对照自身来读。

### 步骤 3 — 二分类 BCE

`train_binary_bce` 构造斑块、一个线性模型、`BCEWithLogitsLoss` 和 SGD。80 步之后它报告准确率。随着两团斑块分开，`bce_curve.png` 应当朝很小的损失下降。

### 步骤 4 — 交叉熵恒等式

`train_multiclass_ce` 用 `CrossEntropyLoss` 训练 `nn.Linear(2, 3)`。训练之后它并排打印 CE 和 NLL。如果这两个数字曾经不一致，评估路径就错误地施加了 softmax 或 log-softmax。

### 步骤 5 — SGD 对 Adam

`train_with_optimizer` 为每个名称重建斑块和一个全新的 `TinyClassifier`。重建很重要：只有两次运行都从新初始化的模型和同一份带种子数据开始，比较才公平。打印出的起始损失略有不同，因为 SGD 和 Adam 运行各自构造自己的模型，而全局种子已经被更早的演示消耗过。请阅读结束损失和两份曲线文件。

### 步骤 6 — StepLR

`train_with_schedule` 打印选定的 epoch，好让你看见速率在第 11、21 和 31 个 epoch 减半。把那些打印与 `schedule_lr.png` 对照确认。

### 步骤 7 — 裁剪

`grad_clip_demo` 返回两个长度为 12 的列表。实验打印两个列表，并写出 `grad_raw.png` 和 `grad_clipped.png`。在这个陡峭玩具上，裁剪后的曲线应当是一条停在 1.0 的平线。

### 实验写出的图像

| 文件 | 展示内容 |
|------|----------|
| `mse_fit.png` | 散点加上 MSE 直线 |
| `mae_fit.png` | 散点加上 MAE 直线 |
| `mse_curve.png` | MSE 对步数 |
| `mae_curve.png` | MAE 对步数 |
| `bce_curve.png` | 二分类损失对步数 |
| `ce_curve.png` | 多分类交叉熵对步数 |
| `sgd_curve.png` | 用 SGD 训练的 TinyClassifier |
| `adam_curve.png` | 用 Adam 训练的 TinyClassifier |
| `schedule_loss.png` | StepLR 下的损失 |
| `schedule_lr.png` | StepLR 下的学习率 |
| `grad_raw.png` | 原始梯度范数 |
| `grad_clipped.png` | 裁剪后的范数 |

### 形状日记

```text
regression x, y          (120,) then unsqueeze to (120, 1)
binary features          (200, 2)
binary logits            (200,)
binary targets           (200,) float 0/1
multiclass features      (240, 2)
multiclass logits        (240, 3)
multiclass labels        (240,) int64
TinyClassifier hidden    (240, 16)
```

## 在新任务上选择仪器

```mermaid
flowchart TD
  start[新的有监督任务] --> kind{目标类型}
  kind -->|实数| out{异常值是否主导？}
  out -->|是，尝试稳健拟合| mae[MAE]
  out -->|否，或平方代价| mse[MSE]
  kind -->|两个类别，一个 logit| bce[BCEWithLogitsLoss]
  kind -->|C 个类别，C 个 logits| ce[CrossEntropyLoss]
  mae --> opt[从 Adam、适中 lr 开始]
  mse --> opt
  bce --> opt
  ce --> opt
  opt --> watch[观察曲线]
  watch --> sched[若后期训练抖动则加入调度]
  watch --> clip[若范数爆炸则加入裁剪]
```

一个实用顺序：

1. 让损失匹配目标。
2. 在一个批次上确认形状和 dtype。
3. 用保守的学习率训练，并绘制损失。
4. 如果曲线爬行，提高速率或更换优化器。
5. 如果曲线爆炸，降低速率、缩放输入，或裁剪。
6. 如果后期训练在一个良好区域附近来回跳动，衰减速率。

## 常见错误

**把 MSE 和 MAE 的最终损失当作共享单位来比较。**  
实验中的 `1.61` 和 `0.52` 是不同的归约。比较拟合、残差和图。

**在 `BCEWithLogitsLoss` 之前施加 sigmoid。**  
该模块已经包含稳定的 sigmoid。传入 logits。

**在 `CrossEntropyLoss` 之前施加 softmax。**  
该模块已经包含 log-softmax。传入 logits。

**给 BCE 整数目标，或给交叉熵浮点目标。**  
BCE 想要浮点 `0.0` / `1.0`。交叉熵想要 `int64` 类别索引。

**形状 `(B, 1)` 与 `(B,)` 不匹配。**  
做 squeeze 或 unsqueeze，使预测和目标匹配。一次无声的广播可以发明一个没有意义的损失。

**使用从另一种优化器复制来的同一个学习率。**  
`0.05` 的 Adam 和 `0.05` 的 SGD 是不同的步进规则。分别调它们。

**当调度是按 epoch 写的时候，每个批次都调用 `scheduler.step()`。**  
速率随后会比图标题所暗示的下降得快得多。

**在 `optimizer.step()` 之后裁剪。**  
巨大的更新已经发生。在 backward 之后、步进之前裁剪。

**在 SGD 和 Adam 之间忘记重建模型。**  
第二次运行会继承第一次运行的权重，比较就会失去意义。

**把下降的训练损失读成已经完成的模型。**  
本实验的演示是全批量训练曲线。第 05 章的验证协议仍然决定拟合是否泛化。

**把异常值留在指标里，然后责怪优化器。**  
如果十个点离开直线五个单位，即使对大多数点拟合得很好，MSE 仍会保持很大。检查散点。

一份简短的仪器审查：

```text
1. 损失匹配目标类型
2. 进入 CE 或带 logits 的 BCE 的是 logits，绝不是预先 softmax 过的概率
3. 预测和目标形状匹配
4. backward 之前 optimizer.zero_grad
5. 如果要裁剪，就在 backward 之后、step 之前裁剪
6. scheduler.step 按预期频率调用
7. 绘制曲线；不要信任单个最终数字
```

## 练习

1. **手算残差。** 对残差 `[0.5, -1.5, 4.0]`，手算 MAE 和 MSE。哪一种归约更大，为什么？

2. **异常值个数。** 把 `OUTLIER_COUNT` 从 10 改成 0，并重新运行演示 1。MSE 和 MAE 的斜率会靠得更近吗？

3. **MAE 学习率。** 分别用 `lr=0.08` 和 `lr=0.01` 训练 MAE 拟合。记录最终斜率和最后一次损失。

4. **两次 sigmoid。** 在 `train_binary_bce` 中，把 `torch.sigmoid(logits)` 传入 `BCEWithLogitsLoss`。描述曲线和准确率。

5. **两次 softmax。** 在 `train_multiclass_ce` 中，把 `softmax(logits)` 传入 `CrossEntropyLoss`。把打印出的 CE 与原始运行比较。

6. **没有 log 的 NLL。** 训练之后，对原始 logits 评估 `NLLLoss`。解释它与 CE 的不匹配。

7. **相同学习率。** 让 SGD 和 Adam 都以 `lr=0.05` 训练。记录起始和结束损失。排名改变了吗？

8. **StepLR 的 gamma。** 设置 `gamma=0.2` 并重新运行演示 5。写下第 1、11、21 和 31 个 epoch 的学习率。

9. **裁剪上限。** 把 `max_norm` 从 `1.0` 改成 `10.0`。如果有的话，哪些裁剪后的范数仍低于上限？

10. **裁剪位置。** 把 `clip_grad_norm_` 移到 `opt.step()` 之后，并再次打印原始范数。为什么那个位置没有用？

11. **动量。** 用 `torch.optim.SGD(..., momentum=0.9)` 重复 SGD 的 TinyClassifier 运行。把结束损失与普通 SGD 比较。

12. **仪器日志。** 对六个演示中的每一个，写一行：任务、损失、优化器、学习率，以及打印出的结果。

## 小结

损失定义一次错误的代价。MSE 对残差平方，并仔细听从异常值。MAE 使用绝对残差，并更贴近典型点。二分类器用 `BCEWithLogitsLoss` 在 logits 上训练。多分类器用 `CrossEntropyLoss` 在 logits 上训练，这与 `log_softmax` 之后的 `NLLLoss` 一致。

优化器把梯度变成一步。SGD 减去 `lr * grad`。Adam 用梯度矩的滑动平均重新缩放每个参数。像 `StepLR` 这样的调度按时间表降低速率。当一个陡峭批次否则会跳跃时，梯度裁剪给全局范数加上上限。

实验在小型全批量问题上让这些选择变得可见：两条回归直线、二分类准确率 `0.985`、匹配的 CE 和 NLL 值、在小型 MLP 上结束时低于 SGD 的 Adam 曲线、每十个 epoch 减半的学习率，以及接近 50 到 80 的原始梯度范数被裁剪压到 `1.0`。后面的章节保留这些仪器，并更换模型。

## 第 07 章预告：回归网络

第 07 章在一条真实的回归工作流上使用 MSE 和 MAE。一张温室表把三个混合尺度的输入映射到茎长。你将训练一个线性回归器和一个浅层 MLP，观察 SGD 在原始特征上挣扎，并在对预测做逆变换之后，用厘米报告 MSE、MAE 和 RMSE。

```mermaid
flowchart LR
  loss[第 06 章损失] --> reg[回归网络]
  opt[第 06 章优化器] --> reg
  reg --> scale[特征与目标缩放]
  scale --> metrics[留出 MAE 与 RMSE]
```

把 MSE 对 MAE 的散点图放在手边。第 07 章会用每一种损失训练一个 MLP，再用若干指标给两个模型打分。你用来训练的仪器和你报告的指标可以不同，报告应当说明这一点。
