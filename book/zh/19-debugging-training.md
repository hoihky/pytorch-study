# 第 19 章 — 调试训练

> 配套代码：`code/ch19_debugging_training/main.py`  
> 在仓库根目录运行：`python -m code.ch19_debugging_training.main`

前面各章把下降的损失当作正确写出的循环的通常结果。真实训练运行会以平常的方式失败。标签张量多留了一根轴。学习率大了两个数量级。一层 ReLU 的偏置负到每个隐藏单元都输出零。模型代码可以看起来整齐，数字却已经变坏。

本章把调试当作一种测量习惯。实验先在重叠的高斯斑点上训练健康基线，并记录损失、验证准确率、梯度范数和死 ReLU 比例。然后注入三种可修复的故障：形状不匹配、由 `BAD_LR = 8.0` 引起的 NaN，以及被破坏的第一层。每一种失败都用清单抓住、修复，并与健康运行比较。目标是一张你可以在后续模型上复用的分诊卡，包括第 18 章的 Transformer 和第 20 章的部署路径。

## 学习目标

学完本章后，你应当能够：

- 训练一个小型 MLP 基线，并记录损失、准确率、梯度范数和死 ReLU 比例的健康范围
- 陈述特征、标签、dtype 与类别范围的批次契约
- 在损失变成谜之前，检测二维标签和过短的特征行
- 识别由过大的学习率引起的爆炸或非有限损失
- 当损失或梯度范数变成非有限时停止运行
- 测量恰好为零的 ReLU 隐藏单元比例
- 解释为什么死掉的 ReLU 会缩小第一层梯度
- 修复每一种注入故障，并在同一验证划分上确认恢复
- 遵循一次只改一个因素的六步分诊卡
- 区分数据契约故障、优化故障与初始化故障

## 动机：安静的故障比崩溃更浪费时间

崩溃是响亮的。会广播的形状错误、慢慢变成 `nan` 的损失，或从不激活的隐藏层，看起来都像“模型很弱”。学生随后加宽网络、增加轮次，或重写架构。更便宜的动作是打印几个健康数字，并与一个已知能学会的小型基线比较。

```mermaid
flowchart TD
  run[训练运行看起来不对] --> base[与健康基线比较]
  base --> shapes[检查批次契约]
  shapes --> finite[检查损失与梯度是否有限]
  finite --> dead[检查死 ReLU 比例]
  dead --> one[改动一个因素]
  one --> rerun[从全新初始化重新训练]
```

实验的沙盒模型故意很小：

```text
Linear 6 -> 24, ReLU, Linear 24 -> 3
```

三类、六个特征、384 行训练、96 行验证。一次健康运行达到完美的验证准确率。这次成功就是参照。后面每个演示都对照它来评判。

## 把健康训练循环当作测量仪器

`TinyClassifier` 同时暴露 logits 和隐藏激活：

```python
def forward(self, x):
    hidden = self.act(self.fc1(x))
    return self.fc2(hidden)

def hidden_activations(self, x):
    return self.act(self.fc1(x))
```

额外方法存在，是为了让实验能在不改写前向传播的情况下测量死单元。

`make_synthetic_classification` 抽取三个高斯斑点。类别中心坐在一条线上，前两个特征接收一个小的、依赖类别的平移。斑点重叠到线性模型会吃力，而 24 单元的 ReLU MLP 可以把它们分开。

```text
class 0 blob     class 1 blob     class 2 blob
    ***              ***              ***
   *****            *****            *****
    ***              ***              ***
```

`tensor_health` 报告形状、有限性、最小值、最大值和均值。健康基线打印：

```text
x_train: shape=(384, 6) finite=True min=-3.3827 max=3.7414 mean=0.0439
y_train: shape=(384,) finite=True min=0.0000 max=2.0000 mean=0.9948
```

这两行已经检查了契约的很大一部分。特征是二维、6 列。标签是一维。标签值落在 `{0, 1, 2}`。特征有限，并且生活在温和的数值尺度上。

### 梯度全局范数

```python
def grad_global_norm(model):
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        total += float(param.grad.detach().pow(2).sum().item())
    return total ** 0.5
```

全局范数是全部参数上梯度条目平方和的平方根。健康运行把这个数字保持在 1 或更小的量级。突然跳到数百或数十亿，是步长或数值尺度出错的警告。

### 死 ReLU 比例

```python
hidden = model.hidden_activations(x)
dead = (hidden == 0).float().mean()
```

ReLU 对非正预激活输出精确的零。中等的零比例是正常的：ReLU 本来就会关掉一些单元。接近 1.0 的比例意味着隐藏层已经沉默。

```mermaid
flowchart LR
  x[特征] --> fc1[线性层]
  fc1 --> z[预激活]
  z --> relu[ReLU]
  relu --> h[隐藏]
  h --> fc2[线性层]
  fc2 --> logits[3 个 logits]
  h --> dead["零的比例"]
```

## 批次契约

`assert_batch_contract` 把静默错误变成可读错误：

```python
if xb.ndim != 2:
    raise ValueError(...)
if xb.shape[1] != n_features:
    raise ValueError(...)
if yb.ndim != 1:
    raise ValueError(...)
if yb.dtype not in (torch.int64, torch.long):
    raise ValueError(...)
if int(yb.min()) < 0 or int(yb.max()) >= n_classes:
    raise ValueError(...)
```

| 检查 | 健康取值 | 常见故障 |
|-------|---------------|------------|
| 特征秩 | 2 | 缺少批次轴，或图像没有展平 |
| 特征宽度 | 6 | 丢掉的列，或改变了宽度的缩放器 |
| 标签秩 | 1 | 标签仍是 `(batch, 1)` |
| 标签 dtype | int64 | 标签存成浮点 |
| 标签范围 | 0 .. 2 | 从 1 开始的类别 id，或一个游离的 `-1` |

`CrossEntropyLoss` 期望 logits 为 `(batch, classes)`、标签为 `(batch,)`。二维标签是为回归损失给目标加维的代码常见遗留。

当 `check_contract=True` 时，训练循环在每个批次上调用契约检查。健康路径保持该标志开启。生产循环可以在开发期间保留同一套断言的更便宜版本，只在数据流水线稳定之后再去掉它们。

## 演示 0：健康基线

基线使用 SGD，`HEALTHY_LR = 0.05`，训练 18 轮。一次有代表性的 CPU 运行报告：

```text
=== Demo 0: healthy baseline ===
  epoch 01  train_loss=0.8356  val_acc=0.677  grad_norm=0.7368  dead_relu=0.571  nan=False
  epoch 02  train_loss=0.5173  val_acc=0.865  grad_norm=0.4760  dead_relu=0.572  nan=False
  epoch 03  train_loss=0.4081  val_acc=0.948  grad_norm=0.3253  dead_relu=0.569  nan=False
  epoch 05  train_loss=0.2918  val_acc=0.990  grad_norm=0.2427  dead_relu=0.565  nan=False
  epoch 07  train_loss=0.2182  val_acc=1.000  grad_norm=0.3293  dead_relu=0.562  nan=False
  epoch 18  train_loss=0.0697  val_acc=1.000  grad_norm=0.1237  dead_relu=0.543  nan=False
```

阅读健康范围：

| 量 | 健康观察 |
|----------|---------------------|
| 训练损失 | 从 0.84 降到 0.07 |
| 验证准确率 | 从 0.677 升到 1.000 |
| 梯度范数 | 保持在 1 以下，常常在 0.1 到 0.7 附近 |
| 死 ReLU | 大约 0.54 到 0.57 |
| nan 标志 | False |

这次运行里，死 ReLU 比例接近 0.55 **并不是**失败。探测批次上大约一半隐藏输出为零，模型仍然在学。后面的破坏演示把比例推到 1.000。因此清单使用宽松阈值 `dead_frac < 0.85`，而不是要求每个单元都保持活跃。

```text
healthy val acc
1.00 |        ***********
0.68 | *
     +------------------ epoch
      1  3  5         18
```

清单打印：

```text
--- Checklist: healthy baseline ---
  [PASS] loss finite: last=0.0697
  [PASS] val accuracy rising: 0.677 -> 1.000
  [PASS] dead ReLU modest: dead_frac=0.543
  [PASS] eval finite: val_loss=0.0635
```

`healthy_loss.png` 和 `healthy_acc.png` 保存这些曲线。把这些图放在任何后来失败的运行旁边。

```mermaid
sequenceDiagram
  participant Loop
  participant Contract
  participant Model
  participant Health
  Loop->>Contract: 断言批次形状与 dtype
  Loop->>Model: 前向、损失、反向
  Loop->>Health: 梯度范数与有限性检查
  Loop->>Model: SGD 步进
  Loop->>Health: 验证准确率与死 ReLU 比例
```

## 演示 1：形状不匹配

形状演示构造一个健康批次和两个损坏变体：

```python
yb_bad = yb_ok.unsqueeze(1)       # [batch, 1] instead of [batch]
xb_bad = xb[:, : N_FEATURES - 2]  # drop two columns
```

健康契约打印：

```text
Healthy contract:
  xb=(32, 6) yb=(32,) logits will be [batch, 3]
```

故障 A 把标签保持为列向量：

```text
Bug A — labels kept as a column vector:
  yb_bad=(32, 1) dtype=torch.int64
  detected: ValueError: class labels must be rank-1 [batch], got shape (32, 1)
```

故障 B 丢掉两列特征：

```text
Bug B — feature width does not match Linear.in_features:
  xb_bad=(32, 4)
  detected: ValueError: expected 6 features, got 4
```

契约检查在令人困惑的损失错误之前抓住这两种故障。修复压缩标签并恢复原来的特征宽度：

```text
Fix: squeeze labels to rank-1 and keep the original feature width.
  repaired logits=(32, 3) y=(32,) loss=1.1782
```

```text
--- Checklist: shape mismatch ---
  [PASS] column labels rejected: rank-2 targets are illegal for CrossEntropyLoss
  [PASS] short feature rows rejected: Linear expects in_features columns
  [PASS] repair restores contract: loss after fix=1.1782
```

```mermaid
flowchart TD
  batch[进入的批次] --> rank{y 的秩为 1？}
  rank -->|否| errA[拒绝列标签]
  rank -->|是| width{x 宽度为 6？}
  width -->|否| errB[拒绝过短行]
  width -->|是| fwd[前向与损失]
```

如果关掉契约检查，`Linear` 会在过短行上报错，而 `CrossEntropyLoss` 会报错或按版本和形状错误处理列标签。实验的断言用同一套词汇给出同样的诊断。

### 并不总会崩溃的广播陷阱

有些形状故障从不报错。形状 `(batch, 1)` 的预测减去形状 `(batch,)` 的目标，可以广播成 `(batch, batch)`。损失变成一个数字，而这个数字描述的是错误的残差。当标签保持一维、logits 保持二维时，分类更安全。在第一次反向之前打印全部四个形状：

```text
xb, yb, logits, loss inputs
```

## 演示 2：过大的学习率引起的 NaN

健康 SGD 速率是 `0.05`。故障演示使用 `BAD_LR = 8.0`，大了 160 倍。一次有代表性的运行报告：

```text
=== Demo 2: NaN / explosion from oversized learning rate ===
Using BAD_LR=8.0 (healthy reference is 0.05)
  epoch 01  train_loss=4914969684003667312640.0000  val_acc=0.333  grad_norm=577201098006.1683  dead_relu=0.689  nan=False
  epoch 02  train_loss=nan  val_acc=0.510  grad_norm=5971439388985439232.0000  dead_relu=0.782  nan=True
  stopping early: non-finite loss or gradient
```

第 1 轮已经显示爆炸。损失大约是 `4.9e21`。梯度范数大约是 `5.8e11`。验证准确率是 0.333，对三类来说就是随机猜测。第 2 轮产生非有限损失，循环停止。

```text
healthy grad norm   ~ 0.1 to 0.7
bad-LR grad norm    ~ 1e11 and then worse
healthy loss        < 1 after epoch 1
bad-LR loss         astronomical, then nan
```

`train_one_epoch` 把非有限损失或梯度当作停止条件：

```python
if not torch.isfinite(loss):
    nan_seen = True
    losses.append(float("nan"))
    break
...
if not np.isfinite(last_grad):
    nan_seen = True
    losses.append(float("nan"))
    break
```

提前停止让日志保持可读。在 NaN 之后继续，通常会把参数填满 NaN，并使后面每一次打印都失去用处。

修复从一个**全新**的 `TinyClassifier` 开始，并用健康学习率重新训练：

```text
Fix: restore a sane learning rate and retrain from a fresh init.
  epoch 01  train_loss=0.8790  val_acc=0.656  grad_norm=0.8546  dead_relu=0.525  nan=False
  epoch 08  train_loss=0.2227  val_acc=1.000  grad_norm=0.2210  dead_relu=0.500  nan=False
```

```text
--- Checklist: NaN / bad learning rate ---
  [PASS] bad LR destabilized training: last_loss=nan
  [PASS] repaired loss finite: last=0.2227
  [PASS] repaired accuracy usable: val_acc=1.000
```

全新初始化很重要。爆炸之后，旧参数可能已经非有限。在已经毁掉的模型上降低学习率，并不能恢复健康起点。

`bad_lr_loss.png` 把非有限损失画成 0，好让 Matplotlib 仍能画出曲线。把打印出的 `nan=True` 标志与那张图一起阅读。画出的零是替身，不是真正的零损失。

```mermaid
flowchart TD
  lr[学习率] --> step[SGD 步进]
  step --> mag{损失与梯度有限？}
  mag -->|是| next[继续]
  mag -->|否| stop[提前停止]
  stop --> fresh[新模型]
  fresh --> sane[健康学习率]
```

### NaN 的其他来源

过大的学习率是实验选定的原因。其他常见原因包括：

- 非有限输入
- 缩放时除以零标准差
- 对非正值取 `log`
- 循环状态爆炸
- 混合精度溢出

检测习惯保持不变：断言有限性，记录梯度范数，并与健康基线比较。

## 演示 3：死掉的 ReLU 单元

`force_dead_relu` 破坏第一层：

```python
model.fc1.bias.fill_(-12.0)
model.fc1.weight.mul_(0.05)
```

偏置远远低于零。权重被缩小。对实验尺度上的输入，几乎每一个预激活都是负的，因此 ReLU 输出零。

```text
Dead ReLU fraction immediately after sabotage: 1.000
```

一次有代表性的被破坏运行：

```text
  epoch 01  train_loss=1.0993  val_acc=0.354  grad_norm=0.2433  dead_relu=1.000  nan=False
  epoch 02  train_loss=1.0990  val_acc=0.312  grad_norm=0.1529  dead_relu=1.000  nan=False
  epoch 08  train_loss=1.0991  val_acc=0.312  grad_norm=0.1832  dead_relu=1.000  nan=False
```

损失停在 `log(3) ≈ 1.099` 附近，也就是三类随机猜测的交叉熵。验证准确率降到 0.312。死比例保持 1.000。学习率是健康的，损失是有限的。这次运行因为另一个原因停滞。

```text
ReLU'(z) = 0  when z <= 0
```

如果每个隐藏单元都关闭，第一层权重几乎收不到穿过这些单元的有用梯度。第二层看到的是零隐藏向量，只能把偏置调向类别先验。训练无法救活从未离开零区域的单元。

```text
dead ReLU fraction
1.00 | sabotaged ********
0.55 | healthy   ********
0.00 |
     +------------------ epoch
```

修复构造一个使用默认 `Linear` 初始化的全新分类器：

```text
Fix: re-initialize with default Linear init and a modest bias.
Dead ReLU fraction after fresh init: 0.517
  epoch 01  train_loss=0.8350  val_acc=0.906  grad_norm=0.7943  dead_relu=0.530  nan=False
  epoch 08  train_loss=0.1898  val_acc=1.000  grad_norm=0.1600  dead_relu=0.515  nan=False
```

```text
--- Checklist: dead ReLU ---
  [PASS] sabotage created dead units: dead_frac=1.000
  [PASS] stalled or weak accuracy: val_acc=0.312
  [PASS] fresh init revived units: dead_frac=0.517
  [PASS] repaired accuracy recovered: 0.312 -> 1.000
```

`dead_relu_frac.png`、`dead_relu_loss.png` 和 `repaired_relu_acc.png` 保存破坏与修复曲线。

```mermaid
flowchart TD
  init[初始化] --> pre[预激活]
  pre --> relu{许多 z <= 0？}
  relu -->|中等| ok[健康的稀疏 ReLU]
  relu -->|几乎全部| dead[死掉的隐藏层]
  dead --> stall[损失接近随机猜测]
  stall --> fresh[全新默认初始化]
```

### 死单元与健康稀疏

ReLU 网络常常有许多零。健康基线生活在 0.55 附近。诊断问题是：比例是否极端，**并且**准确率是否卡住。零比例很高但准确率在上升，可以是平常的稀疏。比例为 1.000 且准确率停在随机猜测，才是死层。

Leaky ReLU 和 GELU 减轻死单元失败模式，因为它们在负侧保留非零斜率。实验停留在 ReLU，好让失败容易测量。

## 实验代码逐步导读

把 `code/ch19_debugging_training/main.py` 打开在本节旁边。`main()` 构造斑点数据集，从训练中分出验证，并按顺序运行四个演示。设备辅助函数以 `prefer_cuda=False` 调用，因此调试实验停留在 CPU 上。

### 数据划分

```text
train=(384, 6) val=(96, 6) classes=3
```

打乱后的前 96 行成为验证。其余 384 行成为训练。每一个重新训练的演示都使用同一划分。

### 演示顺序

1. 健康基线，18 轮
2. 形状不匹配，不需要完整重新训练
3. 糟糕学习率，然后修复 8 轮
4. 死 ReLU，然后修复 8 轮
5. 分诊卡

健康基线有意放在第一。没有它，0.54 的死 ReLU 比例会看起来吓人，0.7 的梯度范数也没有参照。

### 实验写出的图像

- `healthy_loss.png`、`healthy_acc.png`
- `bad_lr_loss.png`、`repaired_lr_loss.png`
- `dead_relu_frac.png`、`dead_relu_loss.png`、`repaired_relu_acc.png`

## 分诊卡

实验结束时打印这张卡：

```text
=== Training triage card ===
1. Print shapes of x, y, logits, and loss inputs before the first backward.
2. Assert finite loss, logits, and parameters after every epoch.
3. Log gradient global norm; sudden 10x jumps usually mean LR or scale trouble.
4. Measure dead ReLU fraction on a fixed probe batch.
5. Compare against a tiny healthy baseline before changing architecture.
6. Change one factor at a time: data contract, LR, init, then capacity.
```

```mermaid
flowchart LR
  s[形状] --> f[有限性检查]
  f --> g[梯度范数]
  g --> d[死 ReLU]
  d --> b[基线比较]
  b --> c[一次改一项]
```

按这个顺序使用这张卡。形状故障比架构搜索更便宜。有限性检查防止 NaN 日志浪费一个下午。梯度范数在准确率图变得无意义之前抓住爆炸。死单元比例抓住静默的隐藏层。基线告诉你在这个数据集上健康长什么样。一次只改一个因素，让下一次运行保持可解释。

### 损坏运行的第一个小时

```text
minute 0-10   print shapes, dtypes, min/max, class counts
minute 10-20  run one batch, print loss, logits, grad norm
minute 20-30  train two epochs of a tiny baseline
minute 30-40  compare the broken run with that baseline
minute 40-60  repair one suspected cause and re-run
```

如果小型基线学不会，数据集或损失契约是第一嫌疑。如果基线能学会而大模型学不会，去看学习率、初始化和容量。

## 优化器与模式说明

调试实验使用 SGD，好让学习率爆炸容易诱发。Adam 在速率巨大时也会发散。检测数字会变；分诊卡不变。

`evaluate` 调用 `model.eval()`。沙盒 MLP 没有 dropout，因此训练模式与评估模式目前一致。第 20 章加上 dropout，并展示为什么评估模式在推理时重要。

这里使用不带 `set_to_none=True` 的 `optimizer.zero_grad()`。只要发生在反向之前，两种形式都可以接受。把上一批次留下的梯度混进来是另一种故障：损失变得嘈杂，范数膨胀。如果一次运行看起来奇怪地不稳定，打印 `zero_grad` 是否运行过。

## 值得改动的超参数

| 名称 | 实验取值 | 你应当观察到什么 |
|------|-----------|-------------------------|
| `HEALTHY_LR` | 0.05 | 参照速率 |
| `BAD_LR` | 8.0 | 爆炸与 NaN |
| `DEAD_BIAS` | -12.0 | 完全死掉的 ReLU 层 |
| `HIDDEN` | 24 | 沙盒宽度 |
| `HEALTHY_EPOCHS` | 18 | 足以让基线达到 1.0 验证准确率 |
| `BUG_EPOCHS` | 8 | 足以看到停滞或修复 |
| 种子 | 42 | 斑点抽取与初始化 |

把 `BAD_LR = 0.5` 当作更温和的爆炸来试。把 `DEAD_BIAS = -2.0` 当作部分死单元情况来试。运行之前先预测清单标记。

## 常见错误与调试提示

**在打印形状之前改架构。**  
大多数第一次失败是契约失败。打印 `x`、`y` 和 logits。

**把任何高于 0.5 的死 ReLU 比例都当成致命。**  
健康基线生活在 0.55 附近。去找极端值加上停滞的准确率。

**在已经含有 NaN 的模型上降低学习率。**  
爆炸之后从全新初始化开始。

**把 NaN 损失画成零，并把图读成成功下降。**  
实验的糟糕学习率图使用那个替身。相信打印出的 `nan` 标志。

**因为前一章用过 MSE 就保留列标签。**  
`CrossEntropyLoss` 要的是一维类别索引。

**对类别 id 使用浮点标签。**  
转换成 `int64`。

**因为准确率还没崩，就忽略梯度范数的 10 倍跳跃。**  
糟糕学习率运行在第 1 轮就显示巨大范数，早于第 2 轮的 NaN。

**每次都在不同批次上测量死 ReLU。**  
使用固定探测批次，好让比例在各轮之间可比较。

**一次修复两种故障。**  
如果你同时改学习率和初始化，你将不知道哪一次修复起了作用。

**因为数据集看起来容易就跳过健康基线。**  
基线就是测量仪器。

**在死 ReLU 探测期间忘记 `model.eval()`。**  
辅助函数切换到评估、测量，并恢复训练模式。

**假定有限损失意味着运行健康。**  
死 ReLU 演示在准确率停在随机猜测时，仍保持接近 1.099 的有限损失。

一份简短调试清单：

```text
1. print x and y health reports
2. assert the batch contract on the first batch
3. train the healthy baseline and save its ranges
4. if a run fails, match the symptom to shape, NaN, or dead ReLU
5. repair one cause from a fresh init
6. re-run the same checklist and require PASS marks
```

## 练习

1. **契约操练。** 写出本实验中 `xb`、`yb` 和 `logits` 的期望形状与 dtype。然后为每条契约规则创建一个非法张量，并确认断言消息。

2. **压缩修复。** 从 `yb_bad` 开始，用 `squeeze` 产生合法标签张量。确认修复后的损失有限。

3. **学习率阶梯。** 分别用速率 `0.05`、`0.5` 和 `8.0` 训练。记录损失首次非有限的那一轮，或写下“无”。

4. **梯度范数警报。** 当 `grad_norm` 超过第 1 轮健康范数的 10 倍时加上打印。警报会在糟糕学习率运行上响起吗？

5. **部分死亡。** 设置 `DEAD_BIAS = -2.0`，并在训练前测量死比例。8 轮之内准确率还能恢复吗？

6. **Leaky 修复。** 用 LeakyReLU 替换 ReLU，并重复破坏。死或非活跃比例还会停在 1.000 吗？

7. **探测批次。** 在第一个训练批次和验证集上测量死 ReLU 比例。健康模型上这两个数字有多不同？

8. **先做基线。** 跳过演示 0，把健康运行中 0.54 的死比例解读为故障。写下这个错误结论，然后恢复基线比较。

9. **单因素日志。** 为一次修复保留三行日志：症状、单一改动、结果。用糟糕学习率演示作为例子。

10. **清单标记。** 重新运行实验，并抄下每一行 PASS/FAIL。如果你的机器上出现任何 FAIL，找出是哪一项测量移动了。

## 小结

调试训练是用一小撮测量去对照健康基线。实验的健康 MLP 把验证准确率从 0.677 推到 1.000，把梯度范数保持在 1 以下，并带着接近 0.55 的死 ReLU 比例生活。这些范围让后来的失败变得明显。

批次契约用可读错误抓住列标签和过短特征行。过大的学习率产生天文数字损失、巨大梯度范数，然后是 NaN；修复是一个全新模型和健康速率。被破坏的 ReLU 层产生 1.000 的死比例和随机猜测水平的准确率；修复是一次全新的默认初始化。

分诊卡给工作排序：形状、有限性、梯度范数、死单元、基线比较，以及一次只改一项。后面各章在保存模型、部署模型，或要求模型做决定时，复用同一张卡。

## 第 20 章预告：保存、推理与部署

一个健康的训练模型，只有在能被保存、重新加载，并用同一套预处理在新输入上运行时才有用。第 20 章训练一个带 dropout 的小型打分网络，写出包含 `state_dict` 以及训练集均值与标准差的检查点，在评估模式重新加载该检查点，并比较批次推理与单样本推理。

请记住调试习惯。部署故障常常是契约故障：遗忘的标准化、缺失的批次轴，或因为从未调用 `eval()` 而仍开着的 dropout。第 20 章把这些推理契约写清楚。
