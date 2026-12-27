# 第 05 章 — 机器学习训练与测试流水线

> 配套代码：`code/ch05_ml_pipeline/main.py`  
> 在仓库根目录运行：`python -m code.ch05_ml_pipeline.main`

第 04 章准备好了一张表：先拆分，用训练统计量缩放，再把行包起来，好让加载器发出小批量。本章把那些小批量变成一套完整的训练系统。模型成为 `nn.Module`。损失成为 `CrossEntropyLoss`。更新成为一次优化器步进。验证损失决定保留哪些权重。测试加载器一直关闭，直到那个选择被冻结。

配套实验在合成温室读数上训练一个小型分类器。每一行有六个数值特征。每个标签是三个气候胁迫类别之一。生成器是本书原创的。流水线才是你会为后面每一种架构复用的部分。

## 学习目标

学完本章后，你应当能够：

- 组装训练 / 验证 / 测试划分、仅用训练集的标准化器，以及三个带有正确打乱标志的 `DataLoader` 对象。
- 把分类器定义为一个 `nn.Module`，其 `forward` 返回类别 logits。
- 计算参数量，并把该数量与层宽度联系起来。
- 编写 `train_one_epoch`，包含 `model.train()`、梯度清除、反向传播和优化器步进。
- 编写 `evaluate`，包含 `model.eval()`、`torch.no_grad()`，以及对损失和准确率按样本加权的平均。
- 记录每个 epoch 的指标，并在验证损失改善时保存检查点。
- 把最佳检查点恢复进一个全新模型，并只给留出的测试加载器打一次分。
- 把训练曲线和验证曲线放在一起读，并把逐渐拉大的差距识别为警告。
- 解释为什么测试分数是在恢复之后才报告的。

## 如何运行实验

在仓库根目录、安装好 `requirements.txt` 之后：

```bash
python -m code.ch05_ml_pipeline.main
```

脚本会为这次运行设定种子、选择设备、训练 35 个 epoch，在 `code/ch05_ml_pipeline/outputs/` 下写出一个检查点和三张图，并打印最终测试分数。请对照本章阅读控制台输出。

```mermaid
flowchart LR
  data[温室表] --> split[拆分并仅用训练集缩放]
  split --> loaders[三个 DataLoader]
  loaders --> train[Epoch 循环]
  train --> ckpt[保存最佳验证检查点]
  ckpt --> restore[恢复最佳权重]
  restore --> test[只给测试打一次分]
  train --> plots[损失与准确率曲线]
```

## 动机：一个循环还不是一条流水线

第 03 章已经训练过一条两参数直线。那个循环计算预测、损失、反向传播和手工更新。一个可用的项目需要的比那个循环更多：

1. 数据必须以小批量到来，训练时打乱，评估时保持稳定。
2. 模型必须是一个具名对象，优化器能够找到它的参数。
3. 验证必须在不更新权重的情况下运行。
4. 最佳验证快照必须在后面过拟合的 epoch 中存活下来。
5. 测试部分必须用那份快照来打分。

```text
第 03 章循环                     第 05 章流水线
----------------                -------------------
全批量张量                       Dataset + DataLoader
手工参数                         nn.Module 参数
手工 SGD                         torch.optim
一条训练曲线                     训练曲线与验证曲线
没有检查点                       最佳验证检查点
没有留出测试协议                 恢复，然后只测试一次
```

```mermaid
flowchart TD
  batch[小批量] --> fwd[模型 forward]
  fwd --> loss[损失]
  loss --> bwd[backward]
  bwd --> step[优化器步进]
  step --> batch
  epoch[Epoch 结束] --> val[评估验证加载器]
  val --> better{验证损失改善了吗？}
  better -->|是| save[保存检查点]
  better -->|否| next[下一个 epoch]
  save --> next
```

本章其余部分先给每一块命名，再走一遍把它们接在一起的实验。

## 核心概念

### 从准备好的数组到三个加载器

实验的 `make_greenhouse_table` 抽取 720 行。标签在三个类别上均匀分布。特征先是类别中心加上高斯噪声，然后两列被重新缩放，好让流水线仍然必须做标准化：

```text
features[:, 0] = 18.0 + 4.5 * features[:, 0]
features[:, 3] = 40.0 + 12.0 * features[:, 3]
```

这两列现在生活在 18 和 40 附近。其他列保持接近单位尺度。第 04 章已经论证过，混合尺度属于仅用训练集的标准化器。本实验重复那个习惯，然后继续往下走。

`split_arrays` 打乱一次并切出 60 / 20 / 20：

```text
splits  train=432  val=144  test=144  features=6  classes=3
train class counts=[149, 140, 143]
```

类别计数接近平衡，因此这里普通打乱就够了。当某个类别稀有时，第 04 章的分层划分仍然是更安全的默认。

`fit_standardizer` 只使用训练行。同一组均值和标准差变换训练、验证和测试。之后，`make_loader` 把每一对数组包进 `TensorDataset` 和 `DataLoader`：

```python
dataset = TensorDataset(
    torch.from_numpy(features),
    torch.from_numpy(labels),
)
return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
```

```text
train loader: batch 32, shuffle True,  14 batches per epoch
val loader:   batch 32, shuffle False,  5 batches per epoch
test loader:  batch 32, shuffle False,  5 batches per epoch
```

432 / 32 = 13.5，因此训练加载器产出 13 个完整批次和一个最后的 16 行批次。打印出的 `batches/epoch train=14` 把那个剩余批次算进去。验证和测试各有 144 行，也就是 4 个完整批次加上一个最后的 16 行批次，因此是 5。

```mermaid
flowchart TD
  raw[720 行温室数据] --> shuf[打乱索引]
  shuf --> tr[432 训练]
  shuf --> va[144 验证]
  shuf --> te[144 测试]
  tr --> stats[拟合均值与标准差]
  stats --> scale[缩放三个部分]
  scale --> ltr[训练加载器打乱]
  scale --> lva[验证加载器不打乱]
  scale --> lte[测试加载器不打乱]
```

当 dtype 已经匹配时，`torch.from_numpy` 会与 NumPy 数组共享内存。实验在这次转换之前把特征转为 `float32`、把标签转为 `int64`，这正是 `CrossEntropyLoss` 期望的 dtype 组合：后面是浮点 logits，目标是整数类别索引。

### 作为参数具名捆绑的 nn.Module

`nn.Module` 存储参数、子模块和一个 `forward` 方法。调用 `model(x)` 会运行 `forward` 并保留自动求导图。实验的分类器是一个短的多层感知机：

```python
class ClimateMLP(nn.Module):
    def __init__(self, n_features=6, hidden=24, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)
```

```text
x: (B, 6)
  -> Linear 6 -> 24     (B, 24)
  -> ReLU
  -> Linear 24 -> 24    (B, 24)
  -> ReLU
  -> Linear 24 -> 3     (B, 3)   logits
```

```mermaid
flowchart LR
  x[6 个特征] --> h1[Linear 24]
  h1 --> r1[ReLU]
  r1 --> h2[Linear 24]
  h2 --> r2[ReLU]
  r2 --> out[Linear 3 个 logits]
```

最后一层返回 **logits**，也就是原始类别分数。它并不返回概率。`CrossEntropyLoss` 在内部施加 log-softmax。如果在 `forward` 里加上 softmax，再调用 `CrossEntropyLoss`，归一化会被施加两次。

参数量遵循线性层规则 `in * out + out`：

```text
Linear 6 -> 24:   6*24 + 24 = 168
Linear 24 -> 24: 24*24 + 24 = 600
Linear 24 -> 3:  24*3  +  3 =  75
合计                          843
```

实验打印 `model parameters=843`。手算是一次有用的检查：你以为自己构建的模块，就是 PyTorch 实际持有的模块。

`model.to(device)` 把每一个参数移到 CPU 或 CUDA。随后每一个批次都必须在循环内部移到同一设备。在没有可见 GPU 的机器上，实验打印 `device=cpu`；同一份源码仍可在 CUDA 上运行，因为设备来自 `get_device(prefer_cuda=True)`。

### 交叉熵、准确率与训练步骤

对形状为 `(B, C)` 的一批 logits `z` 和形状为 `(B,)` 的整数标签 `y`，交叉熵是 softmax 之后真实类别负对数概率的平均：

```text
p_k = softmax(z)_k
loss = mean_i  -log p_{y_i}
```

自信且正确的预测会把损失推向 0。自信且错误的预测会把损失推高。实验只构造一次损失：

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
```

Adam 是优化器。权重衰减是一个很小的、类似 L2 的惩罚，第 10 章会有意研究它。这里它是一个现实默认值的一部分。

一次训练步骤是五个动作：

```text
1. optimizer.zero_grad(set_to_none=True)
2. logits = model(xb)
3. loss = loss_fn(logits, yb)
4. loss.backward()
5. optimizer.step()
```

```mermaid
flowchart LR
  zero[zero_grad] --> fwd[forward]
  fwd --> loss[CrossEntropyLoss]
  loss --> bwd[backward]
  bwd --> step[optimizer.step]
```

`set_to_none=True` 通过释放缓冲区来清除梯度。下一次 backward 会分配新的缓冲区。第 03 章通过填零来清除 `.grad`。两种习惯都能防止累加。重要的是：每一步都要清除，并且发生在新的 backward 之前。

准确率并不是训练损失。logits 存在之后，预测类别是沿类别轴的 `argmax`：

```python
preds = torch.argmax(logits, dim=1)
correct = (preds == yb).sum()
```

实验在验证和测试上记录准确率。训练打印损失。两个数字都属于笔记本；它们回答不同的问题。

### train() 与 eval()，以及为什么 evaluate 使用 no_grad

`model.train()` 和 `model.eval()` 切换模块行为。第 09 章才会出现的 Dropout 和 BatchNorm，会在这两种模式之间改变它们的数学。尽管 `ClimateMLP` 两者都没有，实验仍然正确设置模式。当那些层出现时，这个习惯必须已经在流水线里。

`evaluate` 用 `@torch.no_grad()` 装饰。评估不需要图，跳过图可以节省内存：

```python
@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == yb).sum().item())
        total_count += int(xb.shape[0])
    return total_loss / total_count, total_correct / total_count
```

`CrossEntropyLoss` 返回的损失已经是对批次的平均。乘以 `xb.shape[0]` 恢复批次总和，因此最后除以 `total_count` 是真正的样本平均，即使最后一批更小。

```text
批次损失：  mean_1, mean_2, ..., mean_k
权重：      n_1,    n_2,    ..., n_k
epoch 损失 = sum(mean_b * n_b) / sum(n_b)
```

不对批次均值加权就平均，会过度计入一个短的最后批次。实验的加权形式才是应当复制的那一种。

```mermaid
flowchart TD
  evalmode[model.eval] --> nograd[no_grad]
  nograd --> loop[遍历每个验证批次]
  loop --> fwd[forward]
  fwd --> acc[累加加权损失与正确计数]
  acc --> avg[除以样本数]
```

### Epoch 循环、日志与最佳验证检查点

一个 epoch 走完每一个训练批次，然后评估验证集：

```text
for epoch in 1 .. 35:
    train_loss = train_one_epoch(...)
    val_loss, val_acc = evaluate(...)
    if val_loss < best_val:
        save checkpoint
    maybe print a log line
```

实验记录第 1 个 epoch、每第 5 个 epoch、最后一个 epoch，以及每一个改善了验证损失的 epoch。改善的行带着标记 `*saved*`。一次带种子的 CPU 运行部分打印了：

```text
epoch 01  train_loss=0.5238  val_loss=0.1315  val_acc=0.951  *saved*
epoch 04  train_loss=0.0945  val_loss=0.1194  val_acc=0.951  *saved*
epoch 05  train_loss=0.0666  val_loss=0.1086  val_acc=0.951  *saved*
epoch 08  train_loss=0.0721  val_loss=0.0999  val_acc=0.951  *saved*
epoch 10  train_loss=0.0539  val_loss=0.1490  val_acc=0.938
epoch 20  train_loss=0.0257  val_loss=0.2098  val_acc=0.931
epoch 35  train_loss=0.0957  val_loss=0.2167  val_acc=0.951

Best validation loss=0.0999 at epoch 8
```

把那份日志读成一个故事。训练损失总体下降。验证损失在第 8 个 epoch 到达最小值，然后上升，即使验证准确率仍保持很高。准确率可以掩盖一个正在变得过度自信的模型。损失会注意到错误上多出来的自信。这就是检查点规则使用验证**损失**的原因。

```text
验证损失
  | *
  |  *
  |    *  *
  |      *     *     *
  |         *     *
  +---------------------- epoch
           ^
           第 8 个 epoch，最佳检查点
```

```mermaid
flowchart TD
  ep[Epoch 结束] --> vl[计算验证损失]
  vl --> cmp{验证损失 < 最佳？}
  cmp -->|是| save[写入 best_climate_mlp.pt]
  cmp -->|否| skip[保留此前检查点]
  save --> log[也许打印]
  skip --> log
```

检查点是一个字典，而不是裸的 `state_dict`：

```python
payload = {
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optim_state": optimizer.state_dict(),
    "val_loss": val_loss,
    "val_acc": val_acc,
}
torch.save(payload, path)
```

保存优化器状态，让以后的运行可以在 Adam 的矩估计保持完整的情况下恢复。保存 epoch 和验证指标，让恢复步骤可以打印它加载了什么。`state_dict` 是从参数名到张量的有序映射。`load_state_dict` 把那些张量复制进一个具有相同架构的模型。

```text
检查点文件
 ├── epoch
 ├── model_state     权重与偏置
 ├── optim_state     Adam 矩
 ├── val_loss
 └── val_acc
```

### 先恢复，再只测试一次

训练之后，活着的模型持有第 35 个 epoch 的权重。那些并不是验证规则选中的权重。实验构建一个全新的 `ClimateMLP`，加载检查点，把恢复后的模型移到设备上，然后才打开测试加载器：

```text
restored epoch=8  recorded val_acc=0.951
test_loss=0.0911  test_acc=0.979
```

```mermaid
sequenceDiagram
  participant T as 训练循环
  participant C as 检查点
  participant M as 全新模型
  participant S as 测试加载器
  T->>C: 验证损失改善时保存
  T->>M: 构造空的 ClimateMLP
  C->>M: 加载最佳 model_state
  M->>S: 只评估一次
  S->>M: 测试损失与准确率
```

`torch.load(..., map_location="cpu")` 先把文件读到 CPU 上。实验随后调用 `restored.to(device)`。这个模式是可移植的：在 GPU 上保存的检查点，仍然可以在只有 CPU 的机器上加载。

测试分数允许与记录的验证准确率略有不同。测试是另外 144 行。协议比精确小数更重要：在选择检查点期间，测试未被使用。

### 阅读三条曲线

实验写出：

| 文件 | 曲线 |
|------|------|
| `train_loss.png` | 训练交叉熵对 epoch |
| `val_loss.png` | 验证交叉熵对 epoch |
| `val_accuracy.png` | 验证准确率对 epoch |

健康的早期运行显示两条损失都在下降。训练损失继续下降而验证损失随后上升，是过拟合的签名，第 10 章会用早停和更强的正则化来处理它。在那次上升期间，验证准确率可以保持平坦，甚至看起来还不错，这就是损失曲线是更敏感仪器的原因。

```text
训练损失下降，验证损失上升

  损失
    | *
    |  *          验证
    |   *       *
    |    **   *
    |      ***
    |        ****** 训练
    +---------------- epoch
```

## 完整示例：走一遍实验

打开 `code/ch05_ml_pipeline/main.py`，放在本节旁边。

### 步骤 1 — 种子、设备、输出路径

```python
set_seed(42)
device = get_device(prefer_cuda=True)
out_dir = Path(__file__).resolve().parent / "outputs"
ckpt_path = out_dir / "best_climate_mlp.pt"
```

种子锁定表、划分和初始权重。检查点路径与图像放在一起，好让一个文件夹装着这次运行的产物。

### 步骤 2 — 表、拆分、缩放、加载器

`main` 构建温室表，拆分，在训练特征上拟合标准化器，并缩放三个部分。它打印划分大小和训练类别计数。然后它构建三个加载器。此刻测试加载器已经存在，而训练循环仍然不得遍历它。

### 步骤 3 — 模型、损失、优化器

`ClimateMLP().to(device)` 在选定设备上创建 843 个参数。`CrossEntropyLoss` 和 Adam 只构造一次，并在每一步复用。打印参数量和每个 epoch 的批次数，是循环开始前的最后一次健全性检查。

### 步骤 4 — train_one_epoch

`train_one_epoch` 设置 `model.train()`，遍历训练加载器，移动每个批次，清除梯度，计算 logits 和损失，调用 backward，步进优化器，并返回按样本加权的训练损失。它并不计算训练准确率。你可以加上它；实验让训练打印聚焦在损失上。

注意批次内部的顺序：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(xb)
loss = loss_fn(logits, yb)
loss.backward()
optimizer.step()
```

如果下一次迭代在 backward 之前清除，在 `step` 之后清除也会工作。在步骤开始时清除，是更容易审查的不变量：每一次 backward 都以空的梯度缓冲区开始。

### 步骤 5 — evaluate 与检查点规则

每个 epoch 之后，`evaluate` 给验证集打分。如果 `val_loss` 严格小于 `best_val`，实验更新 `best_val`，记录 `best_epoch`，并写入检查点。严格不等式意味着后面的 epoch 必须打破纪录，而不能仅仅打平。

### 步骤 6 — 恢复与测试

一个新模型加载 `best_climate_mlp.pt`。打印出的 `payload['epoch']` 应当与最后一次作为最佳而打印 `*saved*` 的 epoch 一致。测试损失和准确率用与验证相同的 `evaluate` 函数计算。对两个加载器使用同一个评估函数，可以让指标定义保持一致。

### 步骤 7 — 绘图

三次 `plot_curve` 调用写出训练损失、验证损失和验证准确率的历史。即使文件是分开的，也请在笔记里把它们叠在一起。验证损失曲线上第 8 个 epoch 的最小值，就是你恢复的那个检查点。

### 一个训练批次的形状日记

```text
xb                 (32, 6)   float32, on device
yb                 (32,)     int64, on device
logits             (32, 3)   float32
loss               ()        scalar
preds              (32,)     int64
model.parameters   843 scalars across six tensors
```

如果 `yb` 以 `float32` 到来，`CrossEntropyLoss` 会抱怨或误读目标。如果有人挤掉了类别轴，使 `logits` 以 `(32,)` 到来，损失就不再看见三个类别。在一条新流水线的第一个批次上打印形状。

## 常见错误

**每个 epoch 都给测试打分，并保留最佳测试分数。**  
测试随后会引导模型选择。用验证来选择。在恢复之后再触碰测试。

**保留最后一个 epoch 的权重。**  
带种子运行的最佳验证损失出现在第 8 个 epoch。第 35 个 epoch 的验证损失更高。最后一个 epoch 是方便的快照，也是糟糕的默认。

**验证之前忘记 `model.eval()`。**  
本实验的 MLP 没有 Dropout，因此这个错误可以藏起来。第 09 章会让同样的遗漏改变分数。

**下一个 epoch 开始时忘记 `model.train()`。**  
`evaluate` 之后，模型仍处于 eval 模式。训练必须切回去。

**不对批量大小加权就平均批次损失。**  
最后一批常常更小。按 `xb.shape[0]` 加权。

**对概率调用 `CrossEntropyLoss`。**  
损失期望 logits。如果你想要概率，softmax 属于训练之后的推理时。

**把标签留成浮点数。**  
类别索引是 `int64`。独热浮点数是另一套 API。

**设备不匹配。**  
只做 `model.to(device)` 而不做 `xb.to(device)`，一旦模型生活在 CUDA 上就会失败。模型移动一次，每个批次每一步都要移动。

**在验证或测试加载器上打乱。**  
给定权重时，指标应当是确定性的。只打乱训练。

**在全部 720 行上拟合标准化器。**  
第 04 章的泄漏课仍然适用。本实验在 432 个训练行上拟合。

**只保存 `state_dict`，再加载进不同的架构。**  
`load_state_dict` 要求名称和形状匹配。加载之前先重建 `ClimateMLP`。

**在你仍然需要的图内部使用 `loss.item()`。**  
`.item()` 对日志是正确的。把张量 `loss` 留给 `backward()`。

一份简短的流水线审查：

```text
1. 训练 / 验证 / 测试互不相交，标准化器在训练集上拟合
2. 训练 shuffle True，验证和测试 shuffle False
3. 更新循环中 model.train()，evaluate 中 model.eval()
4. zero_grad、forward、loss、backward、step
5. 在验证损失改善时保存检查点
6. 恢复最佳检查点
7. 只评估测试一次
8. 在同一条 epoch 轴上绘制训练损失和验证损失
```

## 练习

1. **参数量。** 把 `HIDDEN` 从 24 改成 16。手算新的参数量，再对照打印出的 `model parameters` 确认。

2. **最后一批的大小。** 对 432 个训练行和批量大小 32，写下某一个 epoch 里每一个批次的大小。对 144 个验证行重复一次。

3. **检查点 epoch。** 运行实验并记录 `best_epoch`。把 `EPOCHS` 改成 8，并确认恢复出的 epoch 至多为 8。测试分数改变了吗？

4. **准确率对损失。** 从打印出的日志中，找出一个验证准确率保持很高、而验证损失上升的 epoch。解释为什么检查点规则忽略了那个 epoch。

5. **不恢复。** 在不加载检查点的情况下，用第 35 个 epoch 的模型评估测试集。与恢复后的测试准确率比较。哪一种协议符合本章？

6. **打乱验证加载器。** 在 `val_loader` 上设置 `shuffle=True`，并在训练之后用不同种子运行两次。验证数字保持完全相同吗？

7. **手算加权平均。** 假设两个验证批次的损失为 `0.10` 和 `0.40`，大小为 32 和 16。计算按样本加权的 epoch 损失，以及两个批次损失的未加权平均。

8. **学习率修改。** 分别用 `LEARNING_RATE = 0.003` 和 `0.1` 训练。记录最佳验证损失，以及它出现的 epoch。

9. **关闭权重衰减。** 设置 `WEIGHT_DECAY = 0.0`。把验证损失曲线与默认运行比较。第 10 章会回到这个旋钮。

10. **恢复训练草图。** 把检查点加载进一个新模型和一个新的 Adam 优化器，再训练五个 epoch。从载荷中打印起始 epoch。你不需要完整的恢复系统；要点是看见 `optim_state` 存在。

11. **Logits 对概率。** 恢复之后，取一个测试批次，打印 `logits[0]`，再打印 `softmax(logits[0])`。确认 `argmax` 没有改变。

12. **流水线检查清单。** 把错误一节中的八行审查贴进笔记，并对照 `main.py` 逐行勾选。

## 小结

训练流水线是一个循环加上一份协议。小批量从加载器到来。`nn.Module` 把特征映射到 logits。交叉熵测量分类误差。优化器更新参数。验证在 eval 模式下、在没有梯度的情况下运行。检查点存储达到最佳验证损失的权重。测试在那些权重被恢复之后才打分。

温室实验让这份协议变得可见。训练使用 432 个缩放后的行。验证损失在第 8 个 epoch 触底，值为 `0.0999`。后面的 epoch 继续训练，验证损失上升。恢复第 8 个 epoch 的检查点，并给 144 个未被触碰的测试行打分，得到 `test_acc=0.979`。最后一个 epoch 的模型，并不是流水线所报告的那个模型。

你现在有了一副可复用的训练 / 验证 / 测试骨架。下一章会看进其中两块：定义“错误”的损失，以及决定如何移动的优化器。

## 第 06 章预告：损失函数与优化器

第 06 章保留训练步骤，并研究其中的选择。你将在带异常值的回归直线上比较 MSE 和 MAE；用 `BCEWithLogitsLoss` 和 `CrossEntropyLoss` 训练二分类和多分类器；对照 SGD 与 Adam；跟随一条 `StepLR` 调度；并在陡峭问题产生巨大更新时裁剪梯度范数。

```mermaid
flowchart LR
  pipe[第 05 章流水线] --> loss[选择一种损失]
  pipe --> opt[选择一种优化器]
  loss --> step[同样的 backward 与 step]
  opt --> step
  step --> curves[比较训练曲线]
```

把温室循环放在手边。当后面的损失或优化器看起来神秘时，把它放进 `train_one_epoch` 和 `evaluate`，并观察同一套验证协议。流水线留下；仪器更换。
