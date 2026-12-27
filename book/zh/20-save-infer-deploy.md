# 第 20 章 — 保存、推理与部署

> 配套代码：`code/ch20_save_infer_deploy/main.py`  
> 在仓库根目录运行：`python -m code.ch20_save_infer_deploy.main`

训练产生一组生活在进程里的数字。除非你把它们写到磁盘，否则进程结束时这些数字就会消失。**保存**模型，意味着把训练好的参数，以及模型所期望的预处理统计量，写入一个检查点。**推理**意味着加载该检查点，把网络置于评估模式，并把新的特征行变成类别预测。本书意义上的小型**部署**，意味着一条可重复的命令：可以训练、可以推理，或两者都做，而不必重写模型。

本章在合成的五特征记录上训练 `TinyScoreNet`，这是一个带 dropout 的三类 MLP。类别名为 `calm`、`watch` 和 `alert`。训练之后，实验保存检查点，演示训练模式与评估模式的 dropout 差距，重新加载检查点，并检查批次推理与单样本推理是否一致。命令行标志在 `all`、`train` 和 `infer` 模式之间切换，可选的 `--features` 标志给一行原始数据打分。

## 学习目标

学完本章后，你应当能够：

- 解释为什么检查点必须存储的不只是原始权重
- 训练一个小型分类器并记录验证准确率
- 用 `torch.save` 保存 `state_dict`、特征均值、特征标准差和架构元数据
- 用 `map_location` 和 `load_state_dict` 重新加载检查点
- 用**训练集**均值和标准差标准化新输入
- 为推理调用 `model.eval()` 和 `torch.no_grad()`
- 展示 dropout 使训练模式前向变成随机的
- 运行批次推理和单样本推理，并比较它们的预测
- 使用 CLI 模式 `all`、`train` 和 `infer`，以及可选的特征向量
- 识别部署错误：缺失的缩放统计量、遗忘的评估模式，以及架构不匹配

## 动机：训练不是产品

打印出良好验证分数的训练脚本，只完成了一半工作。后来有人需要给一行新数据打分。那个后来的进程必须重建同一架构、加载同一权重、应用同一缩放，并把 logits 变成带名称的类别。如果其中任何一块缺失，重新加载的模型可以运行，却仍然是错的。

```mermaid
flowchart LR
  train[在缩放后的特征上训练] --> ckpt[磁盘上的检查点]
  ckpt --> load[重建模型并加载权重]
  load --> eval[评估模式]
  raw[新的原始特征] --> scale[应用保存的均值与标准差]
  scale --> eval
  eval --> pred[类别名与概率]
```

实验的默认命令走完整条路径：

```bash
python -m code.ch20_save_infer_deploy.main
```

这次调用使用 `--mode all`：训练、保存，然后推理。之后你可以训练一次、推理多次：

```bash
python -m code.ch20_save_infer_deploy.main --mode train
python -m code.ch20_save_infer_deploy.main --mode infer
python -m code.ch20_save_infer_deploy.main --mode infer --features 0.2,-1.1,0.0,0.4,0.3
```

## 打分数据集与模型

`make_synthetic_scores` 抽取 540 行、五个高斯特征。一个隐藏分数混合这些特征，其中包括一个乘积项：

```text
score = 0.9 x0 - 0.6 x1 + 0.4 x2 + 0.25 x3 x4
class = calm   if score <= -0.15
        watch  if -0.15 < score <= 0.85
        alert  if score > 0.85
```

```text
CLASS_NAMES = ("calm", "watch", "alert")
```

乘积项意味着纯线性模型并不完整。MLP 仍能学到有用的决策面。

`TinyScoreNet` 是：

```text
Linear 5 -> 20, ReLU, Dropout 0.25,
Linear 20 -> 20, ReLU, Dropout 0.25,
Linear 20 -> 3
```

Dropout 存在，是为了让训练模式与评估模式不同。训练期间，dropout 随机把隐藏单元清零，并缩放存活单元。评估期间，dropout 关闭，使用完整隐藏向量。部署后的打分器必须使用评估模式，否则两次完全相同的请求可能收到不同答案。

```mermaid
flowchart TB
  x[5 个特征] --> l1[线性层 20]
  l1 --> r1[ReLU]
  r1 --> d1[Dropout 0.25]
  d1 --> l2[线性层 20]
  l2 --> r2[ReLU]
  r2 --> d2[Dropout 0.25]
  d2 --> l3[线性层 3]
  l3 --> logits[calm / watch / alert 的 logits]
```

## 标准化属于检查点

第 04 章讲过，缩放统计量必须来自训练划分。部署加上第二条要求：这些统计量必须随模型一起旅行。新进程不会记得 `mean` 和 `std`，除非检查点存储它们。

实验计算：

```python
mean = x_train.mean(dim=0)
std = x_train.std(dim=0)
x_train_s = standardize(x_train, mean, std)
x_val_s = standardize(x_val, mean, std)
```

```python
def standardize(x, mean, std):
    return (x - mean) / std.clamp_min(1e-6)
```

夹紧防止常数特征除以零。验证行使用训练均值和标准差。推理行必须做同样的事。

```text
training process                     inference process
----------------                     -----------------
fit mean, std on train               load mean, std from checkpoint
scale train and val                  scale the new raw row
train on scaled tensors              score the scaled tensor
save mean, std, weights              never refit mean, std on one row
```

在单行推理数据上重新拟合缩放器没有意义：一行的标准差是零。在新的无标签批次上重新拟合，会静默改变模型的输入空间。检查点存在，就是为了防止这两种错误。

## 检查点包含什么

`save_checkpoint` 写出一个字典，而不是裸的 `state_dict`：

```python
payload = {
    "state_dict": model.state_dict(),
    "feature_mean": feature_mean.cpu(),
    "feature_std": feature_std.cpu(),
    "n_features": N_FEATURES,
    "n_classes": N_CLASSES,
    "class_names": CLASS_NAMES,
    "hidden": HIDDEN,
    "extra": extra,
}
torch.save(payload, path)
```

| 键 | 为什么保存 |
|-----|-----------------|
| `state_dict` | 训练好的权重与偏置 |
| `feature_mean`、`feature_std` | 训练集缩放器 |
| `n_features`、`hidden`、`n_classes` | 重建同一架构 |
| `class_names` | 把预测索引映射到 `calm` / `watch` / `alert` |
| `extra` | 验证准确率、轮次、学习率 |

`state_dict` 是从参数名到张量的有序映射。保存整个模型对象是可能的，它会把文件绑到精确的类定义和导入路径。保存 `state_dict` 加上一小块元数据，是这里使用的更可移植的教学模式。

均值和标准差在保存前移到 CPU，好让文件能在没有原来设备的机器上加载。

```mermaid
flowchart TD
  model[训练好的 TinyScoreNet] --> sd[state_dict]
  scaler[训练均值与标准差] --> payload[检查点字典]
  meta[架构与类别名] --> payload
  sd --> payload
  extra[val_acc、轮次、lr] --> payload
  payload --> disk[tiny_score_net.pt]
```

## 加载与重建

`load_checkpoint` 拒绝缺失文件，把载荷加载到请求的设备，从存储的宽度重建 `TinyScoreNet`，加载权重，并切换到评估模式：

```python
payload = torch.load(path, map_location=device, weights_only=False)
model = TinyScoreNet(
    in_features=int(payload["n_features"]),
    hidden=int(payload["hidden"]),
    n_classes=int(payload["n_classes"]),
)
model.load_state_dict(payload["state_dict"])
model.to(device)
model.eval()
```

`map_location=device` 让在一台设备上保存的检查点能在另一台设备上加载。这里需要 `weights_only=False`，因为载荷是带有张量、字符串和 Python 数字的字典，而不是纯权重文件。

架构元数据很重要。如果加载器构造了不同的隐藏宽度，`load_state_dict` 会在形状检查上失败。这次失败有用：它阻止静默不匹配。

加载之后，实验打印：

```text
loaded checkpoint extra={'val_acc': 0.8055555820465088, 'epochs': 16, 'lr': 0.04}
model.training=False (False means eval mode)
```

`model.training` 是 dropout 和 batch-norm 会查阅的标志。`False` 意味着评估行为。

## 训练模式与评估模式

`show_dropout_mode_gap` 在训练模式把同一探测批次跑两次，在评估模式再跑两次：

```python
model.train()
train_logits_a = model(x_probe)
train_logits_b = model(x_probe)
model.eval()
eval_logits_a = model(x_probe)
eval_logits_b = model(x_probe)
```

一次有代表性的打印：

```text
--- Train mode vs eval mode on the same probe batch ---
  mean |logit diff| across two train-mode forwards: 0.419405
  mean |logit diff| across two eval-mode forwards:  0.000000
  Inference should call model.eval() so dropout stays off.
```

训练模式前向平均相差大约 0.42，因为 dropout 掩码在变。评估模式前向完全一致。忘记 `eval()` 的已部署服务，会变成一个穿着神经网络外衣的随机数发生器。

```text
same input, two forwards
train mode:  logits_a  !=  logits_b
eval mode:   logits_a  ==  logits_b
```

`torch.no_grad()` 是另一个开关。它关闭自动求导，使推理不构建计算图。评估模式本身并不关闭自动求导。推理应当两者都用：`model.eval()` 和 `torch.no_grad()`。

```mermaid
flowchart TD
  req[推理请求] --> ev[model.eval]
  ev --> ng[torch.no_grad]
  ng --> fwd[前向]
  fwd --> sm[softmax]
  sm --> name[类别名]
```

## 批次推理与单样本推理

`predict_batch` 给形状为 `(n, 5)` 的二维张量打分，并返回预测索引加上 softmax 概率。

`predict_single` 接受形状为 `(5,)` 或 `(1, 5)` 的一行。一维行会被 unsqueeze 成大小为 1 的批次，因为 `Linear` 期望有批次轴。

```python
if x_row.ndim == 1:
    x_row = x_row.unsqueeze(0)
```

实验随后把 64 行新数据作为一批打分，再把同样的行逐条打分，并测量一致性：

```text
--- Batch inference ---
batch size=64 pred[:8]=[1, 1, 0, 0, 2, 1, 1, 0]
batch accuracy on this fresh draw: 0.875

--- Single-sample inference, one row at a time ---
single vs batch prediction agreement: 1.000
First three single-sample probability rows:
  row 0: pred=watch probs={'calm': 0.192, 'watch': 0.426, 'alert': 0.383}
  row 1: pred=watch probs={'calm': 0.244, 'watch': 0.403, 'alert': 0.353}
  row 2: pred=calm probs={'calm': 0.806, 'watch': 0.146, 'alert': 0.047}
```

一致性为 1.000，意味着批次路径与单行路径实现的是同一个函数。这项检查抓住缺失的 unsqueeze、某一条路径上遗忘的 eval 调用，或被应用了两次的缩放器。

第 0 行是一次接近的判断：`watch` 为 0.426，对 `alert` 为 0.383。第 2 行是自信的 `calm`，为 0.806。部署日志应当保留概率，而不只是获胜名称。第 22 章会回到置信度与校准。

```text
index 0 -> calm
index 1 -> watch
index 2 -> alert
```

前八个批次预测混合了全部三个名称。模型并没有卡在一个类别上。

## 命令行模式

`parse_args` 定义部署表面：

| 标志 | 默认 | 含义 |
|------|---------|---------|
| `--mode` | `all` | `all`、`train` 或 `infer` |
| `--epochs` | 16 | 训练轮次 |
| `--lr` | 0.04 | SGD 学习率 |
| `--batch-size` | 32 | 小批次大小 |
| `--checkpoint` | 实验的 `outputs/tiny_score_net.pt` | 检查点路径 |
| `--features` | 空 | 可选的五个逗号分隔数字 |

```mermaid
flowchart TD
  cli[解析 CLI] --> mode{mode}
  mode -->|all 或 train| tr[run_train]
  tr --> save[写出检查点]
  mode -->|all 或 infer| inf[run_infer]
  save --> inf
  inf --> batch[批次预测]
  inf --> single[单行预测]
  inf --> feat{给出了 --features？}
  feat -->|是| one[给那个原始向量打分]
```

如果检查点缺失，`--mode infer` 会失败。这是正确的失败：没有已保存模型的推理是未定义的。

`--features` 期望恰好五个数字。数量不对时解析器会报错。原始向量在 `predict_single` 之前，用检查点的均值和标准差做标准化。

实验的默认运行不传入 `--features`，因此有代表性的打印在三行概率之后结束。

## 实验代码逐步导读

把 `code/ch20_save_infer_deploy/main.py` 打开在本节旁边。`main()` 用 42 设定种子，选择 CPU，解析参数，并运行请求的阶段。

### 阶段：训练

一次有代表性的 CPU 运行报告：

```text
=== Chapter 20: Save, Infer, Deploy Lab ===
device=cpu mode=all checkpoint=.../tiny_score_net.pt

=== Stage: train ===
train=(432, 5) val=(108, 5)
  epoch 01  loss=1.0806  train_acc=0.435
  epoch 02  loss=1.0657  train_acc=0.472
  epoch 04  loss=1.0391  train_acc=0.461
  epoch 08  loss=0.9488  train_acc=0.521
  epoch 12  loss=0.8256  train_acc=0.681
  epoch 16  loss=0.7039  train_acc=0.690
validation accuracy after training: 0.806
Saved checkpoint to .../tiny_score_net.pt
```

训练准确率嘈杂，因为 dropout 开着，并且批次很小。验证准确率在评估模式测量，并且是存进 `extra` 的那个数字。108 行验证上的 0.806，对这个合成任务是可用的教学分数。

`train_loss.png` 保存 16 个训练损失值。

```text
train loss
1.08 | *
0.95 |     *
0.83 |         *
0.70 |             *
     +---------------- epoch
      1  4  8  12  16
```

dropout 差距演示在保存之后立刻运行，使用 16 行验证数据。

### 阶段：推理

推理重新加载检查点，从载荷重建缩放器，抽取 64 行新的原始数据，对它们做标准化，并运行两条预测路径。有代表性的数字已在上面给出。新抽取上的 0.875 准确率是一次检查，并不能替代训练时存储的验证分数。一次新的随机抽取可以更高或更低。

```mermaid
sequenceDiagram
  participant CLI
  participant Train
  participant Disk
  participant Infer
  CLI->>Train: mode all
  Train->>Disk: 保存 state_dict、均值、标准差、元数据
  Train->>Train: dropout 差距演示
  CLI->>Infer: 加载检查点
  Infer->>Infer: 批次与单样本打分
  Infer-->>CLI: 一致性 1.000
```

### 实验写出的图像与文件

- `code/ch20_save_infer_deploy/outputs/train_loss.png`
- `code/ch20_save_infer_deploy/outputs/tiny_score_net.pt`

## 从实验脚本到微型服务

实验仍然是一份脚本。一个小型服务会保持同样的契约：

1. 启动时加载一次检查点
2. 让模型保持评估模式
3. 验证每个请求有五个有限特征
4. 应用保存的缩放器
5. 返回类别名和概率
6. 把检查点的 `extra` 元数据与服务版本一起记录

```text
request JSON  ->  validate width  ->  scale  ->  eval forward  ->  response JSON
```

实验的 `--features` 标志是那条请求路径的命令行草图。在任何 Web 框架出现之前，它足以练习这些契约。

### 版本管理

如果你改变隐藏宽度，重新训练并写出新的检查点。硬编码 `HIDDEN = 20` 的旧加载器，在文件存储不同宽度时会失败，前提是加载器读取元数据。在推理脚本里硬编码架构、同时又保存元数据，只有在两者保持同步时才可接受。实验从元数据重建。

### 推理时的设备放置

实验使用 CPU。GPU 部署会把模型和输入批次移到同一设备。检查点存储缩放器张量的 CPU 副本；它们可以按需移动。预测在打印前移回 CPU。

## 一个标准化计算示例

假设训练划分产生了：

```text
mean = [0.02, -0.11, 0.05, 0.00, 0.08]
std  = [0.98, 1.04, 0.97, 1.01, 0.99]
```

一行原始推理数据 `[0.20, -1.10, 0.00, 0.40, 0.30]` 变成：

```text
z0 = (0.20 - 0.02) / 0.98 ≈  0.184
z1 = (-1.10 + 0.11) / 1.04 ≈ -0.952
z2 = (0.00 - 0.05) / 0.97 ≈ -0.052
z3 = (0.40 - 0.00) / 1.01 ≈  0.396
z4 = (0.30 - 0.08) / 0.99 ≈  0.222
```

模型从未看见原始行。它看见的是 `z`。如果后来的进程忘记缩放器，并把原始行喂进去，每一个坐标都处在错误的尺度上，logits 描述的是另一个输入空间。

同一套算术必须使用**保存下来的**均值和标准差。用一行新数据重新计算均值和标准差，会除以零或接近零的标准差。用一批新的无标签数据重新计算，会悄悄改变契约。

```mermaid
flowchart LR
  raw[原始 5 维向量] --> z["(x - train_mean) / train_std"]
  z --> net[TinyScoreNet 评估]
  net --> logits[3 个 logits]
  logits --> probs[softmax]
```

在推理调试时打印一行缩放后的数据。如果缩放后的数值巨大，原始单位很可能已经变了，或者加载了错误的检查点。

## 上线前检查检查点

在 `torch.load` 之后、给流量打分之前，打印载荷键和若干张量形状：

```text
state_dict keys: net.0.weight, net.0.bias, net.3.weight, ...
feature_mean shape: (5,)
feature_std shape:  (5,)
n_features=5 hidden=20 n_classes=3
class_names=('calm', 'watch', 'alert')
extra={'val_acc': 0.806, 'epochs': 16, 'lr': 0.04}
```

对本实验而言，缺失 `feature_mean` 就是损坏的检查点，即使 `state_dict` 能加载。与当前类定义不一致的 `hidden` 值，同样是损坏的配对。在加载时大声失败。

这个字典载荷需要 `weights_only=False`。以后的加固步骤可以把张量存进权重文件、把元数据存进 JSON。教学检查点保持一个文件，这样缩放器就不会被意外地与权重分开。

## 本实验中的“部署”意味着什么

本章的部署是一条命令行契约，而不是云服务。这条契约仍然具备服务会需要的同样部件：

| 契约部件 | 实验机制 |
|----------------|---------------|
| 带版本的产物 | `tiny_score_net.pt` |
| 架构重建 | 元数据中的宽度 |
| 输入模式 | 五个有限浮点数 |
| 预处理 | 保存的均值与标准差 |
| 确定性打分 | `eval()` 和 `no_grad()` |
| 人类可读输出 | 类别名加上概率 |
| 训练 / 推理拆分 | `--mode train` 和 `--mode infer` |

```text
train once  ->  artifact on disk  ->  infer many times
```

如果在新机器上运行 `--mode infer`，复制检查点，而不是训练脚本内存中的模型。检查点才是训练的产物。

### 前向传播之前的输入校验

实验的 `--features` 解析器检查宽度。服务还应当拒绝非有限值：

```text
reject if length != 5
reject if any value is NaN or Inf
then scale, then score
```

NaN 特征会变成 NaN logit。调试章节里的有限性习惯，在推理时同样适用。

## Softmax、Argmax 与带名称的类别

模型发出 logits。Softmax 把 logits 变成和为 1 的概率。Argmax 挑选获胜索引。`CLASS_NAMES` 把该索引映射到一个词。

```python
probs = torch.softmax(logits, dim=1)
pred = probs.argmax(dim=1)
```

只报告名称会藏住接近的判断。只报告索引会藏住含义。实验两者都打印，概率四舍五入到三位小数。

永远不要把 softmax 应用两次。训练期间 `CrossEntropyLoss` 已经期望原始 logits。推理只在报告时应用一次 softmax。

## 值得改动的超参数与标志

| 名称 | 实验取值 | 你应当观察到什么 |
|------|-----------|-------------------------|
| `--epochs` | 16 | 更少的轮次可能降低验证准确率 |
| `--lr` | 0.04 | 大得多的 SGD 速率可能停滞或爆炸 |
| `--batch-size` | 32 | 主要改变训练噪声 |
| dropout `p` | 0.25 | 更大的 `p` 加宽训练/评估差距 |
| `--mode` | `all` | `infer` 需要已有检查点 |
| `--features` | 默认未使用 | 缩放后给一行原始数据打分 |
| 种子 | 42 | 合成抽取与初始化 |

改一个标志，预测打印，然后运行。

## 常见错误与调试提示

**只保存 `state_dict` 并忘记缩放器。**  
重新加载的模型随后看到未缩放或缩放方式不同的输入。

**在推理批次上重新拟合均值和标准差。**  
使用检查点里存储的训练统计量。

**在训练模式调用推理。**  
Dropout 使重复前向不一致。打印 `model.training`。

**在单行上忘记 `unsqueeze(0)`。**  
形状 `(5,)` 不是一个批次。实验的 `predict_single` 修复这一点。

**把权重加载进隐藏宽度不同的模型。**  
从检查点元数据重建。

**在只有 CPU 的机器上不带 `map_location` 使用 `torch.load`。**  
CUDA 保存的张量需要显式映射。

**在没有标准化的情况下给原始特征打分。**  
训练使用缩放后的输入。推理必须匹配。

**对已经 softmax 过的概率再做 softmax。**  
在报告步骤之前保留 logits。

**把训练模式的训练准确率与评估模式的验证准确率比较，仿佛 dropout 无关紧要。**  
实验的训练准确率是在 dropout 开启时测量的。

**在任何检查点存在之前运行 `--mode infer`。**  
先训练，或使用 `--mode all`。

**向 `--features` 传入四个数字。**  
解析器要求五个。

**把一次新抽取的准确率当作官方分数。**  
检查点存储训练时的验证准确率。

一份简短调试清单：

```text
1. confirm the checkpoint file exists and contains mean, std, and state_dict
2. print model.training after load; it should be False
3. run the dropout gap demo; eval diffs should be 0
4. standardize with saved stats, never with the new batch stats
5. compare batch predictions with single-sample predictions
6. for one row, print class name and the three probabilities
```

## 练习

1. **检查点键。** 用一小段代码加载 `tiny_score_net.pt` 并打印每一个键。确认均值和标准差长度为 5。

2. **缺失 eval。** 在 `predict_batch` 里注释掉 `model.eval()`，并运行两次推理。批次预测还会保持相同吗？

3. **缩放器消融。** 在 `run_infer` 里跳过标准化，并给原始新抽取打分。准确率如何变化？

4. **一致性破坏。** 去掉 `predict_single` 里的 `unsqueeze` 并阅读错误。然后恢复它。

5. **CLI 行。** 运行 `--mode infer --features 0.2,-1.1,0.0,0.4,0.3`，并记录预测名称与概率。

6. **错误的特征数量。** 运行 `--features 0.1,0.2` 并阅读解析器错误。

7. **只训练然后只推理。** 运行 `--mode train`，再运行 `--mode infer`。确认推理不会重新训练。

8. **Dropout 扫描。** 把 dropout 从 0.25 改成 0.0 和 0.5。重复训练/评估差距演示。训练模式 logits 差会发生什么？

9. **元数据不匹配。** 临时在 `load_checkpoint` 里构造 `TinyScoreNet(hidden=16)`，并阅读 `load_state_dict` 错误。

10. **接近判断日志。** 从打印出的三行概率中，找出最接近的一次判断，并解释为什么服务应当返回概率。

## 小结

为以后使用而保存模型，意味着写出一个能重建网络、并再现训练时输入的检查点。实验存储了 `state_dict`、训练均值与标准差、架构宽度、类别名，以及一小段 `extra` 记录。加载重建了 `TinyScoreNet`，恢复了权重，并切换到评估模式。

推理使用保存的缩放器、`eval()` 和 `no_grad()`。Dropout 使训练模式前向在探测批次上相差大约 0.42，而评估模式前向完全一致。在一次 64 样本抽取上，批次预测与单样本预测每一行都一致。带名称的概率让接近的判断变得可见。

实用习惯是：把预处理与权重一起保存，用 `map_location` 加载，保持评估模式开启，给单行做 unsqueeze，并把 CLI 推理当作一份契约：同一架构、同一缩放器、同一类别名。

## 第 21 章预告：综合小项目

第 21 章把流水线各块拼成一个虚构的木箱检验项目。每一批货物有表格传感器、一张 8×8 的印章图像，以及一条短湿度轨迹。你将生成这些货物，只在训练部分上划分和缩放，拟合表格基线，训练带微型 CNN 和 GRU 的融合模型，报告精确率与召回率，按湿度切片误差，并保存检查点。

请记住第 20 章的检查点习惯。综合项目也把缩放统计量与权重一起存储。如果某个阶段学不会，把第 19 章的分诊卡放在旁边。综合项目是数据准备、基线、指标、切片和保存必须一起工作的地方。
