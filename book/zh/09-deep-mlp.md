# 第 09 章 — 用 MLP 做基础深度学习

> 配套代码：`code/ch09_deep_mlp/main.py`  
> 从仓库根目录运行：`python -m code.ch09_deep_mlp.main`

第 07 章与第 08 章在表格回归上使用浅层网络。本章把**深层多层感知机**作为分类器来研究。深度意味着若干隐藏层排成一列叠起来。每一层混合上一层的特征，非线性则让这叠网络能够画出弯曲的决策边界。初始化、激活选择、BatchNorm 与 Dropout，会改变这条边界出现的难易，以及模型在评估时的行为。

配套实验使用合成的灯笼—光晕数据集。类别 0 坐落在中央圆盘中。类别 1 构成周围的环带。线性分类器只能画出一条直线切割，并停在随机猜测附近。深层 ReLU MLP 可以包裹核心。生成器是本书原创的。训练循环就是你已经熟悉的那个循环。

## 学习目标

学完本章后，你应当能够：

- 解释线性分类器为何会在径向结构的二分类问题上失败。
- 构建带可选 BatchNorm 与 Dropout 的三隐藏层 MLP。
- 在相同结构与相同 epoch 预算上比较 ReLU、Tanh、Sigmoid 与 GELU。
- 用 Xavier、Kaiming、过小或过大方案初始化线性层，并测量第一层隐藏标准差。
- 把激活消失与激活爆炸描述为实际的训练失败。
- 用 BatchNorm 训练，并解释为什么 `train()` 与 `eval()` 此时会改变前向传播。
- 用 Dropout 训练，并在掩码开启与掩码关闭时测量准确率。
- 阅读决策面图与验证准确率汇总。

## 如何运行实验

从仓库根目录，在安装 `requirements.txt` 之后：

```bash
python -m code.ch09_deep_mlp.main
```

脚本用 `11` 设种子，训练一串分类器，打印准确率汇总，并把图写到 `code/ch09_deep_mlp/outputs/` 下。

```mermaid
flowchart LR
  data[灯笼与光晕] --> lin[线性基线]
  data --> deep[深层 ReLU MLP]
  deep --> act[激活扫描]
  act --> init[初始化探测与压力测试]
  init --> bn[BatchNorm]
  bn --> drop[Dropout]
  drop --> plots[决策面与曲线]
```

## 动机：有些边界不是直线

线性分类器画出一个超平面。在二维中，这个超平面是一条直线。许多有用模式并不是线性可分的：

- 被受压环带包围的健康核心
- 传感器读数平面中作为岛屿的安全运行区域
- 由到中心距离定义的类别

```text
halo halo halo halo halo
halo                 halo
halo     CORE CORE     halo
halo     CORE CORE     halo
halo                 halo
halo halo halo halo halo
```

没有任何一条直线切割，能把每个核心点放在一侧、把每个光晕点放在另一侧。深度加上非线性，可以从两个坐标构建径向分数。

```mermaid
flowchart TD
  xy[两个坐标] --> lin[线性分类器]
  xy --> mlp[深层 MLP]
  lin --> line[直线边界]
  mlp --> curve[弯曲边界]
  line --> chance[准确率接近 0.50]
  curve --> high[准确率接近 1.00]
```

实验的线性基线就是证据。若线性模型已经解决了任务，深层堆叠就是可选的。在这个数据集上，它没有解决。

## 核心概念

### 灯笼—光晕表

`make_lantern_halo` 画出 520 个点。一半是半径接近 `0.62` 的核心点。一半是半径接近 `1.72` 的光晕点。角度均匀。温和的坐标噪声让边界不是完美圆。标签与点一起打乱。

```text
train X=(364, 2) y=(364,)
val   X=(156, 2) y=(156,)
class balance train: 0.50 core / 0.50 halo
```

两个特征已经处在相近尺度上，因此本实验不做标准化。有趣的几何是径向的。

```text
        x1
         |
    halo |  halo
         |    core
  -------+-------- x0
         |    core
    halo |  halo
         |
```

`lantern_halo_data.png` 显示两团云。在阅读任何准确率数字之前先看这张图。这张图就是需要深度的原因。

### 线性基线

```python
class LinearClassifier(nn.Module):
    def __init__(self, in_features=2, n_classes=2):
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)

    def forward(self, x):
        return self.linear(x)
```

模型发出两个 logits。`CrossEntropyLoss` 训练它们。预测是 `argmax`。一次设种子的运行打印：

```text
--- Linear classifier baseline ---
  epoch 001  train=0.8466  val=0.7502  acc=0.506
  epoch 015  train=0.6906  val=0.6994  acc=0.506
  epoch 028  train=0.6902  val=0.6985  acc=0.506
  final val accuracy=0.506
```

准确率卡在一半附近。损失在模型学会类别均衡与一条弱线性趋势时略有移动，然后停滞。`linear_surface.png` 显示一条穿过圆形问题的直线切割。

```text
线性切割，示意

  halo | halo | halo
  halo | CORE | halo     这条线无法包裹核心
  halo | CORE | halo
```

### 深度与 DeepMLP 堆叠

`DeepMLP` 叠三层宽度 20 的隐藏层，然后接一个线性分类头。可选 BatchNorm 位于每个隐藏线性映射之后。可选 Dropout 位于每个激活之后。

```text
x (B, 2)
  -> Linear 2 -> 20
  -> optional BatchNorm1d
  -> activation
  -> optional Dropout
  -> Linear 20 -> 20
  -> optional BatchNorm1d
  -> activation
  -> optional Dropout
  -> Linear 20 -> 20
  -> optional BatchNorm1d
  -> activation
  -> optional Dropout
  -> Linear 20 -> 2
  -> logits (B, 2)
```

```mermaid
flowchart LR
  x[2 个输入] --> h1[隐藏 20]
  h1 --> h2[隐藏 20]
  h2 --> h3[隐藏 20]
  h3 --> logits[2 个 logits]
```

每个隐藏层是仿射映射加上非线性。没有非线性，三次线性映射会塌缩成一次线性映射。深度会增加参数，却不会增加新的函数族。激活才是让堆叠在有用意义上变深的东西。

一次设种子、使用 Kaiming 初始化的深层 ReLU 运行打印：

```text
--- Deep MLP + ReLU + Kaiming init ---
  epoch 001  train=0.7196  val=0.5397  acc=0.756
  epoch 015  train=0.0434  val=0.0458  acc=0.981
  epoch 030  train=0.0392  val=0.0228  acc=0.994
  epoch 045  train=0.0429  val=0.0613  acc=0.974
  epoch 060  train=0.0361  val=0.0366  acc=0.994
  final val accuracy=0.994
```

到第 15 轮，弯曲边界已经就位。`deep_relu_surface.png` 显示原点周围被分给核心的区域，以及外侧被分给光晕的区域。

### 激活

实验的 `activation_layer` 表持有四种选择：

| 名称 | 草图 | 实用说明 |
|------|------|----------|
| ReLU | `max(z, 0)` | 便宜、稀疏，许多 MLP 的默认选择 |
| Tanh | 光滑，范围 `(-1, 1)` | 以零为中心，可能饱和 |
| Sigmoid | 光滑，范围 `(0, 1)` | 会饱和，历史上在深层堆叠中更难 |
| GELU | 光滑、类似 ReLU | 在后续 Transformer 章节中常见 |

```text
ReLU          Tanh           Sigmoid
    |    /        |    ___       |    ___
    |   /         |   /          |   /
    |  /          |  /           |  /
----+------    ---+------     --+------
    |             |_/            |
```

一次设种子的 28 轮扫描打印：

```text
activation relu     0.974
activation tanh     1.000
activation sigmoid  0.776
activation gelu     0.968
```

ReLU 使用 Kaiming 初始化。其余使用 Xavier。Sigmoid 在这个预算上落后：饱和单元传递很小的梯度，深层堆叠学得很慢。Tanh 在这次设种子的抽取上达到完美验证准确率。排名可能随种子与 epoch 预算移动。持久的教训是：把激活当作超参数，并让初始化与激活家族匹配。

```mermaid
flowchart TD
  z[激活前] --> relu[ReLU]
  z --> tanh[Tanh]
  z --> sig[Sigmoid]
  z --> gelu[GELU]
  relu --> h[隐藏特征]
  tanh --> h
  sig --> h
  gelu --> h
```

### 初始化

起步过小的权重会让隐藏激活停在零附近。起步过大的权重会把 Tanh 或 Sigmoid 推进饱和，并可能让 ReLU 激活前值爆炸。实验的 `init_weights` 重写每一个 `nn.Linear`，并把偏置置零：

| 方案 | 规则 | 实验中的预期用途 |
|------|------|------------------|
| `xavier` | Xavier 均匀 | Tanh、Sigmoid、GELU |
| `kaiming` | Kaiming 均匀，ReLU | ReLU 堆叠 |
| `tiny` | 正态 `std=0.002` | 压力测试，过小 |
| `large` | 正态 `std=1.5` | 压力测试，过大 |

Xavier 旨在让饱和或类似线性的单元，其激活方差跨层保持稳定。Kaiming 为 ReLU 调整尺度，因为 ReLU 会把对称输入的一半置零。

未训练探测在 64 个训练点上测量第一层隐藏激活的标准差：

```text
tiny     hidden std=0.0017
xavier   hidden std=0.2549
kaiming  hidden std=0.9071
large    hidden std=1.2607
```

过小初始化产生几乎平坦的隐藏层。网络仍有学习路径，而最初几轮信号很少。过大初始化产生很宽的散布。在这个小型 ReLU 问题上，后续压力测试仍然恢复了：

```text
tiny init           0.974
large init          0.987
```

这些恢复发生在容易的二维任务上、经过 28 轮 Adam 之后。更深或更窄的问题会更严厉地惩罚糟糕初始化。应当保留的习惯是探测：在信任一次长跑之前，先打印一个隐藏统计量。

```text
hidden std near 0     -> 信号塌缩
hidden std near 1     -> 本实验上可用的散布
hidden std huge       -> 饱和或爆炸的风险
```

```mermaid
flowchart TD
  init[初始化 Linear 权重] --> probe[前向一个探测批次]
  probe --> std[测量隐藏标准差]
  std --> ok{散布可用?}
  ok -->|是| train[训练]
  ok -->|否| change[更换方案或尺度]
```

一次设种子的过大初始化日志以巨大损失起步：

```text
--- Init stress test: large ---
  epoch 001  train=44.3924  val=18.0377  acc=0.513
  epoch 015  train=0.3410  val=0.2125  acc=0.968
  epoch 028  train=0.1422  val=0.1619  acc=0.987
```

第 1 轮准确率接近随机猜测，损失巨大。后续轮次恢复了。以狂野损失起步的训练日志，是检查初始化的理由。

### BatchNorm

`nn.BatchNorm1d(width)` 在批次上归一化每个隐藏通道，然后施加可学习的缩放与平移。训练期间它使用批次统计量，并更新滑动均值与方差。评估期间它使用那些滑动统计量。

```text
train:  用当前批次归一化，更新滑动统计量
eval:   用已存储的滑动统计量归一化
```

这就是一旦 BatchNorm 进入堆叠，`model.train()` 与 `model.eval()` 就成为必需的原因。实验把 BatchNorm 插入每个隐藏线性映射之后、激活之前。

一次设种子的 BatchNorm 运行打印：

```text
--- Deep MLP + BatchNorm ---
  epoch 001  train=0.3494  val=0.5171  acc=0.744
  epoch 015  train=0.1532  val=0.0558  acc=0.987
  epoch 028  train=0.1018  val=0.0647  acc=0.974
  final val accuracy=0.974
```

在这个小而尺度良好的二维问题上，BatchNorm 是可选的。深层 ReLU 模型已经达到高准确率。当层更深、批次更大，或激活漂移时，BatchNorm 更清楚地证明自己的价值。实验仍包含它，好让你在可工作的堆叠中看见该模块，并让 `eval()` 成为真实要求。

```mermaid
flowchart LR
  lin[Linear] --> bn[BatchNorm1d]
  bn --> act[激活]
  act --> next[下一层]
```

BatchNorm 对批次的依赖意味着大小为 1 的批次是糟糕的训练批次。实验使用批次大小 32。

### Dropout

`nn.Dropout(p)` 在训练期间把随机子集的激活置零，并缩放幸存值，使期望值保持相近。评估期间它变成恒等映射。

```text
train:  随机掩码，保留概率 1-p
eval:   激活原样通过
```

实验使用 `dropout_p=0.35`。一次设种子的运行打印：

```text
--- Deep MLP + Dropout p=0.35 ---
  epoch 001  train=0.9063  val=0.5652  acc=0.571
  epoch 015  train=0.1965  val=0.0877  acc=0.981
  epoch 028  train=0.1056  val=0.0360  acc=1.000
  final val accuracy=1.000
Dropout train acc with masks on=0.970  eval mode=0.970
```

这次运行中，掩码开启的训练准确率与 eval 模式训练准确率都打印 `0.970`。Dropout 仍然改变前向传播；这两个数字在其他种子上可能不同。这次测量存在，是为了让你记得在引用分数之前先设置模式。

```mermaid
flowchart TD
  h[隐藏激活] --> mode{model.train?}
  mode -->|是| mask[施加随机 dropout 掩码]
  mode -->|否| ident[恒等]
  mask --> next[下一层]
  ident --> next
```

Dropout 是一种正则化器。第 10 章在微小、嘈杂的训练集上研究过拟合，那种噪声注入在那里更重要。这里灯笼表足够大、足够干净，Dropout 主要用来讲授 train/eval 区别。

### 决策面

`plot_decision_surface` 在验证范围上构建 220×220 网格，在每个网格点预测类别，并在验证散点下方绘制填充等值区域。线性决策面是半平面。深层 ReLU 决策面包裹核心。

```text
深层决策面，示意

  111111111111
  111000000111
  110000000011
  111000000111
  111111111111
```

把决策面与准确率一起读。高准确率配上追逐噪声的锯齿决策面，是第 10 章的警告。在本实验中，深层决策面应当看起来像一个圆盘。

## 完整示例：走读实验

把 `code/ch09_deep_mlp/main.py` 打开在本节旁边。

### 步骤 1 — 数据与基线

`main` 设种子，构建灯笼表，按 70 / 30 划分，打印形状与类别均衡，并写出散点图。训练 loader 打乱大小为 32 的批次。线性基线训练 `COMPARE_EPOCHS = 28`。

### 步骤 2 — 深层 ReLU 参照

参照深层模型使用 ReLU、无 BatchNorm、无 Dropout、Kaiming 初始化，以及 `EPOCHS = 60`。这是清楚显示弯曲边界的长跑。

### 步骤 3 — 激活扫描

四个全新模型训练 28 轮。ReLU 得到 Kaiming。其余得到 Xavier。每次运行打印自己的日志，并存储验证准确率。

### 步骤 4 — 初始化探测与压力测试

四种方案在不训练的情况下被探测。然后过小与过大方案训练 28 轮。把探测标准差与第一轮损失比较。

### 步骤 5 — BatchNorm 与 Dropout

每个变体从全新的 Kaiming 初始化训练 28 轮。汇总之后，Dropout 模型在训练集上以 train 模式与 eval 模式分别打分。

### 步骤 6 — 汇总与图

一次设种子的汇总打印：

```text
linear baseline     0.506
deep ReLU           0.994
activation relu     0.974
activation tanh     1.000
activation sigmoid  0.776
activation gelu     0.968
tiny init           0.974
large init          0.987
BatchNorm           0.974
Dropout             1.000
```

| 文件 | 它显示什么 |
|------|------------|
| `lantern_halo_data.png` | 两个类别 |
| `linear_loss.png` | 线性基线验证交叉熵 |
| `deep_relu_loss.png` | 深层 ReLU 验证交叉熵 |
| `batchnorm_loss.png` | BatchNorm 验证交叉熵 |
| `dropout_loss.png` | Dropout 验证交叉熵 |
| `linear_surface.png` | 直线决策面 |
| `deep_relu_surface.png` | 弯曲的深层 ReLU 决策面 |
| `batchnorm_surface.png` | BatchNorm 决策面 |

### 形状日志

```text
batch x            (32, 2)
after first Linear (32, 20)
after activation   (32, 20)
logits             (32, 2)
labels             (32,) int64
```

`CrossEntropyLoss` 需要那些整数标签。两个 logits 保持未归一化。

## 深层堆叠如何构建径向分数

光晕任务几乎是半径的函数。一个有用的隐藏单元可以在 `|x0|` 很大时点火，另一个在 `|x1|` 很大时点火，更晚的层可以把这些响应组合成“远离原点”。ReLU 让这些片段容易勾画：权重接近 `(1, 0)` 且偏置为负的单元，在右半平面点火；另一个在左半平面点火；更晚的单元把它们混合。

```text
第 1 层: 半平面检测器
第 2 层: 角与带
第 3 层: 类似环带的分数
头部:    核心对光晕的 logits
```

```mermaid
flowchart LR
  xy[x0, x1] --> half[半平面 ReLU]
  half --> combo[组合]
  combo --> ring[径向分数]
  ring --> cls[两个 logits]
```

你不需要手工设计那些单元。当结构能够表示它们、并且初始化让梯度流动时，训练会发现它们。线性基线无法表示它们，这就是它的决策面保持直线切割的原因。

两层心智图像对本章已经足够。你不会从已训练权重中提取干净的半径公式。决策面图是实用的检查工具。

## 训练模式、评估模式与被引用的准确率

第 05 章已经切换过模式。本章是这次切换改变数字的地方。

```text
accuracy()            调用 model.eval()，然后 argmax
accuracy_train_mode() 让 Dropout 掩码保持激活
```

`train_classifier` 内部的验证日志在计算验证损失之前调用 `model.eval()`，然后 `accuracy` 也设置 eval 模式。汇总之后，实验故意在训练行上，分别在掩码开启与掩码关闭时给 Dropout 模型打分。每当存在随机正则化器时，就抄下这一对数字。

BatchNorm 增加第二个理由。在 train 模式下，验证批次会用自己的均值与方差归一化，因此分数会依赖批次组成。在 eval 模式下，使用训练期间收集的滑动平均。实验的 `evaluate` 风格辅助函数必须保持 `model.eval()`。

```mermaid
flowchart TD
  score[需要一个被引用的准确率] --> eval[model.eval]
  eval --> nograd[no_grad]
  nograd --> fwd[前向]
  fwd --> argmax[对 logits 做 argmax]
```

## 损失曲线给准确率补充了什么

准确率是阈值化指标。交叉熵观察置信度。深层 ReLU 日志显示第 15 轮验证准确率 `0.981`、第 30 轮 `0.994`，而验证损失仍在移动。模型可以保持相同的 argmax 标签，同时变得更自信或更不自信。两者都要画。第 10 章会为此用验证**损失**做早停。

```text
准确率高，损失仍在下降   -> 标签稳定，置信度在改进
准确率高，损失在上升     -> 标签相同，置信度变差或出现新错误
准确率卡在 0.50          -> 看决策面；模型可能是线性的
```

## 常见错误

**堆叠线性层却不加激活。**  
复合仍然是线性的。光晕任务会停在随机猜测附近。

**在一轮之后就评判线性基线。**  
给它与比较运行相同的预算。在本实验中，即使经过 28 轮，它仍停在 0.50 附近。

**在深层堆叠中使用 Sigmoid，并保持 ReLU 的学习率习惯。**  
饱和的 sigmoid 会减慢学习。观察第一轮损失与隐藏标准差。

**改了激活之后仍留下默认初始化。**  
让 Kaiming 与 ReLU 匹配，让 Xavier 与类似 Tanh 的单元匹配，或者至少测量隐藏标准差。

**在 train 模式下评估 BatchNorm 或 Dropout。**  
验证准确率于是依赖批次统计量或随机掩码。调用 `model.eval()`。

**训练下一轮时没有 `model.train()`。**  
评估之后要切回去，否则 Dropout 与 BatchNorm 会停在 eval 行为中。

**BatchNorm 配微小批次。**  
来自一两行的通道统计量是嘈杂的。保持合理的批次大小。

**把恢复了的过大初始化运行读成“初始化无关紧要”的证明。**  
第 1 轮损失是 `44`。更难的任务可能无法恢复。

**比较来自不同 epoch 预算的激活分数。**  
实验的深层 ReLU 参照使用 60 轮。扫描使用 28 轮。对照各自的预算阅读每一块。

**忘记线性基线图。**  
准确率 0.506 是数字。直线决策面是解释这个数字的画面。

一份简短审计：

```text
1. 画出两个类别
2. 训练线性基线
3. 确认深层模型使用了激活
4. 初始化后打印第一层隐藏标准差
5. 更新时使用 model.train()
6. 打分时使用 model.eval()
7. 绘制决策面
```

## 练习

1. **半径特征。** 增加第三个输入 `sqrt(x0^2 + x1^2)`，并重新训练线性基线。准确率是否离开 0.50？这对特征工程对深度说明了什么？

2. **无激活。** 把 `DeepMLP` 中的每个激活换成 `nn.Identity()`。记录验证准确率。

3. **宽度 4。** 设置 `HIDDEN_WIDTH = 4`，并重新训练深层 ReLU 模型 60 轮。决策面是否仍包裹核心？

4. **Sigmoid 预算。** 把 Sigmoid 模型训练 60 轮。准确率是否追上 ReLU 扫描？

5. **训练后的初始化探测。** 在已训练的深层 ReLU 模型上测量第一层隐藏标准差。散布相对未训练的 Kaiming 探测如何变化？

6. **Dropout p。** 分别用 `dropout_p=0.0`、`0.35` 与 `0.7` 训练。记录第 28 轮的验证准确率。

7. **Eval 模式错误。** 在 `model.train()` 仍激活时，多次给 BatchNorm 模型打分。准确率是否抖动？

8. **决策网格。** 把网格从 220 改成 40 并重新绘制。出现了什么视觉伪影？

9. **学习率。** 分别用 `LEARNING_RATE = 0.001` 与 `0.05` 训练深层 ReLU 模型。记录第 28 轮准确率。

10. **参数量。** 统计宽度 20、无 BatchNorm、无 Dropout 的 `DeepMLP` 参数。用一段短脚本确认。

11. **类别对调。** 把核心重新标为 1、光晕重新标为 0。深层模型是否仍达到高准确率？

12. **决策面日志。** 对线性、深层 ReLU 与 BatchNorm 决策面，各写一句话描述你看见的边界。

## 小结

深层 MLP 把仿射映射与非线性叠在一起。没有非线性，深度会塌缩成线性模型。灯笼—光晕实验把这一点变得具体：线性基线停在验证准确率 `0.506`，深层 ReLU 模型以圆盘状决策面达到 `0.994`。

激活与初始化控制信号如何穿过堆叠。设种子的扫描在 28 轮预算上更偏向 Tanh 与 ReLU，而不是 Sigmoid。过小初始化把第一层隐藏标准差塌缩到 `0.0017`。过大初始化以巨大损失起步，并在这个容易任务上稍后恢复。BatchNorm 与 Dropout 会在 `train()` 与 `eval()` 之间改变前向传播。只在 eval 模式下引用分数。

第 10 章保留深层分类器，并询问当容量很高、训练集又小又嘈杂时会发生什么。

## 第 10 章预告：正则化与模型选择

第 10 章在微小的双月集合上训练宽 MLP。训练准确率可以达到 1.0，而验证损失上升。你将观察那条过拟合曲线，恢复早停检查点，加入权重衰减，比较微型 MLP，并搜索学习率与衰减值的小网格。验证做选择。测试只报告一次。

```mermaid
flowchart LR
  deep[第 09 章深层 MLP] --> over[高容量，小数据]
  over --> stop[早停]
  over --> decay[权重衰减]
  stop --> search[超参数搜索]
  decay --> search
```

保持 `model.eval()` 与验证曲线。第 10 章的早停规则，就是第 05 章的检查点规则，应用到一个能够记忆的模型上。
