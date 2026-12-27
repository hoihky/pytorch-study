# 第 07 章 — 回归网络

> 配套代码：`code/ch07_regression_networks/main.py`  
> 在仓库根目录运行：`python -m code.ch07_regression_networks.main`

第 06 章在小型全批量玩具上选择了损失和优化器。本章把那些仪器用到**单输出回归**上：若干数值输入，一个连续目标。模型要么是线性映射，要么是浅层多层感知机。训练循环就是第 05 章的循环。新的问题是架构上的和数值上的。什么时候一条直线就够了？如果输入保持原始单位会发生什么？在网络于缩放值上训练之后，你如何用原始目标单位报告误差？

配套实验从灯照小时、湿度和肥料预测温室茎长。生成器是本书原创的。这套工作流可以迁移到任何答案是一个量的表格。

## 学习目标

学完本章后，你应当能够：

- 把一张表表述为单输出回归，特征为 `(N, F)`，目标为 `(N, 1)`。
- 用 `nn.Module` 构建线性回归器和单隐藏层 MLP。
- 计算两个模型的参数量，并让批次形状穿过前向传播时保持匹配。
- 解释为什么 ReLU 隐藏层能够拟合线性映射错过的弯曲和交互。
- 只用在训练划分上拟合的统计量，标准化特征和目标。
- 用 SGD 在原始数据和缩放数据上训练线性模型，并解释学习率的差别。
- 用 MSE 或 MAE 训练 MLP，然后用厘米报告 MSE、MAE 和 RMSE。
- 在引用人类可读误差之前，对预测做逆变换。
- 阅读预测对真实值的图，以及留下的残差弯曲。

## 如何运行实验

在仓库根目录、安装好 `requirements.txt` 之后：

```bash
python -m code.ch07_regression_networks.main
```

脚本为这次运行设定种子，训练四个模型，打印验证摘要，并在 `code/ch07_regression_networks/outputs/` 下写出图像。

```mermaid
flowchart LR
  table[温室表] --> split[训练 / 验证划分]
  split --> scale[仅用训练集的标准化器]
  scale --> raw[原始数据上的线性 SGD]
  scale --> lin[缩放数据上的线性 SGD]
  scale --> mse[用 MSE 训练的 MLP]
  scale --> mae[用 MAE 训练的 MLP]
  raw --> report[厘米指标与图像]
  lin --> report
  mse --> report
  mae --> report
```

## 动机：答案是一个量

许多有用的问题询问一个数字：

- 这根茎到周五会有多长？
- 一次烘焙周期会花多少分钟？
- 灌装之后一只罐子能装多少升？

输入是测量。输出是连续的。分类会把那些答案塞进箱子。回归保留量级。

```text
lamp_hours   humidity_pct   fertilizer_g   |   stem_cm
    11.2            64.0            1.8    |     22.4
     4.5            81.5            3.1    |     18.9
    14.0            42.0            0.7    |     16.1
```

```mermaid
flowchart LR
  x[三项测量] --> f[回归网络]
  f --> yhat[预测的茎长]
  yhat --> loss[与测得的长度比较]
  loss --> upd[更新权重]
```

一个健康的第一直觉是拟合一条直线。线性模型是基线。本章其余部分询问温室曲面是否弯曲，以及在任何一个模型得到公平机会之前，原始单位是否会与优化器对抗。

## 核心概念

### 作为形状契约的单输出回归

实验抽取 `N_SAMPLES = 360` 株植物。特征形状为 `(360, 3)`。目标形状为 `(360, 1)`。额外的目标轴是有意的：`nn.Linear(..., 1)` 返回 `(B, 1)`，匹配的形状可以防止 `(B, 1)` 与 `(B,)` 之间的无声广播。

```text
train X=(270, 3) y=(270, 1)
val   X=(90, 3) y=(90, 1)
```

划分把前 75% 的行留给训练，其余留给验证。生成器已经通过随机抽样完成了打乱。后面的章节会保留第三份测试部分；本实验用验证作为留出报告，好让四方比较保持简短。

| 任务 | 最后一层 | 训练损失 | 报告 |
|------|----------|----------|------|
| 二分类 | 1 或 2 个 logits | BCE 或 CE | 准确率、召回率 |
| 单输出回归 | 1 个线性单元 | MSE 或 MAE | MAE、RMSE |
| 多输出回归 | K 个线性单元 | 对 K 求 MSE | 逐目标 MAE |

第 08 章会加宽最后一层。本章保持一个输出，好让图保持容易阅读。

### 线性回归器

线性模型计算

```text
stem_hat = w1 * lamp + w2 * humidity + w3 * fertilizer + b
```

写成矩阵形式，形状为 `(B, 3)` 的一批 `X` 变成 `X W + b`，其中 `W` 的形状为 `(3, 1)`。PyTorch 把这个映射存放在 `nn.Linear(3, 1)` 中。实验把它包起来，好让每一次实验都能调用同一个训练函数：

```python
class LinearRegressor(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
```

```mermaid
flowchart LR
  lamp[灯照小时] --> sum[加权和 + 偏置]
  hum[湿度] --> sum
  fert[肥料] --> sum
  sum --> stem[茎长]
```

参数量：`3 * 1 + 1 = 4`。四个数字可以倾斜一个平面。它们无法把它弯曲。

实验的生成器被有意做成略带弯曲。茎长随灯照小时上升，然后增益放缓，并在灯开得过久时转向下降。肥料也与灯照小时交互。线性模型可以学到平均斜率。留下的误差是系统性的。

```text
茎长对灯照小时，其他输入接近平均

  茎长
    |              ****
    |          ****
    |       ***
    |     **
    |   **
    | **
    +------------------- 灯照小时
         直线会继续爬升
         真实曲线先上升，然后放缓
```

无论如何都要训练线性基线。如果它已经满足误差预算，额外容量就是可选的。如果残差图仍在弯曲，MLP 就有工作可做。

### 浅层 MLP

本章中的浅层 MLP 意味着一个隐藏层、一个非线性、一个线性读出：

```text
h     = ReLU(X W1 + b1)     形状 (B, 16)
y_hat = h W2 + b2           形状 (B, 1)
```

```python
class ShallowMLP(nn.Module):
    def __init__(self, in_features: int, hidden_width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

ReLU 保留每个隐藏分数的正的部分，并把其余部分置零：

```text
ReLU(z) = max(z, 0)

      |     /
      |    /
      |   /
      |  /
------+---------- z
```

不同的隐藏单元在不同区域激活。读出把那些片段混合成一个弯曲的曲面。

```mermaid
flowchart LR
  x[3 个输入] --> fc1[Linear 3 到 16]
  fc1 --> relu[ReLU]
  relu --> fc2[Linear 16 到 1]
  fc2 --> y[茎长]
```

宽度为 16 时的参数量：

```text
第一层：  3*16 + 16 = 64
读出：   16*1  +  1 = 17
合计：                    81
```

一个批次穿过各层的形状：

```text
X        (32, 3)
hidden   (32, 16)
ReLU     (32, 16)
y_hat    (32, 1)
y        (32, 1)
```

八十一个参数仍然是一个小模型。几百行就可以在笔记本上训练它。

### MSE、MAE、RMSE，以及训练与报告的拆分

第 06 章定义了训练损失。本实验把它们用作回归目标，然后用原始单位报告三个指标：

```text
MSE  = mean( (y_hat - y)^2 )
MAE  = mean( |y_hat - y| )
RMSE = sqrt(MSE)
```

RMSE 生活在厘米里。如果 RMSE 是 `0.53`，典型的平方误差摘要大约是半厘米。

```mermaid
flowchart TD
  pred[y_hat] --> res[残差]
  true[y] --> res
  res --> mse[MSE]
  res --> mae[MAE]
  mse --> rmse[RMSE]
```

实验用 `nn.MSELoss()` 训练一个 MLP，用 `nn.L1Loss()` 训练另一个。训练之后，两个模型都用厘米计的 MSE、MAE 和 RMSE 打分。用你真正想要的代价去训练。报告若干指标。说明训练期间使用了哪一种损失。

```text
真实茎长 20.0 cm
模型 A   21.5 cm    绝对值 1.5    平方 2.25
模型 B   24.0 cm    绝对值 4.0    平方 16.0

MSE 对模型 B 的惩罚远大于 MAE。
```

### 特征缩放与目标缩放

实验打印原始训练统计量：

```text
raw feature means: [ 8.918 62.989  2.265]
raw feature stds:  [ 4.129 16.791  1.218]
```

湿度生活在 63 附近，散布大约 17。肥料生活在 2.3 附近，散布大约 1.2。梯度下降按与权重相乘的那个输入，成比例地更新权重。于是一个学习率必须服务数值大小差别很大的各列。

```text
未缩放的卡通

  损失
    | \                    /
    |  \                  /
    |   \______          /
    |          \________/     沿大尺度轴的长谷
    +------------------------
```

标准化只使用训练统计量：

```text
x_scaled = (x - mean_train) / std_train
```

实验的标准化器运行之后：

```text
scaled feature means: [ 0.  0. -0.]
scaled feature stds:  [1. 1. 1.]
target mean=21.808  std=6.879
```

目标也被标准化。网络随后预测茎长的 z 分数。指标在打印之前换回厘米。

```mermaid
flowchart TD
  split[拆分训练与验证] --> fit[在训练集上拟合标准化器]
  fit --> tx[变换训练 X 和 y]
  fit --> vx[变换验证 X 和 y]
  tx --> train[训练]
  vx --> eval[评估]
  eval --> inv[逆变换到厘米]
```

`FeatureScaler` 存储 `mean_` 和 `std_`，把接近零的 std 下限设为 `1.0`，并在 `fit` 之前拒绝变换。`inverse_transform` 恢复原始单位：

```text
x_raw = x_scaled * std + mean
```

两条规则让缩放保持诚实：

1. 只在训练行上拟合。
2. 把那些冻结统计量应用到验证，以及任何后续推理行。

### 为什么线性比较使用 SGD

SGD 直接感受特征尺度。Adam 会重新缩放每个参数的步长，并可能把问题暂时藏起来。因此实验用普通 SGD 隔离缩放：

| 运行 | 数据 | 优化器 | 学习率 |
|------|------|--------|--------|
| 线性原始 | 原始 X 和原始 y | SGD | `0.00015` |
| 线性缩放 | 缩放 X 和缩放 y | SGD | `0.08` |

原始运行需要很小的速率，以免湿度列把更新炸开。缩放运行可以迈出大得多的一步。同样的架构，同样的 80 个 epoch 预算，不同的数值衣着。

一次带种子的运行打印了：

```text
linear SGD raw            MSE=9.8514  MAE=2.6373  RMSE=3.1387
linear SGD scaled         MSE=1.7943  MAE=1.0242  RMSE=1.3395
```

缩放挽救了线性 SGD 拟合。缩放并没有发明弯曲。缩放直线之后剩下的差距，就是 MLP 的工作。

```mermaid
flowchart LR
  raw[原始列] --> tiny[很小的 SGD 步]
  tiny --> slow[留下的误差]
  scaled[标准化后的列] --> brisk[更大的 SGD 步]
  brisk --> floor[线性模型到达它的误差下限]
```

### 训练循环与厘米指标

`train_regressor` 是专门用于回归的第 05 章循环。每个 epoch 在大小为 32 的打乱小批量上训练，然后在完整验证张量上记录验证损失。MLP 运行默认使用 Adam，学习率 `0.02`，80 个 epoch。该函数记录第 1 个 epoch、每第 20 个 epoch，以及最后一个 epoch。

`run_experiment` 训练，在验证特征上预测，可选地对预测做逆变换，并对照原始验证目标打分。最后这个细节很重要。在 z 分数目标上的验证 MSE `0.005`，并不是 `0.005` cm。

```text
缩放后的验证 MSE     用于训练曲线
厘米 MAE             用于人类摘要
```

```mermaid
sequenceDiagram
  participant S as 标准化器
  participant M as 模型
  participant R as 报告
  S->>M: 缩放后的训练批次
  M->>M: backward 与 step
  S->>M: 缩放后的验证 X
  M->>S: 缩放后的预测
  S->>R: 厘米预测
  R->>R: 对照原始 y 的 MSE、MAE、RMSE
```

## 完整示例：走一遍实验

打开 `code/ch07_regression_networks/main.py`，放在本节旁边。

### 步骤 1 — 种子、设备、图像

`main` 调用 `set_seed(42)`，选择设备，并创建 `outputs/`。在没有 CUDA 的笔记本上打印 `device=cpu` 是预期之中的。

### 步骤 2 — 温室表与划分

`make_greenhouse_batch` 在 `[2, 16]` 中抽取灯照小时，在 `[35, 90]` 中抽取湿度，在 `[0.2, 4.5]` 中抽取肥料。隐藏配方混合线性项、一个交互项 `lamp * fertilizer`，以及一个二次灯照惩罚，然后加入标准差为 `0.35` 的噪声。训练并不需要这份配方。你需要记住的是配方是弯曲的。

`plot_feature_scales` 写出 `raw_feature_scales.png`，即三个原始输入的箱线图。在信任任何未缩放运行之前，先读那张图。如果一个箱子比另一个高许多倍，缩放就属于流水线。

### 步骤 3 — 在训练行上拟合标准化器

`x_scaler` 和 `y_scaler` 只看见 `x_train` 和 `y_train`。验证数组用那些冻结统计量变换。目标在穿过标准化器时保持形状 `(N, 1)`。

### 步骤 4 — 四次实验

| 名称 | 模型 | 数据 | 优化器 | 训练损失 |
|------|------|------|--------|----------|
| Linear + SGD on RAW features | Linear | raw | SGD | MSE |
| Linear + SGD on SCALED features and target | Linear | scaled | SGD | MSE |
| Shallow MLP on SCALED data + MSE | MLP | scaled | Adam | MSE |
| Shallow MLP on SCALED data + MAE | MLP | scaled | Adam | MAE |

运行 1 和 2 隔离缩放。运行 3 和 4 隔离架构和损失，缩放保持固定。

### 步骤 5 — 阅读一份 MLP 日志

一次带种子的 MSE 训练 MLP 打印了：

```text
--- Shallow MLP on SCALED data + MSE ---
  epoch 001  train=0.7655  val=0.2182
  epoch 020  train=0.0040  val=0.0052
  epoch 040  train=0.0030  val=0.0049
  epoch 060  train=0.0037  val=0.0053
  epoch 080  train=0.0031  val=0.0059
  val MSE=0.2787  MAE=0.4250  RMSE=0.5279
```

epoch 损失处在缩放后的目标单位里。最后一行处在厘米里。把这两种尺度混在一起，是常见的阅读错误。

原始线性运行的验证 MSE 从 `43.8185` 开始，结束于 `9.8514`。缩放线性运行的缩放验证 MSE 从 `0.1654` 开始，结束于接近 `0.0379`，逆变换之后变成 `1.7943`。

### 步骤 6 — 四行摘要

```text
linear SGD raw            MSE=9.8514  MAE=2.6373  RMSE=3.1387
linear SGD scaled         MSE=1.7943  MAE=1.0242  RMSE=1.3395
shallow MLP MSE           MSE=0.2787  MAE=0.4250  RMSE=0.5279
shallow MLP MAE-train     MSE=0.2248  MAE=0.3769  RMSE=0.4741
```

把这张表读成一个故事：

1. 缩放挽救了线性 SGD 运行。
2. MLP 以很大幅度削减了缩放后的线性误差，这与弯曲的生成器相符。
3. 用 MAE 训练的 MLP 给出了最低的 MAE，而这正是那份损失被要求去追逐的指标。

精确小数可能随设备和库版本移动。排名才是要学的课。

### 步骤 7 — 图像

| 文件 | 展示内容 |
|------|----------|
| `raw_feature_scales.png` | 原始输入的箱线图 |
| `linear_raw_loss.png` | 原始线性验证 MSE |
| `linear_scaled_loss.png` | 缩放线性验证 MSE |
| `mlp_mse_loss.png` | 缩放单位下的 MLP 验证 MSE |
| `mlp_mae_loss.png` | 缩放单位下的 MLP 验证 MAE |
| `mlp_vs_lamp_hours.png` | 验证茎长对灯照小时，并叠加 MLP |
| `linear_pred_vs_true.png` | 缩放线性的预测对真实值 |
| `mlp_pred_vs_true.png` | MLP 的预测对真实值 |

```text
预测对真实值，健康的拟合

  预测
    |           *
    |        * *
    |      **
    |    **
    |  **
    +------------- 真实
```

```text
预测对真实值，欠拟合或尺度错误

  预测
    |  ********     预测卡在一条窄带里
    |
    +------------- 真实
```

在 `mlp_vs_lamp_hours.png` 上，寻找一条先上升然后放缓的曲线。一条直线叠加会错过那个弯曲。

## 训练之后的推理

训练是回归的一半。推理取一株新植物，应用**训练**标准化器，运行 `model.eval()`，并对输出做逆变换。

```text
新的原始行
  -> x_scaler.transform
  -> model forward
  -> y_scaler.inverse_transform
  -> 以厘米计的茎长
```

```mermaid
flowchart LR
  raw[新的原始行] --> xs[训练特征标准化器]
  xs --> net[处于 eval 模式的模型]
  net --> z[缩放后的预测]
  z --> cm[目标逆标准化器]
```

如果你忘记逆变换，打印出的 `0.4` 是一个 z 分数。厘米值是 `0.4 * 6.879 + 21.808`。把标准化器对象和权重保存在一起。只存储 `state_dict` 的检查点，对这条流水线是不完整的。

## 在线性模型与浅层 MLP 之间选择

```mermaid
flowchart TD
  start[新的回归表] --> scale[用训练统计量缩放]
  scale --> lin[训练线性基线]
  lin --> check{验证误差可接受吗？}
  check -->|是| keep[保留线性模型]
  check -->|否| mlp[训练浅层 MLP]
  mlp --> cmp[比较验证 MAE 和 RMSE]
  cmp --> pick[保留满足需求的更简单模型]
```

线性模型更容易解释：每个权重是缩放单位里的一个斜率。MLP 可以拟合弯曲，而它的隐藏单元更难叙述。当验证差距很小时，优先线性模型。当残差图仍显示一条曲线时，优先 MLP。

宽度 16 是起点。如果 MLP 欠拟合，试 32。如果它过拟合，第 10 章会加入正则化。本章的工作是让两个基线都跑起来，并用厘米阅读它们的误差。

## 常见错误

**用普通 SGD 把特征留在原始尺度上。**  
湿度可能主导更新。缩放各列。实验中原始学习率 `0.00015` 就是这种不匹配的症状。

**在所有行上拟合标准化器。**  
验证统计量泄漏进训练。只在训练集上拟合。

**把缩放后的损失当作厘米来引用。**  
本实验中的 epoch 日志是缩放后的。逆变换之后的摘要行才是厘米。

**忘记对预测做逆变换。**  
茎长的 z 分数并不是茎长。

**对连续目标使用交叉熵。**  
茎长需要 MSE 或 MAE。

**让 `y` 和 `y_hat` 的形状漂移。**  
把两者都保持为 `(B, 1)`。

**只凭训练损失就宣布 MLP 更好。**  
比较以厘米计的验证 MAE 和 RMSE。

**跳过线性基线。**  
如果直线已经解决任务，MLP 就在没有理由的情况下增加复杂度。

**在一次编辑里同时改批量大小、学习率和架构。**  
改一个旋钮，重新运行，写下什么移动了。

**在 `model.train()` 仍激活时评估。**  
这个 MLP 中 dropout 是关闭的，而 `eval()` 仍然是正确的推理模式。第 09 章会让这一区分成为必须。

**把原始线性 MSE 与缩放后的 epoch MSE 比较。**  
`9.8514` 是厘米。`0.0379` 是缩放单位。比较之前先换算。

一份调试检查清单：

```text
1. 打印 X 和 y 的形状以及几行原始数据
2. 确认标准化器均值来自训练集
3. 检查预测和目标形状
4. 绘制预测对真实值
5. 把残差对灯照小时作图
6. 在同一划分上比较线性模型与 MLP
7. 每次改动之后用固定种子重新运行
```

```text
残差对灯照小时

  残差
    |  *           *
    |    *       *
    |      *   *
    |        *
    +---------------- 灯照小时
         U 形：留下的弯曲
```

## 练习

1. **抄写摘要。** 运行实验并抄写四行验证摘要。标出哪一次运行使用了原始特征。

2. **宽度扫描。** 把 `HIDDEN_WIDTH` 设为 4，再设为 32。记录 MLP RMSE。在这张表上，哪一个宽度就够了？

3. **在缩放直线上使用 Adam。** 用 Adam 训练缩放后的线性模型，保持缩放数据。Adam 会缩小与 SGD 缩放运行的差距吗？

4. **不做目标缩放。** 保留特征缩放，把 `y` 留在厘米里，并用 MSE 训练 MLP。第一个 epoch 的损失发生了什么？

5. **第四个输入。** 增加从 5.5 到 7.5 抽取的 `soil_ph`，并在生成器中加入一个很小的线性项。缩放后的线性模型会改善吗？

6. **残差图。** 把缩放后线性模型的验证残差对灯照小时作图。描述形状。

7. **用 Tanh 代替 ReLU。** 更换 MLP 激活。验证 RMSE 会移动吗？

8. **推理函数。** 写一个短函数，接收一行原始植物数据并返回厘米，使用训练好的 MLP 和两个标准化器。

9. **手算 RMSE。** 从缩放线性运行打印出的 MSE 计算 RMSE，并确认它与 `1.3395` 一致。

10. **学习率故事。** 解释为什么原始 SGD 速率是 `0.00015`，而缩放 SGD 速率是 `0.08`。

11. **用 MAE 训练却看 MSE。** 用 MAE 训练的 MLP 给出 MSE `0.2248`，低于用 MSE 训练的 MLP 的 `0.2787`。这是否意味着 MAE 永远是更好的训练损失？你接下来会检查什么？

12. **形状日记。** 对 MLP 的一个训练批次，写出每一层之后的形状。

## 小结

单输出回归把一行特征映射到一个连续数字。线性网络是正确的第一模型。浅层 MLP 加入一个隐藏层和一个非线性，好让映射可以弯曲。MSE 和 MAE 测量出错的不同代价。用你真正想要的代价去训练，并在留出数据上用原始单位报告若干指标。

特征缩放是流水线的一部分。温室实验展示了湿度、灯照小时和肥料处在不同范围上，并展示了标准化之后 SGD 学得更快。只在训练行上拟合标准化器，在引用厘米之前做逆变换，并在每一个 MLP 旁边保留一个线性基线。

带种子的摘要用四行讲完了那个故事：原始线性 RMSE `3.14` cm，缩放线性 RMSE `1.34` cm，MSE 训练 MLP 的 RMSE `0.53` cm，MAE 训练 MLP 的 MAE `0.38` cm。第 08 章保持回归设定并加宽输出。

## 第 08 章预告：多元回归

第 08 章保持表格输入，并一次询问若干相关数字。一艘港湾渡轮从四个输入产生渡航时间、燃料用量和甲板温度。你将比较三个独立线性模型、一个带多输出头的共享主干，以及一个带分开头的共享主干。原始单位下的逐目标 MAE 将决定哪一种架构配得上它的参数。

```mermaid
flowchart LR
  one[第 07 章一个输出] --> many[第 08 章三个输出]
  many --> ind[独立线性组]
  many --> shared[共享主干]
  shared --> heads[一个头或多个头]
```

保持厘米习惯。第 08 章标准化每一个目标列，在缩放目标上用 MSE 训练，并在报告每个输出的 MAE 和 RMSE 之前做逆变换。
