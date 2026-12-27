# 第 03 章 — PyTorch 张量

> 配套代码：`code/ch03_tensors/main.py`  
> 在仓库根目录运行：`python -m code.ch03_tensors.main`

第 01 章建立了数学词汇：向量、矩阵、导数和链式法则。第 02 章把这套词汇放进了 NumPy 数组。本章把同样的想法移到 **PyTorch 张量**上——后续章节将训练、组批，并把它们送进神经网络的那些对象。

张量看起来像 NumPy 数组，这是有意为之。对学习真正重要的差别在于：张量可以存放在 GPU 上，记住自己是如何被计算出来的，并在一次反向传播之后报告梯度。这三项能力，支撑着本书每一个训练循环。

## 学习目标

学完本章后，你应当能够：

- 从 Python 列表、区间、随机抽样和 NumPy 数组创建张量
- 读取并更改 `shape`、`dtype` 和 `device`
- 用你在 NumPy 中养成的同样习惯，对张量做索引、切片和掩码
- 预测一次广播运算的结果，并与 NumPy 核对
- 在 NumPy 数组与 CPU 张量之间转换，并且避免意外的共享写入
- 用 `requires_grad=True` 标记参数，并对标量损失调用 `.backward()`
- 为一段短表达式画出计算图，并标注叶张量
- 解释为什么梯度会累加，以及为什么一次训练步骤要清空 `.grad`
- 识别会破坏反向传播的原地写入
- 用**手工 SGD** 拟合线性模型：张量运算、自动求导，以及手写更新；不使用 `nn.Module`，也不使用 `torch.optim`

## 动机：为什么需要张量

NumPy 的线性拟合已经能工作。第 02 章可以用向量化算术估计斜率和截距。训练仍然多要一项工作，而且这项工作会随着模型加深而变得昂贵：在预测和损失之后，每个参数都需要一个梯度。

训练循环有四项工作：

1. 用当前参数计算预测
2. 衡量这个预测错了多少
3. 询问每个参数对误差贡献了多少
4. 沿着减小误差的方向，把参数轻轻推动一点

你可以像第 01 章对一条直线所做的那样，手工推导每一个梯度。PyTorch 则记录前向计算，并沿着这份记录往回走。这套记录系统叫做**自动求导**（autograd）。

```mermaid
flowchart LR
  data[输入张量] --> fwd[前向计算]
  params[带 requires_grad 的参数] --> fwd
  fwd --> loss[标量损失]
  loss --> bwd[loss.backward]
  bwd --> grads[参数的 .grad 缓冲区]
  grads --> step[手工 SGD 更新]
  step --> params
```

本章其余部分都紧贴这个循环：先讲张量机制，再讲自动求导，最后是一个完全用张量写成的加热器校准拟合。

## 张量是什么

**张量**是存放在选定设备上、具有固定元素类型的多维数值数组。秩是轴的数量：

| 秩 | 日常名称 | 示例形状 | 教学用途 |
|------|----------|----------|----------|
| 0 | 标量 | `()` | 单个损失值 |
| 1 | 向量 | `(90,)` | 90 个加热器电压 |
| 2 | 矩阵 | `(32, 4)` | 一批 32 行、4 个特征 |
| 3 | 三维张量 | `(8, 16, 16)` | 8 张小型灰度图像 |
| 4 | 四维张量 | `(8, 3, 16, 16)` | 8 张 RGB 图像 |

```text
标量            向量                   矩阵
  3.5           [1.0, 2.0, 3.0]        [[1, 2, 3],
                                        [4, 5, 6]]
shape ()        shape (3,)             shape (2, 3)
```

每个张量还携带元数据。NumPy 用户已经熟悉 shape 和 dtype。PyTorch 再加上设备和自动求导字段：

```text
tensor
 ├── data buffer          数值本身
 ├── shape / stride       如何遍历这些数值
 ├── dtype                float32、float64、int64、bool、...
 ├── device               cpu、cuda:0、...
 ├── requires_grad        自动求导是否应当跟踪这个值
 └── grad_fn / is_leaf    这个值是如何产生的（如果有的话）
```

```mermaid
flowchart TB
  T[torch.Tensor] --> S[shape / dtype / device]
  T --> G[requires_grad]
  T --> L[is_leaf 与 grad_fn]
  S --> ops[索引、reshape、矩阵乘法]
  G --> graph[计算图]
  L --> graph
```

每当后面的章节抛出形状或设备错误时，就打印这些字段。大多数训练错误是元数据错误。

## 创建张量

实验从六个构造函数开始。每一个回答一个不同的问题：“我已经有数字了”、“我需要一块空白”、“我需要一张规则网格”，或者“我需要噪声”。

```python
from_list = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 3)
sequence = torch.arange(0, 6, dtype=torch.float32).reshape(2, 3)
grid = torch.linspace(-1.0, 1.0, steps=5)
noise = torch.randn(2, 3)
```

`torch.tensor(...)` 会复制你传入的 Python 值，并推断 dtype。嵌套的浮点列表默认变成 `float32`，这也是本书几乎每一个可训练数值所使用的 dtype。`torch.zeros` 和 `torch.ones` 为累加器、掩码和占位批次分配填好的缓冲区。

`torch.arange` 构建一个半开区间。实验把它转换成 `float32`，并 reshape 成一张 `(2, 3)` 的表：

```text
arange(0, 6)  ->  [0, 1, 2, 3, 4, 5]
reshape(2, 3) ->  [[0, 1, 2],
                   [3, 4, 5]]
```

`torch.linspace(-1.0, 1.0, steps=5)` 包含两个端点：`-1.0, -0.5, 0.0, 0.5, 1.0`。后面的加热器数据集用同一个构造函数，在 `-2` 到 `2` 之间放置 90 个电压。`torch.randn(2, 3)` 从标准正态分布中抽样。配合 `main()` 开头的 `set_seed(42)`，这些抽样可以复现。

```mermaid
flowchart TD
  need{你已经有什么？}
  need -->|Python 数值| tensor["torch.tensor"]
  need -->|要填充的形状| fill["zeros / ones"]
  need -->|数值区间| range["arange / linspace"]
  need -->|随机值| rand["randn"]
  need -->|NumPy 数组| numpy["from_numpy 或 torch.tensor"]
  tensor --> meta[检查 shape、dtype、device]
  fill --> meta
  range --> meta
  rand --> meta
  numpy --> meta
```

每次创建之后，打印 `tuple(t.shape)` 和 `t.dtype`。形状错误会一直藏到后面某次乘法失败。dtype 错误会一直藏到损失变成整数，或者梯度拒绝出现。

`reshape`、`view`、`unsqueeze` 和 `squeeze` 重新排列轴，并保持同样的测量值。

```text
voltage shape (90,)  --unsqueeze(1)-->  列形状 (90, 1)
```

后面的章节会需要这一列，以便偏置或权重矩阵能够干净地广播。除非你明确需要视图，否则优先使用 `reshape`：`reshape` 在需要时可以复制，而 `view` 要求 stride 兼容。

## 设备与 Dtype

两个张量可以存放相同的数字，却仍然拒绝相加，因为它们位于不同设备上，或者使用了不兼容的 dtype。

### 设备：缓冲区存放在哪里

共享辅助函数 `code.common.device.get_device()` 在 CUDA 可用时返回 CUDA，否则返回 CPU。实验打印所选设备，然后用 `.to(device)` 移动训练电压和读数。在没有 GPU 的笔记本电脑上，这次移动会让张量留在 CPU 上，同一份源码仍可在 CUDA 机器上运行。

```mermaid
flowchart LR
  create[在 CPU 上创建张量] --> check{CUDA 可用？}
  check -->|是| gpu[tensor.to cuda]
  check -->|否| cpu[张量留在 cpu]
  gpu --> compute[所有操作数必须共享同一设备]
  cpu --> compute
```

```text
CPU 内存                           GPU 内存
+------------------+               +------------------+
| voltage, reading |  --.to()-->   | voltage, reading |
| weight, bias     |               | weight, bias     |
+------------------+               +------------------+
 绘图 / NumPy                        训练核函数
```

能避免最常见设备错误的规则：

- 在你打算使用的设备上创建张量，或立刻用 `.to(device)` 移动它
- 移动一次运算的每一个操作数：输入、目标和参数
- 在转换成 NumPy 或调用 Matplotlib 之前，把结果移回 CPU
- 只保留一个 `device` 变量并四处传递

实验用下面的方式把训练张量转换回来以便绘图：

```python
voltage_cpu = voltage.detach().cpu().numpy()
```

`detach()` 丢掉自动求导历史，使这次转换变成一块普通的数值缓冲区。在仅 CPU 的运行中，`cpu()` 无害；在 GPU 运行中则是必需的。

### Dtype：每个槽位存放哪一类数字

PyTorch 的默认浮点 dtype 是 `float32`。这一选择占用 `float64` 一半的内存，并且在 GPU 上运行很快。科学计算中的 NumPy 代码常常默认使用 `float64`。当你把数组转换成张量时，明确写出你想要的 dtype。

| dtype | 本书中的典型角色 |
|-------|------------------|
| `torch.float32` | 特征、参数、激活、损失 |
| `torch.float64` | 少见的高精度检查 |
| `torch.int64` | 类别索引、gather 索引 |
| `torch.bool` | 诸如 `table > 6` 的掩码 |

实验创建一个 `float32` 向量，把一份副本转换成 `float64`，并构建一个 `int64` 掩码张量。整数张量很适合做标签。可训练权重保持为浮点，因为自动求导跟踪的是浮点值。

```text
[1.25, -0.5, 3.0]   dtype=float32   可以要求梯度
[1.25, -0.5, 3.0]   dtype=float64   可以要求梯度，占用更多内存
[1, 0, 1]           dtype=int64     索引 / 掩码
```

在同一个表达式里混用 dtype，常常会提升结果。训练路径选定 `float32`，并一直留在那里，这样保存的检查点与画出的预测才会在宽度上一致。

## 索引与切片

如果你会给 NumPy 数组切片，你就会给张量切片。实验用 `torch.arange(12).reshape(3, 4)` 构建一张 `(3, 4)` 的表：

```text
        列0   列1   列2   列3
行0      0     1     2     3
行1      4     5     6     7
行2      8     9    10    11
```

```python
table[1]          # row 1            -> [4, 5, 6, 7]
table[:, 2]       # column 2         -> [2, 6, 10]
table[:2, :2]     # top-left block   -> [[0, 1], [4, 5]]
table[table > 6]  # boolean mask     -> [7, 8, 9, 10, 11]
```

```mermaid
flowchart TD
  table["table shape (3, 4)"]
  table --> row["table[1] -> (4,)"]
  table --> col["table[:, 2] -> (3,)"]
  table --> block["table[:2, :2] -> (2, 2)"]
  table --> mask["table[table > 6] -> 一维选取"]
```

有两个索引事实稍后会很重要：

1. 像 `table[:, 2]` 这样的基本切片通常是**视图**。写入切片，就是写入原来的表。
2. 布尔掩码或整数索引列表通常返回**副本**。被选中的值会被收集到一块新缓冲区里。

```text
视图（共享存储）                   副本（相互独立）
table[:, 2]                        table[table > 6]
     |                                  |
     +--> 修改会影响 table              +--> 修改只留在局部
```

当一个训练错误看起来像“我改了一个批次，数据集也跟着变了”时，怀疑视图。当你需要一个独立张量时，调用 `.clone()`。负索引和 `...` 的用法与 NumPy 相同。`table[-1]` 是最后一行。对一批四维图像，`images[:, 0, ...]` 保留每一个样本、第一个通道，以及其余全部空间轴。

## 广播与 NumPy 对照

广播让较小的张量在不必写出显式循环的情况下，沿着较大的张量拉伸。PyTorch 遵循你在第 02 章练习过的同一条规则。

从**右侧**比较形状。两条轴兼容，是指它们相等，或者其中一条为 `1`。左侧缺失的轴按 `1` 计。

```text
列的形状：        3  1
行的形状：        1  4
----------------------
结果形状：        3  4
```

实验恰好构建这一对并相加：

```python
column = torch.tensor([[10.0], [20.0], [30.0]])  # (3, 1)
row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])       # (1, 4)
torch_sum = column + row                         # (3, 4)
```

```text
列              行被拉伸                   结果
[[10],          [[1, 2, 3, 4],             [[11, 12, 13, 14],
 [20],     +     [1, 2, 3, 4],      =       [21, 22, 23, 24],
 [30]]           [1, 2, 3, 4]]              [31, 32, 33, 34]]
```

在 NumPy 中做同样的加法，会得到同一张矩阵。实验用 `np.allclose` 检查这一点。一旦广播变得熟悉，张量算术就会像带了额外元数据的数组算术。

```mermaid
flowchart LR
  a["column (3, 1)"] --> rule[从右侧对齐各轴]
  b["row (1, 4)"] --> rule
  rule --> ok{每条轴相等或为 1？}
  ok -->|是| out["result (3, 4)"]
  ok -->|否| err[形状错误]
```

线性模型会不断使用广播。在实验中，`weight * voltage + bias` 把一个标量权重乘到形状为 `(90,)` 的电压向量上，再加上一个标量偏置。两个标量都会沿着 90 个样本拉伸。

当两条轴都大于 1 且不相等时，广播会失败。`(90,)` 加上 `(89,)` 是错误。`(90, 1)` 加上 `(90,)` 会变成 `(90, 90)`，这在语法上合法，却几乎从来不是回归模型想要的。当残差突然变成方阵时，先打印两边的形状，再去责怪优化器。

## 与 NumPy 互操作

早期章节经常在两套库之间搬运数据。转换规则很短，也很容易用错。

| 方向 | 调用 | 内存 |
|------|------|------|
| NumPy → 张量，共享 | `torch.from_numpy(array)` | 共享缓冲区 |
| NumPy → 张量，复制 | `torch.tensor(array)` | 独立副本 |
| 张量 → NumPy，共享 | `tensor.numpy()` | 共享缓冲区，仅 CPU |
| 张量 → NumPy，复制 | `tensor.detach().clone().numpy()` | 独立副本 |

实验演示共享路径：

```python
array = np.array([0.5, 1.5, 2.5], dtype=np.float32)
shared = torch.from_numpy(array)
copied = torch.tensor(array)
array[0] = 9.0
# shared becomes [9.0, 1.5, 2.5]
# copied stays  [0.5, 1.5, 2.5]
```

```text
NumPy 数组 ----from_numpy----> 共享张量
     ^                               |
     +--------- .numpy() ------------+
              同一块存储

torch.tensor(array)  -->  独立存储
.clone().numpy()     -->  独立存储
```

```mermaid
flowchart TD
  np[NumPy 数组] -->|from_numpy| shared[共享的 CPU 张量]
  np -->|torch.tensor| copied[复制得到的张量]
  shared -->|任一侧写入| both[两个视图都改变]
  copied -->|任一侧写入| one[只有该对象改变]
  gpu[CUDA 张量] --> cpu["先 .cpu()"] --> np2[再 .numpy]
```

`from_numpy` 和 `.numpy()` 要求 CPU 张量。`.numpy()` 还要求张量已经 detach，或者不需要梯度。共享内存方便，也容易误用：如果某个绘图辅助函数改动了数组，张量也会跟着变。实验的最后一次转换使用 `shared.detach().clone().numpy()`，以冻结一份独立快照。

Dtype 也会随转换一起过来。NumPy 的 `float64` 数组在 `from_numpy` 下会变成 `float64` 张量。当训练路径期望默认宽度时，用 `.to(torch.float32)` 转换。

## 自动求导：`requires_grad` 与 `backward`

自动求导是一台磁带录音机。当某个张量带有 `requires_grad=True` 时，每一个碰到它的算术运算都会向计算图追加一个节点。前向传播产出一个结果，**并且**产出一份对该结果求导的配方。

实验的标量演示小到可以手算核对：

```text
x = 2.0                  常量
w = 1.5                  叶节点，requires_grad
b = -0.5                 叶节点，requires_grad
hidden = w * x + b       = 2.5
y      = hidden ** 2     = 6.25
```

使用第 01 章的链式法则，手算导数：

```text
dy/d(hidden) = 2 * hidden = 5.0
d(hidden)/dw = x          = 2.0
d(hidden)/db = 1
dy/dw = 10.0
dy/db =  5.0
```

```python
x = torch.tensor(2.0)
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(-0.5, requires_grad=True)
hidden = w * x + b
y = hidden ** 2
y.backward()
```

在 `y.backward()` 之后，实验打印 `w.grad=10.0000` 和 `b.grad=5.0000`。自动求导与手算一致。

```mermaid
flowchart BT
  w["w = 1.5  叶节点"] --> mul["Mul  w * x"]
  x["x = 2.0  常量"] --> mul
  mul --> add["Add  + b"]
  b["b = -0.5  叶节点"] --> add
  add --> hidden["hidden = 2.5"]
  hidden --> pow["Pow  hidden ** 2"]
  pow --> y["y = 6.25"]
  y -.->|反向| pow
  pow -.->|d=5.0| hidden
  hidden -.-> add
  add -.->|w.grad = 10| w
  add -.->|b.grad = 5| b
```

前向传播时从图的底部往上读，反向传播时从图的顶部往下读。每个节点知道一个局部导数。自动求导沿着每一条回到叶节点的路径，把这些局部导数相乘。

在通常的训练模式中，`.backward()` 是为**标量**输出定义的。像均方误差这样的损失已经是标量，因此 `loss.backward()` 是标准调用。反向传播之后，叶参数把梯度保存在 `.grad` 中。演示中的 `x` 永远不会收到梯度，因为它创建时没有 `requires_grad`。输入和标签通常保持这种状态。参数则选择加入。

## 更详细的计算图

计算图是一份有向记录：“这个值是由那些值通过这个运算产生的。”

```text
        [w]          [x]          [b]
         |            |            |
         +---- Mul ---+            |
                |                  |
                +------- Add ------+
                          |
                       [hidden]
                          |
                         Pow
                          |
                         [y]

前向：    叶节点 --> hidden --> y
反向：    y --> hidden --> w.grad 与 b.grad
```

每个方框是一个张量。每个具名运算是活在输出张量上的 `grad_fn`。实验打印 `hidden.grad_fn = AddBackward0` 和 `y.grad_fn = PowBackward0`。带有 `grad_fn` 的张量是由图产生的。用户创建的参数通常 `grad_fn is None`。

图是动态构建的。一个 Python `if` 或依赖数据的循环，可以让图从一步到下一步发生变化。默认情况下，`backward()` 结束后会释放保存的缓冲区。随后对同一个 `y` 再做一次 `backward()` 会失败，除非第一次调用使用了 `retain_graph=True`。训练循环每一步都重新做一次前向传播，从而构建一张新图。

同样的想法可以扩展到加热器模型。电压、权重和偏置进入一次乘法和一次加法。预测与读数相遇，形成残差、平方和均值。反向传播从那个标量均值出发，回到两个参数叶节点。

```mermaid
flowchart BT
  voltage[voltage] --> mul[Mul]
  weight[weight 叶节点] --> mul
  mul --> add[Add]
  bias[bias 叶节点] --> add
  add --> pred[pred]
  pred --> sub[残差]
  reading[reading] --> sub
  sub --> sq[平方]
  sq --> mean[均值 MSE]
  mean -.->|反向| weight
  mean -.->|反向| bias
```

## 梯度累加

`.grad` 是一块缓冲区，而 `backward()` 会**加**进这块缓冲区。它保留先前的内容，并把新的导数加在上面。

```python
w = torch.tensor(2.0, requires_grad=True)
first = w ** 2          # derivative 2*w = 4
first.backward()        # w.grad = 4
second = 3.0 * w        # derivative 3
second.backward()       # w.grad = 4 + 3 = 7
w.grad.zero_()
third = w ** 2
third.backward()        # w.grad = 4 again
```

```mermaid
flowchart TD
  start["w.grad 为空"] --> b1[first.backward]
  b1 --> g4["w.grad = 4"]
  g4 --> b2[second.backward，未清零]
  b2 --> g7["w.grad = 7"]
  g7 --> z["w.grad.zero_()"]
  z --> b3[third.backward]
  b3 --> g4b["w.grad = 4"]
```

```text
不清空的步骤                   清空后的步骤
----------------------         -------------------
backward -> grad = 4           backward -> grad = 4
backward -> grad = 7           zero     -> grad = 0
backward -> grad = 10          backward -> grad = 4
```

累加是一项特性。有些训练方案会把一个大批次拆成更小的微批次，并在一次参数更新之前把它们的梯度加起来。对本章的普通循环来说，残留梯度会扭曲下一步。如果你跳过清空，第 2 步会使用第 1 步与第 2 步之和，即使学习率保持不变，更新也会越来越大。

因此实验的手工 SGD 在每一步结束时执行 `weight.grad.zero_()` 和 `bias.grad.zero_()`。把 `.grad` 设为 `None` 也是一种有效的重置。只要你在参数更新已经读过梯度之后，每一步都使用其中一种习惯，两者都能工作。

## 叶张量与非叶张量

**叶**张量是图的起点。你用 `requires_grad=True` 创建的参数是叶节点。**非叶**张量是由其他张量上的运算产生的。

```text
w       is_leaf=True     由用户创建，requires_grad
b       is_leaf=True
hidden  is_leaf=False    由 Mul 和 Add 产生
y       is_leaf=False    由 Pow 产生
```

```mermaid
flowchart TB
  subgraph leaves[叶张量]
    w[w]
    b[b]
  end
  subgraph internals[非叶张量]
    hidden[hidden]
    y[y]
  end
  w --> hidden
  b --> hidden
  hidden --> y
  y -->|反向填充| wgrad[w.grad]
  y -->|反向填充| bgrad[b.grad]
```

自动求导把 `.grad` 留在叶节点上，因为那些才是优化器要更新的值。非叶梯度在反向传播之后会被丢弃，除非你对该中间张量调用 `.retain_grad()`。因此实验会检查 `hidden` 上的 `is_leaf` 和 `grad_fn`。在 `loss.backward()` 之后，检查 `weight.grad`。损失本身是一个非叶标量；反向行走已经消耗了它对自身的局部梯度 1。

叶节点还有第二条限制：对需要梯度的叶节点做许多原地写入是被禁止的，因为自动求导需要原来的叶值。

## 原地写入的陷阱

**原地**运算写入一块已有的缓冲区。以下划线结尾的名字是通常的信号：`add_`、`mul_`、`zero_`、`copy_`。语法 `hidden += 1.0` 也是原地的。

原地写入节省内存。它们也会覆盖反向传播可能仍然需要的数字。PyTorch 在每个张量上跟踪一个版本计数器。如果反向传播发现某个保存的值被覆盖了，它会抛出 `RuntimeError`。

```python
w = torch.tensor(1.5, requires_grad=True)
hidden = w * 2.0
y = hidden ** 2
hidden.add_(1.0)   # overwrites the buffer y.backward() needs
y.backward()
```

这次运行会捕获错误，并打印一条消息：梯度计算所需的某个变量被原地修改了。安全的改写使用一个新张量：

```python
hidden2 = w2 * 2.0
safe = (hidden2 + 1.0) ** 2
safe.backward()    # prints w2.grad=16.0000
```

```text
hidden2 = 3.0, shifted = 4.0, safe = 16.0
d(safe)/dw2 = (2 * 4.0) * 1 * 2 = 16
```

```mermaid
flowchart TD
  fwd[前向构建计算图] --> choice{下一次写入}
  choice -->|非原地：hidden + 1| fresh[新张量，旧缓冲区保留]
  choice -->|原地：hidden.add_ 1| overwrite[保存的缓冲区被改写]
  fresh --> ok[反向成功]
  overwrite --> fail[反向抛出 RuntimeError]
```

```text
不安全                                 安全
------                                 ----
hidden = w * 2                         hidden = w * 2
y = hidden ** 2                        y = (hidden + 1) ** 2
hidden.add_(1)                         y.backward()
y.backward()  -> 错误
```

有些原地写入在反向传播从未需要那块被覆盖的缓冲区时会保持安静。公式稍后一改，同一次写入就可能变得非法。在模型代码中，优先使用非原地算术。

本章确实会用到一种原地模式，而且它是安全的，因为它发生在 `torch.no_grad()` 内部，并且是在反向传播已经结束之后：

```python
with torch.no_grad():
    weight -= learning_rate * weight.grad
    bias -= learning_rate * bias.grad
    weight.grad.zero_()
    bias.grad.zero_()
```

参数更新必须改变叶值。`no_grad` 告诉自动求导跳过对这次写入的记录，这样下一次前向传播就会从更新后的叶节点开始一张干净的图。`weight.grad.zero_()` 也是原地的。它是清空梯度缓冲区的标准方式，并且是预期行为。

## 手工 SGD：一个张量线性模型

本章项目校准一个玩具实验台。加热器电压 `x` 产生传感器读数 `y`。合成生成器使用一条隐藏的真实直线加上噪声：

```text
y ≈ 1.75 * x - 0.60 + noise
x 取从 -2 到 2 的 90 个等间距值
noise_std = 0.28
prediction = weight * voltage + bias
loss       = mean( (prediction - reading)^2 )
```

```mermaid
flowchart LR
  v[voltage] --> pred[weight * voltage + bias]
  w[weight 叶节点] --> pred
  b[bias 叶节点] --> pred
  pred --> loss[相对 reading 的 MSE]
  r[reading] --> loss
  loss --> bw[backward]
  bw --> sgd[手工 SGD 并清零梯度]
  sgd --> w
  sgd --> b
```

实验使用张量运算、自动求导和手写更新。本章不引入 `nn.Linear` 和 `torch.optim.SGD`，这样循环中的每一个张量都保持可见。

```python
pred = weight * voltage + bias
loss = mse_loss(pred, reading)
loss.backward()
with torch.no_grad():
    weight -= learning_rate * weight.grad
    bias -= learning_rate * bias.grad
    weight.grad.zero_()
    bias.grad.zero_()
```

```text
一步 SGD
------------
1. 前向：     pred, loss
2. 反向：     填入 weight.grad 和 bias.grad
3. 更新：     param := param - lr * param.grad
4. 清空：     param.grad := 0
5. 用新的参数值重复
```

学习率是 `0.08`，循环运行 `160` 步。这些名字放在 `train_linear_manual_sgd` 的顶部，这样你可以只改一个数字再重新运行。

一次有代表性的 CPU 运行、种子为 42 时，会报告：

```text
voltage shape=(90,), reading shape=(90,)
start weight=0.0000, bias=0.0000
step   0  loss=4.5811  w=0.3817  b=-0.0936  pred_shape=(90,)
step   1  loss=2.8580  w=0.6801  b=-0.1723  pred_shape=(90,)
step   9  loss=0.1294  w=1.6003  b=-0.4829  pred_shape=(90,)
step  39  loss=0.0648  w=1.7496  b=-0.5848  pred_shape=(90,)
step 159  loss=0.0648  w=1.7497  b=-0.5853  pred_shape=(90,)
estimated w=1.7497, b=-0.5853 (true ~ 1.75, -0.60)
final MSE=0.0648
```

斜率落到真实值 `1.75` 上。截距落在 `-0.60` 附近；残留噪声让它略微偏高。MSE 在前十步迅速下降，然后停在噪声底附近。

```text
损失
4.6 |*
2.9 |  *
0.13|     **
0.06|       **************
    +---------------------- 步数
     0  1  9          159
```

三张图写到 `code/ch03_tensors/outputs/`：`sgd_loss.png`、`linear_fit.png` 和 `sgd_path.png`。路径图使用 `plot_contour_path`，它把坐标轴标为 `w0` 和 `w1`。在本实验中，这两条轴就是斜率和截距。

## 实验代码走读

打开 `code/ch03_tensors/main.py`，与本节对照阅读。该文件是一个可运行脚本，包含若干小型演示函数，以及按教学顺序调用它们的 `main()`。

```python
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line
```

这与 `code/ch01_math_warmup/main.py` 是同一套导入模式。仓库根目录被加入 `sys.path`，这样 `python -m code.ch03_tensors.main` 就能找到共享辅助函数。`set_seed` 固定 Python、NumPy 和 PyTorch 的随机数生成器。`get_device` 选择 CPU 或 CUDA。

`demo_creation` 打印由列表建成的矩阵的形状和 dtype，然后展示 zeros、ones、reshape 后的区间、linspace 网格和一次随机抽样。确认 `torch.tensor` 产出了 `float32` 和形状 `(2, 3)`。`demo_device_and_dtype` 创建一个 CPU 上的 `float32` 向量，把它移到所选设备，把一份副本转换成 `float64`，并构建一个 `int64` 掩码。在仅 CPU 的机器上，`.to(device)` 之后打印出的设备仍是 `cpu`。

`demo_indexing` 打印 `(3, 4)` 的表、一行、一列、一个 `2 x 2` 块，以及大于 6 的值。`demo_broadcasting` 把形状为 `(3, 1)` 的列加到形状为 `(1, 4)` 的行上，打印 `(3, 4)` 的结果，并断言与 NumPy 一致。形状为 `(4,)` 的行仍然可以广播；形状为 `(3,)` 的行会违反右对齐规则。`demo_numpy_interop` 写入一个 NumPy 数组，并显示 `from_numpy` 能看到这次写入，而 `torch.tensor` 保留原来的副本。最后的 clone 就是你会为报告保留的快照。

`demo_autograd` 构建 `y = (w * x + b) ** 2`，调用 `y.backward()`，并打印叶标志、梯度和 `grad_fn` 名称。确认 `w.grad=10` 和 `b.grad=5`。`demo_grad_accumulation` 在不清空的情况下调用两次 backward，打印 `7`，然后把缓冲区清零，并显示一次新的 `4`。`demo_inplace_pitfall` 把非法的 `hidden.add_(1.0)` 包在 `try/except` 里，这样实验其余部分可以继续；安全路径打印梯度 `16`。

`make_heater_readings` 构建合成实验台数据。`mse_loss` 返回一个仍属于计算图的标量张量。`train_linear_manual_sgd` 拥有参数叶节点和 160 步循环。训练之后，`main()` detach 拟合得到的参数，用 NumPy 构建一条稠密的 `x_line`，评估拟合直线，并保存三张图。

```mermaid
sequenceDiagram
  participant Main
  participant Model
  participant Autograd
  Main->>Model: train_linear_manual_sgd
  loop 160 步
    Model->>Model: pred 与 MSE
    Model->>Autograd: loss.backward
    Autograd-->>Model: weight.grad, bias.grad
    Model->>Model: no_grad 下的 SGD 更新并清零梯度
  end
  Model-->>Main: 拟合得到的 weight、bias、history
```

| 名称 | 实验取值 | 你应当观察到什么 |
|------|----------|------------------|
| `learning_rate` | `0.08` | 更大的值拟合更快，直到开始振荡 |
| `steps` | `160` | 步数更少时，可能在到达噪声底之前就停住 |
| `noise_std` | `0.28` | 噪声更大时，最终 MSE 升高 |
| `true_w`, `true_b` | `1.75`, `-0.60` | 估计值应当跟随新的真值 |
| seed | `42` | 新种子改变噪声抽样；真实直线保持不变 |

改一个名字，预测打印结果，然后运行。

## 常见错误与调试提示

**忘记给参数设置 `requires_grad`。** 前向传播仍然会跑。随后 `loss.backward()` 会失败，或者 `.grad` 保持为 `None`。在循环之前打印 `weight.requires_grad`。

**对同一张图调用两次 `.backward()`。** 第二次调用会失败，因为默认的反向传播会释放保存的缓冲区。每一步都重新做一次前向传播。

**跳过 `grad.zero_()`。** 更新会使用不断增长的旧梯度之和。在一步开始时打印 `weight.grad`；它应当是新填入的。

**在 `torch.no_grad()` 之外更新参数。** 这次更新会被记录，后面的反向传播会变得混乱或非法。把更新和 `zero_()` 调用都放在 `no_grad` 里面。

**对属于计算图的张量做原地修改。** `relu_`、`+=` 和切片写入是常见的肇事者。前向传播中优先使用非原地形式。

**设备不匹配。** CUDA 上的 `voltage` 和 CPU 上的 `weight` 无法相乘。用同一个 `device` 变量移动整组对象。训练之后，在交给 NumPy 之前先 `.cpu()`。

**Dtype 不匹配或整数参数。** 在边界处把特征和参数转换成 `float32`。`int64` 权重不能要求梯度。

**共享的 NumPy 内存。** `torch.from_numpy` 是一个视图。当两个对象必须各自独立存在时，先复制。

**广播能跑通，结果却仍然是错的。** `(90, 1) - (90,)` 会变成 `(90, 90)`。打印 `pred.shape` 和 `reading.shape`，并要求它们匹配。

**在损失形成之前使用 `.item()`。** `.item()` 返回一个 Python 浮点数，并切断计算图。把它用于日志。

**绘制 CUDA 张量。** Matplotlib 需要 CPU 上的 NumPy 数组。使用 `detach().cpu().numpy()`。

**指望非叶节点的 `.grad` 被填入。** 读取叶节点梯度。只有当你有意检查某个中间值时，才调用 `.retain_grad()`。

```text
1. 为每一个操作数打印 shape、dtype、device
2. 为每一个参数打印 requires_grad 和 is_leaf
3. 在 backward 之后打印 loss.item() 以及两个 .grad 值
4. 确认一步结束时梯度已被清空
5. 如果 backward 失败，在前向传播中寻找原地写入
```

## 练习

1. **手算核对。** 令 `w = 0.5`、`x = 4.0`、`b = 1.0`，以及 `y = (w * x + b) ** 2`。在纸上计算 `hidden`、`y`、`dy/dw` 和 `dy/db`。然后编辑 `demo_autograd` 使用这些值，并确认打印出的梯度。
2. **有意累加。** 修改 `demo_grad_accumulation`，使第二次 backward 之前先执行 `w.grad.zero_()`。在运行之前，预测三个打印出的梯度。
3. **广播审查。** 在 `demo_broadcasting` 中，把行替换为形状为 `(4,)` 的张量。结果形状会改变吗？然后尝试形状为 `(3,)` 的行，并用右对齐规则解释错误。
4. **共享内存与复制内存。** 在 `demo_numpy_interop` 之后，向 `copied` 增加一次写入，并打印 `array`、`shared` 和 `copied`。哪些对象会一起变动？
5. **打断 SGD 循环。** 注释掉 `train_linear_manual_sgd` 中两行 `grad.zero_()`。运行实验并描述损失曲线。之后把这些行恢复回来。
6. **学习率扫描。** 用学习率 `0.01`、`0.08` 和 `0.5` 运行拟合。记录第 0 步损失、第 39 步损失，以及最终的 `(w, b)`。
7. **列形状。** 把前向传播改写成 `voltage.unsqueeze(1) * weight + bias`，使预测的形状为 `(90, 1)`。调整读数张量使之匹配。
8. **设备打印。** 在 `voltage` 和 `reading` 已被移动之后，于训练循环内打印 `weight.device`。该设备是否与 `get_device()` 一致？
9. **安全改写。** 把失败的原地演示替换为：在 `y = hidden ** 2` 之前执行 `hidden = hidden + 1.0`。反向传播会成功吗？打印出的梯度如何变化？
10. **从张量走向流水线。** 把 90 个读数拆成前 70 个用于训练、后 20 个用于留出检查。训练之后，在关闭 backward 的情况下，计算留出电压上的 MSE。第 04 章会把这种拆分形式化。

## 小结

PyTorch 张量是带有 dtype、device 以及可选自动求导历史的数组。创建、索引和广播遵循第 02 章的 NumPy 习惯，同时对共享内存和设备放置要格外小心。`requires_grad=True` 标记计算图的叶节点。标量损失可以调用 `.backward()`，它会沿图行走，并**加**进每个叶节点的 `.grad` 缓冲区，因此训练每一步都要清空这些缓冲区。原地写入可能覆盖反向传播仍然需要的缓冲区；SGD 更新本身在 `torch.no_grad()` 下运行。

本章实验把循环闭合起来：加热器电压与读数、两参数线性模型、均方误差、自动求导，以及手写的 SGD 步骤。拟合得到的斜率恢复了 `1.75`，损失曲线降到噪声底。后续章节会保留这个循环，并用 `Dataset`、`nn.Module` 和 `torch.optim` 替换手写部分。

## 第 04 章预告：数据准备

即使张量循环是正确的，如果数据准备得很差，模型仍可能学到错误的东西。第 04 章转向这个问题。你将把样本拆成训练、验证和测试部分；只用在训练划分上计算出的统计量来缩放特征；并观察当未来信息溜进这些统计量时，泄漏如何出现。你还会遇到简单的 `Dataset` 变换，它们把原始行变成本章已经知道如何训练的张量。

阅读时请记住加热器拟合。本实验中的电压已经是数值并且完整。真实表格到来时，会带着缺失项、混杂单位，以及一种诱人的冲动：在拆分之前用整个文件做归一化。第 04 章就是那套纪律，它让张量在第 05 章把它们包进完整训练流水线之前，先保持诚实。
