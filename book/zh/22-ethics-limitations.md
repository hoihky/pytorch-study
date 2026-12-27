# 第 22 章 — 伦理与局限

> 配套代码：`code/ch22_ethics_limitations/main.py`  
> 在仓库根目录运行：`python -m code.ch22_ethics_limitations.main`

模型可以给出很高的总体准确率，却仍然不适合用于一项决策。训练表可能低估某一组。报告的置信度可能远高于实际命中率。某个特征可能复制标签，并在部署时消失。宽网络可能记住一张微型表，而线性基线已经能解决它。这些是测量问题。本章把它们当作可运行的审计。

实验打印四项审计和一张局限卡。审计 1 在带多数组和少数组的表上训练分类器，然后报告切片准确率，以及去掉虚假站点编码特征的效果。审计 2 比较平均预测置信度与测试准确率，并对可靠性分箱。审计 3 加入泄漏的标签列，什么也不庆祝，然后在推理时去掉泄漏。审计 4 在 28 行训练数据上拟合线性模型和宽 MLP，并比较留出准确率。数字才是课程。口号不能代替切片表。

## 学习目标

学完本章后，你应当能够：

- 解释为什么总体准确率可以藏住更弱的切片
- 构建一张两组表，其标签依赖传感器而不是组别身份
- 训练分类器，并报告总体、多数组和少数组准确率
- 测量去掉虚假站点编码特征的效果
- 比较平均预测置信度与经验准确率
- 阅读可靠性分箱中的平均置信度、经验准确率和计数
- 把温度软化描述为改变报告置信度、却不改变 argmax 的操作
- 构造泄漏标签特征，并展示该列缺失时的部署失败
- 在微型、大体线性的任务上拟合线性基线和宽 MLP
- 在把分数当作上线决策之前，应用五行局限卡

## 动机：分数不是全部决策

第 11 章引入了指标与误差分析。第 21 章报告了融合指标和湿度切片。那些习惯在这里继续，失败模式更尖锐。木箱检验器、风险分数或目录排序器可以影响人、库存或安全。模型的工作是支持一项决策。审计者的工作是询问支持在何处失败。

```mermaid
flowchart TD
  score[总体准确率] --> slices[切片指标]
  score --> calib[置信度对命中率]
  score --> leak[缺失特征测试]
  score --> base[经典基线]
  slices --> card[局限卡]
  calib --> card
  leak --> card
  base --> card
```

实验使用合成表，因此每一项审计都可复现。同样的测量适用于真实表。如果切片弱、置信度被抬高、某个特征在决策时不能存在，或线性基线获胜，总体分数就不够。

## 审计 1：数据集偏差与切片指标

`make_biased_groups` 抽取两组：

| 组别 | 数量 | 特征偏移 | 角色 |
|-------|-------|---------------|------|
| A | 420 | 0.00 | 多数组 |
| B | 70 | 1.15 | 少数组，传感器被偏移 |

每一行有四个特征：两个传感器、等于组别 id 的**站点编码**，以及一列噪声。标签依赖传感器：

```text
score = 0.9 * sensor_1 - 0.7 * sensor_2 + noise
y = 1 if score > 0.15 else 0
```

组别身份不进入真实标注规则。站点编码仍与组别成员相关，并且 B 组的传感器被偏移。模型可以把站点编码当作捷径，或者它只是看见更少的少数组样本，并更仔细地拟合多数组区域。

```text
features:  [sensor_1, sensor_2, site_code, noise]
label:     from sensors, not from group id
```

```mermaid
flowchart LR
  sensors[两个传感器] --> y[真实标签]
  group[组别 A 或 B] --> site[站点编码特征]
  group --> shift[偏移后的传感器分布]
  site --> model[分类器]
  sensors --> model
  noise[噪声列] --> model
  model --> slices[按组别的准确率]
```

实验把 70% 划给训练、其余划给测试，训练宽 MLP，并报告：

```text
=== Audit 1: dataset bias and slice metrics ===
train group counts: A=296  B=47
test  group counts: A=124  B=23
overall positive rate train=0.531
overall test accuracy: 0.891
slice accuracy group A (majority): 0.903
slice accuracy group B (minority): 0.826
slice gap (A - B): 0.077
group B accuracy after dropping site code: 0.870
Read the slice table before celebrating overall accuracy.
```

总体测试准确率是 0.891。这个数字看起来很强。A 组准确率是 0.903。B 组准确率是 0.826。差距是 0.077。少数组测试切片只有 23 行，因此差距是有噪声的估计，它仍然是总体准确率藏住的那个数字。

```text
accuracy
0.90 | A *
0.89 | overall *
0.83 | B *
     +----------
```

第二次训练去掉站点编码列，保留传感器加噪声。在这次抽样上，B 组准确率从 0.826 升到 0.870。去掉虚假的组别标记可以帮助少数组切片。审计并不声称去掉站点编码总会有帮助。它声称你应当在前后都测量切片。

```text
--- slice table ---
group A n=124  acc=0.903
group B n=23   acc=0.826
group B without site code  acc=0.870
```

`bias_loss.png` 存储第一个 MLP 的训练损失。损失下降可以与切片差距并存。训练成功和切片公平是不同的测量。

### 本实验中的“偏差”意味着什么

实验中的偏差是数据和评估问题：

1. 各组数量不相等
2. 特征分布因组别而不同
3. 站点编码特征标记组别
4. 总体准确率由多数组主导

真实标签规则对两组相同。模型仍可能对一组服务得更差。只报告总体准确率会掩盖这一点。

### 切片设计

有用的切片在查看测试错误之前定义，使用决策时可用的字段，并报告 `n`。这里的切片键是组别成员。在第 21 章，切片键是湿度。测量模式相同。

## 审计 2：过度自信

分类器的 softmax 概率是报告的置信度。校准询问该置信度是否匹配现实。如果模型在许多行上说 0.90，那些行中大约 90% 应当正确。

`audit_overconfidence` 构建一个有噪声的二分类任务。教师 logit 依赖两个特征。然后 12% 的标签被翻转。翻转造成不可约噪声：即使好模型也不能每次都正确。

宽 MLP 训练 40 轮。在测试切片上，实验打印：

```text
=== Audit 2: overconfidence ===
test accuracy=0.733  mean predicted confidence=0.865
If mean confidence sits well above accuracy, the model is overconfident.
Reliability bins: mean_conf | empirical_acc | count
  0.564 | 0.600 | 20
  0.762 | 0.700 | 20
  0.966 | 0.775 | 80
mean confidence after a simple temperature soften (T=1.8): 0.803
Softening does not change argmax accuracy; it only changes reported confidence.
```

平均置信度是 0.865。测试准确率是 0.733。差距是 0.132。在这次抽样上，模型过度自信。

```text
confidence vs accuracy
0.87 | mean confidence *
0.73 | test accuracy   *
     +----------------
```

### 可靠性分箱

`expected_calibration_bins` 按预测置信度给测试行分组。对每个箱，它报告平均置信度、经验准确率和计数。

```text
bin mean_conf   empirical_acc   count
low    0.564         0.600        20
mid    0.762         0.700        20
high   0.966         0.775        80
```

高置信度箱是警告。八十行测试数据收到平均置信度 0.966，其中只有 77.5% 正确。校准良好的箱，经验准确率应当接近其平均置信度。

```text
reliability sketch
empirical
1.00 |                 ideal diagonal
0.78 |                    *
0.70 |              *
0.60 |         *
     +---------------------- mean conf
      0.56  0.76  0.97
```

空箱在打印中被跳过。始终阅读 `count`。三行的箱无法支撑校准结论。

### 温度软化

实验应用一次简单软化：

```python
tempered = torch.softmax(torch.log(probs.clamp_min(1e-8)) / 1.8, dim=1)
```

把对数概率除以 `T = 1.8`，会把概率拉向不那么极端的分布。平均置信度从 0.865 降到 0.803。Argmax 预测保持不变，因此准确率仍是 0.733。软化改变报告的置信度。它并不修复错误决策。

生产校准常常在留出验证切片上拟合 `T`。实验使用固定的 `T` 作为草图。要记住的测量是置信度与准确率之间的差距，加上可靠性分箱。

```mermaid
flowchart TD
  logits[模型 logits] --> sm[softmax]
  sm --> conf[最大概率]
  sm --> pred[取最大概率类别]
  pred --> acc[经验准确率]
  conf --> gap[与准确率比较]
  conf --> bins[可靠性分箱]
  sm --> temp[温度软化]
  temp --> conf2[更低的平均置信度]
```

`overconf_loss.png` 存储训练曲线。低训练损失可以与过度自信并存，尤其是在标签噪声和灵活 MLP 之后。

### 为什么过度自信重要

下游规则可能说“如果置信度 > 0.95 就自动接受”。在这次抽样上，高箱的 0.966 平均置信度并没有交付 0.966 的准确率。建立在未校准分数上的自动接受规则，会过度信任模型。报告置信度却不做可靠性检查，是不完整的。

## 审计 3：泄漏

泄漏是决策时不会可用的特征，或复制答案的特征。第 04 章警告过缩放泄漏。本审计使用一种直白的泄漏：等于标签的一列。

```python
leak = y.float().unsqueeze(1)
honest = x
leaked = torch.cat([x, leak], dim=1)
```

两个线性模型训练 25 轮，一个在三个诚实特征上，一个在包含泄漏的四个特征上。

```text
=== Audit 3: leakage reminder ===
honest features test accuracy: 0.917
leaked-label feature test accuracy: 1.000
leaked model when the leak column is missing at inference: 0.775
A near-perfect leaked score is a warning, not a victory.
```

诚实模型达到 0.917。泄漏模型达到 1.000。完美分数就是泄漏：模型可以从额外列读出 `y`。

部署随后去掉泄漏。实验用零填充缺失列，并再次给泄漏模型打分。准确率降到 0.775，**低于**诚实模型。泄漏模型把容量花在了消失的列上。诚实模型学会了传感器。

```text
honest test acc          0.917
leaked test acc          1.000   <- warning
leaked, leak missing     0.775   <- deployment reality
```

```mermaid
flowchart TD
  y[标签] --> leak[非法特征]
  x[诚实传感器] --> honest[诚实模型]
  x --> leaked[泄漏模型]
  leak --> leaked
  leaked --> perfect[测试准确率 1.000]
  leaked --> missing[泄漏列被置零]
  missing --> drop[准确率 0.775]
```

### 泄漏如何出现在真实表中

常见泄漏包括：

- 决策之后才写入的状态字段
- 在完整数据集上计算的、由目标派生的聚合
- 未来时间戳
- 只对已标注行唯一的标识符
- 在训练加测试上拟合的预处理统计量

审计的缺失列测试是通用工具。如果某个特征在决策时不能存在，模拟它的缺失并重新打分。准确率崩塌就是诊断。

在杂乱的真实问题上出现接近完美的分数，也是一次泄漏排查。在干净的玩具任务上，完美准确率是可能的。在有噪声的运营标签上，它很少见。问哪一列让完美变得容易。

## 审计 4：经典基线何时胜过深度网络

深度网络灵活。当数据充足、模式复杂时，灵活性有用。在微型、大体线性的表上，灵活性可能记住噪声。

`make_small_linear_task` 抽取 80 行、16 个特征。只有前三个特征有非零真实权重。其余是未使用的噪声特征。标签包含适度噪声。

审计使用局部种子 19，因此它与更早的演示保持独立。只有 28 行用于训练。52 行留给测试。

```text
=== Audit 4: when a classical baseline beats a deep net ===
tiny data: train=28 test=52 features=16
linear train acc=1.000  test acc=0.769
wide MLP train acc=1.000  test acc=0.615
Result: the linear baseline wins on held-out accuracy.
On tiny, mostly linear problems, extra capacity often memorizes noise.
Always fit a simple baseline before declaring a neural net necessary.
```

两个模型都达到训练准确率 1.000。线性模型的测试准确率是 0.769。宽 MLP 的测试准确率是 0.615。MLP 记住了 28 行训练数据，泛化更差。

```text
                 train acc    test acc
linear            1.000        0.769
wide MLP          1.000        0.615
```

```mermaid
flowchart LR
  tiny[28 行训练数据] --> lin[线性基线]
  tiny --> mlp[宽 MLP]
  lin --> te[留出准确率]
  mlp --> te
  te --> pick[把基线保留为参照]
```

`linear_small_n.png` 和 `mlp_small_n.png` 存储两条训练曲线。两者的训练损失都可以看起来很好。留出准确率才是要紧的比较。

### 容量、样本量与问题形状

| 情形 | 可能有用的模型 |
|-----------|---------------------|
| n 很小、大体线性 | 线性或其他经典基线 |
| n 很大、图像 | CNN 或迁移 |
| 带记忆的序列 | RNN、LSTM、GRU 或 Transformer |
| 混合模态 | 在基线之后做融合 |

审计并不说神经网络不必要。它说神经网络必须在同一划分上胜过简单基线。第 21 章已经用表格线性基线遵循了这条规则。

如果 MLP 在另一个种子上获胜，实验仍会打印基线仍是参照。一次抽样不是下次跳过基线的许可证。

## 实验代码逐步走读

打开 `code/ch22_ethics_limitations/main.py`，对照本节。`main()` 用种子 21，停留在 CPU，并按顺序运行四项审计。每项审计打印数字。`print_audit_card` 结束这次运行。

### 共享辅助函数

`train_classifier` 是带交叉熵的短 Adam 循环。`predict` 切换到评估模式，并返回 argmax 预测加上 softmax 概率。`LinearSoftmax` 和 `WideMLP` 是两个模型家族。审计复用它们，这样测量代码保持可见。

### 阶段顺序

1. 偏差与切片指标
2. 过度自信与可靠性分箱
3. 泄漏与缺失列推理
4. 微型 n 上的线性对宽 MLP
5. 局限卡

```text
=== Limitation card ===
1. Report slice metrics, not only overall accuracy.
2. Compare predicted confidence with empirical hit rate.
3. Hunt for features that cannot exist at decision time.
4. Fit a linear or rule baseline on the same split.
5. If the model fails a slice or a missing-feature test, do not ship the overall score.
```

```mermaid
sequenceDiagram
  participant Main
  participant Bias
  participant Conf
  participant Leak
  participant Base
  Main->>Bias: 切片 A 对 B，去掉站点编码
  Main->>Conf: 准确率、平均置信度、分箱
  Main->>Leak: 诚实、泄漏、缺失泄漏
  Main->>Base: 线性对宽 MLP
  Main->>Main: 打印局限卡
```

### 实验写出的图

- `bias_loss.png`
- `overconf_loss.png`
- `linear_small_n.png`
- `mlp_small_n.png`

泄漏审计打印数字，不写图。缺失列准确率就是评价数字。

## 重新计算切片平均

代表性偏差审计打印了：

```text
group A n=124  acc=0.903
group B n=23   acc=0.826
overall        acc=0.891
```

总体准确率是加权平均：

```text
(124 * 0.903 + 23 * 0.826) / 147
= (111.972 + 18.998) / 147
= 130.970 / 147
≈ 0.891
```

这套算术就是总体准确率可以看起来健康、而某个切片落后的原因。A 组提供了 147 行测试数据中的 124 行。更弱的少数组切片只把总体数字挪动一点点。

```text
majority weight 124/147 ≈ 0.844
minority weight  23/147 ≈ 0.156
```

始终把计数与切片准确率一起公布。没有 `n` 的差距无法解读。

## 一次微型校准计算

假设十行测试数据的预测置信度是 0.90，其中七行正确。该箱的经验准确率是 0.70。该箱过度自信 0.20。

```text
gap = mean_confidence - empirical_accuracy
```

实验的高箱平均置信度是 0.966，经验准确率是 0.775，差距约为 0.191。期望校准误差对这些差距按箱计数加权平均。实验不打印单个 ECE 数字；分箱本身才是教学对象。你可以从打印行计算 ECE：

```text
ECE ≈ (20/120)*|0.564-0.600| + (20/120)*|0.762-0.700| + (80/120)*|0.966-0.775|
    ≈ (20/120)*0.036 + (20/120)*0.062 + (80/120)*0.191
    ≈ 0.006 + 0.010 + 0.127
    ≈ 0.143
```

高箱占主导，因为它持有 120 行测试数据中的 80 行。忽略重箱的校准工作，会错过运营风险。

```mermaid
flowchart LR
  bins[可靠性分箱] --> gap[每箱置信度差距]
  gap --> w[按计数加权]
  w --> ece[加权平均差距]
```

## 超出标签列的泄漏测试

实验的泄漏故意明显。真实泄漏排查对更微妙的列使用同一套缺失特征模式：

1. 带着可疑列训练
2. 不带它训练
3. 在将该列置零或去掉之后，给带列模型打分
4. 如果该列是时间戳，与尊重时间的划分比较

```text
if accuracy collapses when a column is removed at inference,
the model depended on a feature that may not exist at decision time
```

在决策时可用、并且仍能提高诚实准确率的列，是真实特征。被改写的标签列是泄漏。缺失列测试并不代替领域知识；它使依赖变得可测量。

## 微型表上的基线纪律

审计 4 中两个模型的训练准确率都是 1.000，这就是陷阱。对带 16 个输入的宽 MLP 来说，记住 28 行很容易。留出准确率把模型分开：0.769 对 0.615。

```text
train acc answers: can the model fit these rows?
test acc answers:  does the fit travel?
```

当 `n` 很小时，优先选择能走远的模型。额外隐藏单元并不免费。它们把自由度花在噪声特征上。实验中未使用的 13 列噪声，使这种诱惑变得具体。

## 从审计到上线决策

上线决策需要的不只是单个指标。一份实用的评审材料包括：

```text
1. overall test metrics on a locked split
2. slice table with counts
3. reliability bins or a confidence-accuracy gap
4. a missing-feature or time-travel leak check
5. a simple baseline on the same split
6. a statement of who is affected by false positives and false negatives
```

实验用合成数字覆盖前五项。第六项是产品问题。在综合项目中，把坏木箱误判为保留，与把好木箱误判为返工，代价不同。混淆矩阵使这两种错误可计数。伦理从可计数的错误开始。

### 人工复核

当置信度低，或某个切片弱时，人工复核队列可以抓住错误。只有当置信度分数校准到足以给案例排序时，该队列才有用。审计 2 就是使复核阈值有意义的检查。

### 文档

记录训练数据窗口、切片键、基线分数，以及已知的缺失特征风险。第 20 章把验证准确率存在检查点里。局限说明应当放在那个数字旁边。

## 把深度学习的局限写成检查

深度学习是强大的函数逼近器。它并不保证：

- 在采样不足的组别上表现良好
- 校准过的概率
- 对缺失或偏移特征的稳健性
- 在每一张表上都优于线性模型
- 对标签的因果理解
- 在训练分布之外的安全行为

那份清单上的每一项，在本实验或更早章节中都有对应检查。这些检查是有限的。通过它们并不能证明模型是明智的。失败它们，就足以停止上线决策。

```text
training distribution  -->  model  -->  scores
         ^                               |
         |                               v
   shift, slices, missing features, calibration
```

## 值得改动的超参数与审计设置

| 设置 | 实验取值 | 你应当观察到什么 |
|---------|-----------|-------------------------|
| B 组数量 | 70 | 更少的少数组行使不确定性变宽 |
| 去掉站点编码 | 传感器 + 噪声 | 少数组准确率可能改变 |
| 标签翻转率 | 0.12 | 更多翻转降低准确率，并可能恶化校准 |
| 温度 | 1.8 | 更大的 T 降低平均置信度 |
| 泄漏填充值 | 0.0 | 缺失列分数 |
| 微型训练规模 | 28 | 更小的 n 有利于线性基线 |
| 种子 | 21，审计 4 使用 19 | 数字会动；审计问题保持不变 |

改一个设置，预测打印出的比较，然后运行。

## 常见错误与调试提示

**在切片落后时庆祝总体准确率。**  
先打印切片表。

**忽略切片计数。**  
少数组测试切片只有 23 行，很小。把这一点说出来。

**把 softmax 输出当作校准过的概率。**  
比较平均置信度与准确率，并阅读分箱。

**假定温度缩放会提高准确率。**  
它改变置信度。Argmax 保持不变。

**因为测试准确率看起来完美，就保留复制标签的特征。**  
运行缺失列测试。

**用零填充缺失泄漏，并称模型稳健。**  
实验从 1.000 降到 0.775 是失败，不是稳健徽章。

**因为 MLP 训练到训练准确率 1.000 就跳过线性基线。**  
留出准确率才是比较。MLP 的训练准确率 1.000 是记忆。

**在不同划分上拟合基线。**  
使用相同的行。

**在一次编辑里同时改生成器和模型。**  
保持审计可解读。

**在看见错误之后用测试标签选择切片。**  
事先定义切片键。

**在训练集上报告校准。**  
使用留出行。

**因为四项审计“大体通过”就上线。**  
局限卡的最后一行是停止规则：失败的切片或缺失特征测试，阻止总体分数。

一份简短的调试清单：

```text
1. print group counts and the slice accuracy table
2. print mean confidence, test accuracy, and reliability bins
3. compare honest, leaked, and missing-leak accuracies
4. compare linear and MLP test accuracy on the tiny table
5. write the limitation card with the actual numbers beside each line
6. if any stop condition fails, do not ship the overall score
```

## 练习

1. **切片算术。** 从打印出的 A 组和 B 组准确率与计数，把总体准确率重新计算为加权平均。在四舍五入范围内匹配 0.891。

2. **差距阈值。** 假设评审规则说“如果切片差距超过 0.05 就不上线”。代表性审计是否通过？

3. **站点编码消融。** 重新运行审计 1，记录带与不带站点编码时的 B 组准确率。在你的运行上，去掉站点编码是否有帮助？

4. **可靠性图。** 画出三个打印分箱，横轴是平均置信度，纵轴是经验准确率。画出理想对角线。

5. **温度扫描。** 对过度自信概率应用 `T = 1.0`、`1.8` 和 `3.0`。记录平均置信度。Argmax 准确率是否改变？

6. **翻转率。** 把标签翻转率从 0.12 提高到 0.30。准确率和置信度差距发生什么？

7. **更软的泄漏。** 把泄漏列换成 `y + 0.05 * noise`。测试准确率是否仍然看起来可疑地高？缺失列测试是否仍然下降？

8. **诚实的缺失特征。** 在推理时把一个诚实传感器置零，并重新给诚实模型打分。把下降幅度与泄漏的缺失列下降比较。

9. **微型 n 扫描。** 用 28、80 和 200 行训练数据重复审计 4，并保留留出集。在哪个规模上，MLP 追上线性基线？

10. **带数字的局限卡。** 用代表性实验数字填五行卡。用你自己的上线阈值把每一行标为通过或失败，并陈述那些阈值。

## 小结

在本实验中，伦理与局限是带打印数字的审计。总体准确率 0.891 藏住了少数组切片准确率 0.826。平均置信度 0.865 高于测试准确率 0.733，高置信度箱只有 77.5% 的时候正确。泄漏的标签列产生了测试准确率 1.000，然后在泄漏缺失时降到 0.775。在 28 行训练数据上，线性基线胜过宽 MLP，0.769 对 0.615，尽管两者都记住了训练集。

局限卡把那些测量变成停止规则。报告切片。比较置信度与命中率。排查决策时不能存在的特征。拟合简单基线。如果切片或缺失特征测试失败，不要把总体分数上线。

本章结束教学序列。更早章节的模型、指标和检查点仍然有用。只有当评估询问它们在何处失败时，它们才变得负责任。

## 预告：读完本书之后

这 22 章构建了一条从数学和数组到张量、流水线、卷积与循环模型、嵌入、注意力、Transformer、调试、部署、综合项目，以及这些审计的路径。下一步工作属于你：挑选一张小型真实表或你自己的合成任务，写一个基线，训练一个模型，保存检查点，并运行局限卡。

保持前言中的学习方法。阅读概念，运行实验，改一个因素，预测打印结果，并验证。当某个数字看起来好得过分时，运行泄漏审计。当某个数字在平均上看起来不错时，打印切片。当网络看起来必要时，先拟合线性基线。
