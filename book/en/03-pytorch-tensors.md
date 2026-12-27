# Chapter 03 — PyTorch Tensors

> Companion code: `code/ch03_tensors/main.py`  
> Run from the repository root: `python -m code.ch03_tensors.main`

Chapter 01 built the math vocabulary: vectors, matrices, derivatives, and the chain rule. Chapter 02 put that vocabulary into NumPy arrays. This chapter moves the same ideas onto **PyTorch tensors**, the objects later chapters will train, batch, and send through neural networks.

A tensor looks like a NumPy array on purpose. The difference that matters for learning is that a tensor can live on a GPU, remember how it was computed, and report gradients after a backward pass. Those three abilities sit under every training loop in this book.

## Learning Objectives

After this chapter you should be able to:

- Create tensors from Python lists, ranges, random draws, and NumPy arrays
- Read and change `shape`, `dtype`, and `device`
- Index, slice, and mask tensors with the same habits you used in NumPy
- Predict the result of a broadcasted operation and check it against NumPy
- Convert between NumPy arrays and CPU tensors without accidental shared writes
- Mark parameters with `requires_grad=True` and call `.backward()` on a scalar loss
- Draw the computation graph for a short expression and label leaf tensors
- Explain why gradients accumulate and why a training step clears `.grad`
- Recognize in-place writes that break backward
- Fit a linear model with **manual SGD**: tensor math, autograd, and a hand-written update, with no `nn.Module` and no `torch.optim`

## Motivation: Why Tensors Exist

A NumPy linear fit already works. Chapter 02 can estimate a slope and intercept with vectorized arithmetic. Training still asks for one extra job that grows expensive as models deepen: after a prediction and a loss, each parameter needs a gradient.

The training loop has four jobs:

1. Compute a prediction from the current parameters
2. Measure how wrong that prediction is
3. Ask how each parameter contributed to the error
4. Nudge the parameters a little in the direction that reduces the error

You can derive every gradient by hand, as Chapter 01 did for a line. PyTorch instead records the forward computation and walks that record backward. That recording system is called **autograd**.

```mermaid
flowchart LR
  data[Input tensors] --> fwd[Forward computation]
  params[Parameters with requires_grad] --> fwd
  fwd --> loss[Scalar loss]
  loss --> bwd[loss.backward]
  bwd --> grads[Parameter .grad buffers]
  grads --> step[Manual SGD update]
  step --> params
```

The rest of this chapter stays close to that loop: tensor mechanics first, then autograd, then a heater-calibration fit written entirely with tensors.

## What a Tensor Is

A **tensor** is a multi-dimensional array of numbers with a fixed element type, stored on a chosen device. Rank is the number of axes:

| Rank | Everyday name | Example shape | Teaching use |
|------|---------------|---------------|--------------|
| 0 | scalar | `()` | a single loss value |
| 1 | vector | `(90,)` | 90 heater voltages |
| 2 | matrix | `(32, 4)` | a batch of 32 rows, 4 features |
| 3 | 3-D tensor | `(8, 16, 16)` | 8 small grayscale images |
| 4 | 4-D tensor | `(8, 3, 16, 16)` | 8 RGB images |

```text
scalar          vector                 matrix
  3.5           [1.0, 2.0, 3.0]        [[1, 2, 3],
                                        [4, 5, 6]]
shape ()        shape (3,)             shape (2, 3)
```

Every tensor also carries metadata. NumPy users already know shape and dtype. PyTorch adds device and autograd fields:

```text
tensor
 ├── data buffer          the numbers themselves
 ├── shape / stride       how to walk those numbers
 ├── dtype                float32, float64, int64, bool, ...
 ├── device               cpu, cuda:0, ...
 ├── requires_grad        whether autograd should track this value
 └── grad_fn / is_leaf    how this value was produced, if at all
```

```mermaid
flowchart TB
  T[torch.Tensor] --> S[shape / dtype / device]
  T --> G[requires_grad]
  T --> L[is_leaf and grad_fn]
  S --> ops[indexing, reshape, matmul]
  G --> graph[computation graph]
  L --> graph
```

Print those fields whenever a later chapter throws a shape or device error. Most training bugs are metadata bugs.

## Creating Tensors

The lab starts with six constructors. Each one answers a different question: “I already have numbers,” “I need a blank slate,” “I need a regular grid,” or “I need noise.”

```python
from_list = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 3)
sequence = torch.arange(0, 6, dtype=torch.float32).reshape(2, 3)
grid = torch.linspace(-1.0, 1.0, steps=5)
noise = torch.randn(2, 3)
```

`torch.tensor(...)` copies the Python values you pass in and infers a dtype. Nested lists of floats become `float32` by default, which is the dtype this book uses for almost every trainable value. `torch.zeros` and `torch.ones` allocate filled buffers for accumulators, masks, and dummy batches.

`torch.arange` builds a half-open range. The lab casts it to `float32` and reshapes it into a `(2, 3)` table:

```text
arange(0, 6)  ->  [0, 1, 2, 3, 4, 5]
reshape(2, 3) ->  [[0, 1, 2],
                   [3, 4, 5]]
```

`torch.linspace(-1.0, 1.0, steps=5)` includes both endpoints: `-1.0, -0.5, 0.0, 0.5, 1.0`. The heater dataset later uses the same constructor to place 90 voltages between `-2` and `2`. `torch.randn(2, 3)` draws from a standard normal distribution. Combined with `set_seed(42)` at the start of `main()`, those draws are repeatable.

```mermaid
flowchart TD
  need{What do you already have?}
  need -->|Python numbers| tensor["torch.tensor"]
  need -->|a shape to fill| fill["zeros / ones"]
  need -->|a numeric range| range["arange / linspace"]
  need -->|random values| rand["randn"]
  need -->|a NumPy array| numpy["from_numpy or torch.tensor"]
  tensor --> meta[inspect shape, dtype, device]
  fill --> meta
  range --> meta
  rand --> meta
  numpy --> meta
```

After every creation, print `tuple(t.shape)` and `t.dtype`. Shape bugs hide until a later multiply fails. Dtype bugs hide until a loss becomes an integer or a gradient refuses to exist.

`reshape`, `view`, `unsqueeze`, and `squeeze` rearrange axes and keep the same measurements.

```text
voltage shape (90,)  --unsqueeze(1)-->  column shape (90, 1)
```

A later chapter will want that column so a bias or a weight matrix can broadcast cleanly. Prefer `reshape` unless you specifically need a view: `reshape` can copy when needed, while `view` requires compatible strides.

## Device and Dtype

Two tensors can hold the same numbers and still refuse to add, because they live on different devices or use incompatible dtypes.

### Device: where the buffer lives

The shared helper `code.common.device.get_device()` returns CUDA when it is available and CPU otherwise. The lab prints the selected device, then moves the training voltages and readings with `.to(device)`. On a laptop without a GPU the move leaves the tensors on CPU, and the same source still runs on a CUDA machine.

```mermaid
flowchart LR
  create[Create tensor on CPU] --> check{CUDA available?}
  check -->|yes| gpu[tensor.to cuda]
  check -->|no| cpu[tensor stays on cpu]
  gpu --> compute[All operands must share a device]
  cpu --> compute
```

```text
CPU memory                         GPU memory
+------------------+               +------------------+
| voltage, reading |  --.to()-->   | voltage, reading |
| weight, bias     |               | weight, bias     |
+------------------+               +------------------+
 plotting / NumPy                    training kernels
```

Rules that prevent the most common device errors:

- Create a tensor on the device you intend to use, or move it immediately with `.to(device)`
- Move every operand of an operation: inputs, targets, and parameters
- Move results back to CPU before converting to NumPy or calling Matplotlib
- Keep a single `device` variable and pass it around

The lab converts training tensors back for plotting with:

```python
voltage_cpu = voltage.detach().cpu().numpy()
```

`detach()` drops the autograd history so the conversion is a plain numeric buffer. `cpu()` is harmless on a CPU-only run and required on a GPU run.

### Dtype: what kind of number each slot stores

PyTorch’s default floating dtype is `float32`. That choice uses half the memory of `float64` and runs quickly on GPUs. Scientific NumPy code often defaults to `float64`. When you convert arrays into tensors, state the dtype you want.

| dtype | Typical role in this book |
|-------|---------------------------|
| `torch.float32` | features, parameters, activations, losses |
| `torch.float64` | rare high-precision checks |
| `torch.int64` | class indices, gather indices |
| `torch.bool` | masks such as `table > 6` |

The lab creates a `float32` vector, casts a copy to `float64`, and builds an `int64` mask tensor. Integer tensors are excellent labels. Trainable weights stay in floating point, because autograd tracks floating-point values.

```text
[1.25, -0.5, 3.0]   dtype=float32   can require grad
[1.25, -0.5, 3.0]   dtype=float64   can require grad, more memory
[1, 0, 1]           dtype=int64     indices / masks
```

Mixing dtypes in one expression often promotes the result. Pick `float32` for the training path and stay there, so a saved checkpoint and a plotted prediction agree on width.

## Indexing and Slicing

If you can slice a NumPy array, you can slice a tensor. The lab builds a `(3, 4)` table with `torch.arange(12).reshape(3, 4)`:

```text
        col0  col1  col2  col3
row0     0     1     2     3
row1     4     5     6     7
row2     8     9    10    11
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
  table --> mask["table[table > 6] -> 1-D selection"]
```

Two indexing facts matter later:

1. A basic slice such as `table[:, 2]` is usually a **view**. Writing into the slice writes into the original table.
2. A boolean mask or a list of integer indices usually returns a **copy**. The selected values are gathered into a new buffer.

```text
view (shares storage)              copy (independent)
table[:, 2]                        table[table > 6]
     |                                  |
     +--> edit affects table            +--> edit stays local
```

When a training bug looks like “I changed a batch and the dataset changed too,” suspect a view. Call `.clone()` when you need an independent tensor. Negative indices and `...` work as they do in NumPy. `table[-1]` is the last row. For a 4-D image batch, `images[:, 0, ...]` keeps every sample, the first channel, and all remaining spatial axes.

## Broadcasting versus NumPy

Broadcasting lets a smaller tensor stretch across a larger one without writing an explicit loop. PyTorch follows the same rule you practiced in Chapter 02.

Compare shapes from the **right**. Two axes are compatible when they are equal, or when one of them is `1`. Missing axes on the left count as `1`.

```text
column shape:     3  1
row shape:        1  4
----------------------
result shape:     3  4
```

The lab builds exactly that pair and adds them:

```python
column = torch.tensor([[10.0], [20.0], [30.0]])  # (3, 1)
row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])       # (1, 4)
torch_sum = column + row                         # (3, 4)
```

```text
column          row stretched              result
[[10],          [[1, 2, 3, 4],             [[11, 12, 13, 14],
 [20],     +     [1, 2, 3, 4],      =       [21, 22, 23, 24],
 [30]]           [1, 2, 3, 4]]              [31, 32, 33, 34]]
```

The same addition in NumPy produces the same matrix. The lab checks that with `np.allclose`. Once broadcasting is familiar, tensor arithmetic feels like array arithmetic with extra metadata.

```mermaid
flowchart LR
  a["column (3, 1)"] --> rule[align axes from the right]
  b["row (1, 4)"] --> rule
  rule --> ok{each axis equal or 1?}
  ok -->|yes| out["result (3, 4)"]
  ok -->|no| err[shape error]
```

A linear model uses broadcasting constantly. In the lab, `weight * voltage + bias` multiplies a scalar weight by a `(90,)` voltage vector and adds a scalar bias. Both scalars stretch across the 90 samples.

Broadcasting fails when two axes are both greater than 1 and unequal. `(90,)` plus `(89,)` is an error. `(90, 1)` plus `(90,)` becomes `(90, 90)`, which is legal and almost never what a regression model wanted. When a residual suddenly becomes a square matrix, print both shapes before you blame the optimizer.

## NumPy Interoperability

Early chapters move data between the two libraries often. The conversion rules are short and easy to get wrong.

| Direction | Call | Memory |
|-----------|------|--------|
| NumPy → tensor, shared | `torch.from_numpy(array)` | shares the buffer |
| NumPy → tensor, copied | `torch.tensor(array)` | independent copy |
| tensor → NumPy, shared | `tensor.numpy()` | shares the buffer, CPU only |
| tensor → NumPy, copied | `tensor.detach().clone().numpy()` | independent copy |

The lab demonstrates the shared path:

```python
array = np.array([0.5, 1.5, 2.5], dtype=np.float32)
shared = torch.from_numpy(array)
copied = torch.tensor(array)
array[0] = 9.0
# shared becomes [9.0, 1.5, 2.5]
# copied stays  [0.5, 1.5, 2.5]
```

```text
NumPy array ----from_numpy----> shared tensor
     ^                               |
     +--------- .numpy() ------------+
              same storage

torch.tensor(array)  -->  separate storage
.clone().numpy()     -->  separate storage
```

```mermaid
flowchart TD
  np[NumPy array] -->|from_numpy| shared[shared CPU tensor]
  np -->|torch.tensor| copied[copied tensor]
  shared -->|write either side| both[both views change]
  copied -->|write either side| one[only that object changes]
  gpu[CUDA tensor] --> cpu[".cpu() first"] --> np2[then .numpy]
```

`from_numpy` and `.numpy()` require a CPU tensor. `.numpy()` also requires a detached tensor, or a tensor that does not need grad. Shared memory is convenient and easy to misuse: if a plotting helper mutates the array, the tensor changes too. The lab’s last conversion uses `shared.detach().clone().numpy()` to freeze an independent snapshot.

Dtype also travels with the conversion. A NumPy `float64` array becomes a `float64` tensor under `from_numpy`. Cast with `.to(torch.float32)` when the training path expects the default width.

## Autograd: `requires_grad` and `backward`

Autograd is a tape recorder. When a tensor has `requires_grad=True`, every arithmetic operation that touches it appends a node to a computation graph. The forward pass produces a result **and** a recipe for differentiating that result.

The lab’s scalar demo is small enough to check by hand:

```text
x = 2.0                  constant
w = 1.5                  leaf, requires_grad
b = -0.5                 leaf, requires_grad
hidden = w * x + b       = 2.5
y      = hidden ** 2     = 6.25
```

Hand derivatives, using the chain rule from Chapter 01:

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

After `y.backward()`, the lab prints `w.grad=10.0000` and `b.grad=5.0000`. Autograd and the hand calculation agree.

```mermaid
flowchart BT
  w["w = 1.5  leaf"] --> mul["Mul  w * x"]
  x["x = 2.0  constant"] --> mul
  mul --> add["Add  + b"]
  b["b = -0.5  leaf"] --> add
  add --> hidden["hidden = 2.5"]
  hidden --> pow["Pow  hidden ** 2"]
  pow --> y["y = 6.25"]
  y -.->|backward| pow
  pow -.->|d=5.0| hidden
  hidden -.-> add
  add -.->|w.grad = 10| w
  add -.->|b.grad = 5| b
```

Read that graph from the bottom on the forward pass and from the top on the backward pass. Each node knows a local derivative. Autograd multiplies those local derivatives along every path back to a leaf.

`.backward()` is defined for a **scalar** output in the usual training pattern. A loss such as mean squared error is already a scalar, so `loss.backward()` is the standard call. After backward, leaf parameters hold gradients in `.grad`. `x` never receives a gradient in the demo because it was created without `requires_grad`. Inputs and labels usually stay in that state. Parameters opt in.

## Computation Graphs in More Detail

A computation graph is a directed record of “this value was produced from those values by this operation.”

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

forward:  leaves --> hidden --> y
backward: y --> hidden --> w.grad and b.grad
```

Each box is a tensor. Each named operation is a `grad_fn` living on the output tensor. The lab prints `hidden.grad_fn = AddBackward0` and `y.grad_fn = PowBackward0`. A tensor with a `grad_fn` was produced by the graph. A user-created parameter usually has `grad_fn is None`.

Graphs are built dynamically. A Python `if` or a data-dependent loop can change the graph from step to step. By default, `backward()` frees the saved buffers after it finishes. A second `backward()` on the same `y` then fails unless the first call used `retain_graph=True`. Training loops run a fresh forward pass every step, which builds a fresh graph.

The same idea scales to the heater model. Voltage, weight, and bias feed a multiply and an add. The prediction meets the reading in a residual, a square, and a mean. Backward starts at that scalar mean and returns to the two parameter leaves.

```mermaid
flowchart BT
  voltage[voltage] --> mul[Mul]
  weight[weight leaf] --> mul
  mul --> add[Add]
  bias[bias leaf] --> add
  add --> pred[pred]
  pred --> sub[residual]
  reading[reading] --> sub
  sub --> sq[square]
  sq --> mean[mean MSE]
  mean -.->|backward| weight
  mean -.->|backward| bias
```

## Gradient Accumulation

`.grad` is a buffer, and `backward()` **adds** into that buffer. It keeps the previous contents and sums the new derivative on top.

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
  start["w.grad empty"] --> b1[first.backward]
  b1 --> g4["w.grad = 4"]
  g4 --> b2[second.backward, no zero]
  b2 --> g7["w.grad = 7"]
  g7 --> z["w.grad.zero_()"]
  z --> b3[third.backward]
  b3 --> g4b["w.grad = 4"]
```

```text
step without clearing          step with clearing
----------------------         -------------------
backward -> grad = 4           backward -> grad = 4
backward -> grad = 7           zero     -> grad = 0
backward -> grad = 10          backward -> grad = 4
```

Accumulation is a feature. Some training recipes split one large batch into smaller micro-batches and add their gradients before a single parameter update. For the ordinary loop in this chapter, leftover gradients distort the next step. If you skip the clear, step 2 uses the sum of step 1 and step 2, and the updates grow even when the learning rate stays fixed.

The lab’s manual SGD therefore ends every step with `weight.grad.zero_()` and `bias.grad.zero_()`. Setting `.grad` to `None` is another valid reset. Either habit works if you use it every step, after the parameter update has already read the gradient.

## Leaf versus Non-leaf Tensors

A **leaf** tensor is a starting point of the graph. Parameters you create with `requires_grad=True` are leaves. A **non-leaf** tensor is produced by an operation on other tensors.

```text
w       is_leaf=True     created by the user, requires_grad
b       is_leaf=True
hidden  is_leaf=False    produced by Mul and Add
y       is_leaf=False    produced by Pow
```

```mermaid
flowchart TB
  subgraph leaves[Leaf tensors]
    w[w]
    b[b]
  end
  subgraph internals[Non-leaf tensors]
    hidden[hidden]
    y[y]
  end
  w --> hidden
  b --> hidden
  hidden --> y
  y -->|backward fills| wgrad[w.grad]
  y -->|backward fills| bgrad[b.grad]
```

Autograd keeps `.grad` on leaves because those are the values an optimizer updates. Non-leaf gradients are discarded after backward unless you call `.retain_grad()` on that intermediate tensor. The lab therefore inspects `is_leaf` and `grad_fn` on `hidden`. After `loss.backward()`, inspect `weight.grad`. The loss itself is a non-leaf scalar; the backward walk has already consumed its local gradient of 1.

Leaves have a second restriction: many in-place writes on a leaf that requires grad are forbidden, because autograd needs the original leaf value.

## In-place Pitfalls

An **in-place** operation writes into an existing buffer. Names that end with an underscore are the usual signal: `add_`, `mul_`, `zero_`, `copy_`. The syntax `hidden += 1.0` is also in-place.

In-place writes save memory. They also overwrite numbers that backward may still need. PyTorch tracks a version counter on each tensor. If backward discovers that a saved value was overwritten, it raises a `RuntimeError`.

```python
w = torch.tensor(1.5, requires_grad=True)
hidden = w * 2.0
y = hidden ** 2
hidden.add_(1.0)   # overwrites the buffer y.backward() needs
y.backward()
```

The run catches the error and prints a message about a variable needed for gradient computation that was modified in-place. The safe rewrite uses a new tensor:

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
  fwd[forward builds graph] --> choice{next write}
  choice -->|out of place: hidden + 1| fresh[new tensor, old buffer kept]
  choice -->|in place: hidden.add_ 1| overwrite[saved buffer changes]
  fresh --> ok[backward succeeds]
  overwrite --> fail[backward raises RuntimeError]
```

```text
Unsafe                                 Safe
------                                 ----
hidden = w * 2                         hidden = w * 2
y = hidden ** 2                        y = (hidden + 1) ** 2
hidden.add_(1)                         y.backward()
y.backward()  -> error
```

Some in-place writes stay quiet when backward never needed the overwritten buffer. A later change to the formula can make the same write illegal. Prefer out-of-place arithmetic in model code.

There is one in-place pattern this chapter does use, and it is safe because it sits inside `torch.no_grad()` after backward has finished:

```python
with torch.no_grad():
    weight -= learning_rate * weight.grad
    bias -= learning_rate * bias.grad
    weight.grad.zero_()
    bias.grad.zero_()
```

The parameter update must change the leaf values. `no_grad` tells autograd to skip recording that write, so the next forward pass starts a clean graph from the updated leaves. `weight.grad.zero_()` is also in-place. It is the standard way to clear a gradient buffer and is expected.

## Manual SGD: A Tensor Linear Model

The chapter project calibrates a toy lab bench. A heater voltage `x` produces a sensor reading `y`. The synthetic generator uses a hidden true line plus noise:

```text
y ≈ 1.75 * x - 0.60 + noise
x takes 90 evenly spaced values from -2 to 2
noise_std = 0.28
prediction = weight * voltage + bias
loss       = mean( (prediction - reading)^2 )
```

```mermaid
flowchart LR
  v[voltage] --> pred[weight * voltage + bias]
  w[weight leaf] --> pred
  b[bias leaf] --> pred
  pred --> loss[MSE vs reading]
  r[reading] --> loss
  loss --> bw[backward]
  bw --> sgd[manual SGD + zero grads]
  sgd --> w
  sgd --> b
```

The lab uses tensor math, autograd, and a hand-written update. `nn.Linear` and `torch.optim.SGD` stay out of this chapter so every tensor in the loop remains visible.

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
one SGD step
------------
1. forward:   pred, loss
2. backward:  fill weight.grad and bias.grad
3. update:    param := param - lr * param.grad
4. clear:     param.grad := 0
5. repeat with the new param values
```

The learning rate is `0.08` and the loop runs `160` steps. Those names live at the top of `train_linear_manual_sgd` so you can change one number and re-run.

A representative CPU run with seed 42 reports:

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

The slope lands on the true `1.75`. The intercept lands near `-0.60`; leftover noise keeps it a little high. The MSE falls quickly in the first ten steps and then sits near the noise floor.

```text
loss
4.6 |*
2.9 |  *
0.13|     **
0.06|       **************
    +---------------------- step
     0  1  9          159
```

Three figures are written to `code/ch03_tensors/outputs/`: `sgd_loss.png`, `linear_fit.png`, and `sgd_path.png`. The path plot uses `plot_contour_path`, which labels the axes `w0` and `w1`. In this lab those axes are the slope and the intercept.

## Worked Walkthrough of the Lab Code

Open `code/ch03_tensors/main.py` beside this section. The file is one runnable script with small demo functions and a `main()` that calls them in teaching order.

```python
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.device import get_device
from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line
```

This is the same import pattern as `code/ch01_math_warmup/main.py`. The repository root is added to `sys.path` so `python -m code.ch03_tensors.main` can find the shared helpers. `set_seed` fixes Python, NumPy, and PyTorch RNGs. `get_device` chooses CPU or CUDA.

`demo_creation` prints the shape and dtype of a list-built matrix, then shows zeros, ones, a reshaped range, a linspace grid, and a random draw. Confirm that `torch.tensor` produced `float32` and shape `(2, 3)`. `demo_device_and_dtype` creates a CPU `float32` vector, moves it to the selected device, casts a copy to `float64`, and builds an `int64` mask. On a CPU-only machine the printed device stays `cpu` after `.to(device)`.

`demo_indexing` prints the `(3, 4)` table, one row, one column, a `2 x 2` block, and the values greater than 6. `demo_broadcasting` adds a `(3, 1)` column to a `(1, 4)` row, prints the `(3, 4)` result, and asserts agreement with NumPy. A row of shape `(4,)` still broadcasts; a row of shape `(3,)` fails the right-aligned rule. `demo_numpy_interop` writes into a NumPy array and shows that `from_numpy` sees the write while `torch.tensor` keeps the original copy. The final clone is the snapshot you would keep for a report.

`demo_autograd` builds `y = (w * x + b) ** 2`, calls `y.backward()`, and prints leaf flags, gradients, and `grad_fn` names. Confirm `w.grad=10` and `b.grad=5`. `demo_grad_accumulation` calls backward twice without clearing, prints `7`, then zeros the buffer and shows a fresh `4`. `demo_inplace_pitfall` wraps the illegal `hidden.add_(1.0)` in `try/except` so the rest of the lab can continue; the safe path prints gradient `16`.

`make_heater_readings` builds the synthetic bench data. `mse_loss` returns a scalar tensor that still belongs to the graph. `train_linear_manual_sgd` owns the parameter leaves and the 160-step loop. After training, `main()` detaches the fitted parameters, builds a dense `x_line` with NumPy, evaluates the fitted line, and saves the three plots.

```mermaid
sequenceDiagram
  participant Main
  participant Model
  participant Autograd
  Main->>Model: train_linear_manual_sgd
  loop 160 steps
    Model->>Model: pred and MSE
    Model->>Autograd: loss.backward
    Autograd-->>Model: weight.grad, bias.grad
    Model->>Model: no_grad SGD update and zero grads
  end
  Model-->>Main: fitted weight, bias, history
```

| Name | Lab value | What you should observe |
|------|-----------|-------------------------|
| `learning_rate` | `0.08` | larger values fit faster until they oscillate |
| `steps` | `160` | fewer steps may stop before the noise floor |
| `noise_std` | `0.28` | more noise raises the final MSE |
| `true_w`, `true_b` | `1.75`, `-0.60` | the estimates should follow the new truth |
| seed | `42` | a new seed changes the noise draw; the true line stays |

Change one name, predict the printout, then run.

## Common Mistakes and Debugging Tips

**Forgetting `requires_grad` on a parameter.** The forward pass still runs. `loss.backward()` then fails, or `.grad` stays `None`. Print `weight.requires_grad` before the loop.

**Calling `.backward()` twice on the same graph.** The second call fails because the default backward frees saved buffers. Run a new forward pass each step.

**Skipping `grad.zero_()`.** Updates use a growing sum of old gradients. Print `weight.grad` at the start of a step; it should be freshly filled.

**Updating parameters outside `torch.no_grad()`.** The update is recorded, and later backwards become confusing or illegal. Keep the update and the `zero_()` calls inside `no_grad`.

**In-place edits on tensors that belong to the graph.** `relu_`, `+=`, and slice writes are frequent offenders. Prefer out-of-place forms in the forward pass.

**Device mismatch.** `voltage` on CUDA and `weight` on CPU cannot multiply. Move the whole group with the same `device` variable. After training, `.cpu()` before NumPy.

**Dtype mismatch or integer parameters.** Cast features and parameters to `float32` at the boundary. An `int64` weight cannot require grad.

**Shared NumPy memory.** `torch.from_numpy` is a view. Copy when the two objects must live independent lives.

**Broadcasting that runs and is still wrong.** `(90, 1) - (90,)` becomes `(90, 90)`. Print `pred.shape` and `reading.shape` and require them to match.

**Using `.item()` before the loss exists.** `.item()` returns a Python float and cuts the graph. Use it for logging.

**Plotting a CUDA tensor.** Matplotlib wants CPU NumPy arrays. Use `detach().cpu().numpy()`.

**Expecting non-leaf `.grad` to be populated.** Read leaf gradients. Call `.retain_grad()` only when you are deliberately inspecting an intermediate value.

```text
1. print shape, dtype, device for every operand
2. print requires_grad and is_leaf for every parameter
3. print loss.item() and both .grad values after backward
4. confirm grads are cleared at the end of the step
5. if backward fails, look for an in-place write in the forward pass
```

## Exercises

1. **Hand check.** Let `w = 0.5`, `x = 4.0`, `b = 1.0`, and `y = (w * x + b) ** 2`. Compute `hidden`, `y`, `dy/dw`, and `dy/db` on paper. Then edit `demo_autograd` to use those values and confirm the printed gradients.
2. **Accumulation on purpose.** Modify `demo_grad_accumulation` so the second backward is preceded by `w.grad.zero_()`. Predict the three printed gradients before you run.
3. **Broadcast audit.** In `demo_broadcasting`, replace the row with a tensor of shape `(4,)`. Does the result shape change? Then try a row of shape `(3,)` and explain the error from the right-aligned rule.
4. **Shared versus copied memory.** After `demo_numpy_interop`, add a write into `copied` and print `array`, `shared`, and `copied`. Which objects move together?
5. **Break the SGD loop.** Comment out both `grad.zero_()` lines in `train_linear_manual_sgd`. Run the lab and describe the loss curve. Restore the lines afterward.
6. **Learning-rate sweep.** Run the fit with learning rates `0.01`, `0.08`, and `0.5`. Record the step-0 loss, the step-39 loss, and the final `(w, b)`.
7. **Column shapes.** Rewrite the forward pass as `voltage.unsqueeze(1) * weight + bias` so the prediction has shape `(90, 1)`. Adjust the reading tensor to match.
8. **Device printout.** Print `weight.device` inside the training loop after `voltage` and `reading` have been moved. Does that device match `get_device()`?
9. **Safe rewrite.** Replace the failing in-place demo with `hidden = hidden + 1.0` before `y = hidden ** 2`. Does backward succeed? How does the printed gradient change?
10. **From tensors toward a pipeline.** Split the 90 readings into the first 70 for training and the last 20 for a held-out check. After training, compute MSE on the held-out voltages with backward turned off. Chapter 04 formalizes that split.

## Summary

A PyTorch tensor is an array with a dtype, a device, and optional autograd history. Creation, indexing, and broadcasting follow the NumPy habits from Chapter 02, with extra care around shared memory and device placement. `requires_grad=True` marks the leaves of a computation graph. A scalar loss can call `.backward()`, which walks the graph and **adds** into each leaf’s `.grad` buffer, so training clears those buffers every step. In-place writes can overwrite buffers that backward still needs; the SGD update itself runs under `torch.no_grad()`.

The chapter lab closes the loop: heater voltages and readings, a two-parameter linear model, mean squared error, autograd, and a hand-written SGD step. The fitted slope recovers `1.75`, and the loss curve falls to the noise floor. Later chapters keep this loop and replace the hand-written pieces with `Dataset`, `nn.Module`, and `torch.optim`.

## Preview of Chapter 04: Data Preparation

A correct tensor loop can still learn the wrong lesson if the data are poorly prepared. Chapter 04 turns to that problem. You will split examples into training, validation, and test portions; scale features with statistics computed on the training split only; and watch how leakage appears when future information sneaks into those statistics. You will also meet simple `Dataset` transforms that turn raw rows into the tensors this chapter already knows how to train.

Keep the heater fit in mind as you read. The voltages in this lab were already numeric and complete. Real tables arrive with missing entries, mixed units, and a tempting urge to normalize with the whole file before splitting. Chapter 04 is the discipline that keeps the tensors honest before Chapter 05 wraps them in a full training pipeline.
