# Chapter 02 — NumPy Basics for Machine Learning

> Companion code: `code/ch02_numpy/`  
> Run from the repository root: `python -m code.ch02_numpy.main`

Chapter 01 treated vectors and matrices as mathematical objects: a weight vector, a residual, a gradient. This chapter gives those objects a home in working code. NumPy’s `ndarray` is the array type that almost every later lab in this repository still uses for data generation, metric computation, and sanity checks, even after PyTorch tensors arrive in Chapter 03.

The goal is practical fluency. After this chapter you should be able to look at a printed `shape` and `dtype`, predict whether two arrays can combine, replace a nested Python loop with a vectorized expression, and fit a small linear model with matrix multiplication and reductions alone.

## Learning Objectives

By the end of this chapter you should be able to:

- Create arrays from lists and from constructors such as `zeros`, `ones`, `arange`, and `linspace`.
- Read and explain `shape`, `ndim`, `size`, and `dtype` before doing arithmetic.
- Select rows, columns, blocks, and boolean-masked subsets without mixing up views and copies.
- Apply broadcasting rules to combine an `(n, d)` matrix with a `(d,)` vector or an `(n, 1)` column.
- Replace element-wise Python loops with vectorized NumPy operations and explain why that is faster.
- Use `@` for matrix multiplication, `reshape` to change layout, and reductions such as `sum`, `mean`, and `std` along a chosen axis.
- Implement multivariate linear regression with a feature matrix, a bias column, mean squared error, and gradient descent written only with NumPy.
- Recognize the shape mistakes that later show up as silent bugs in tensor code.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch02_numpy.main
```

The script seeds NumPy, prints a sequence of teaching demos, fits a two-feature linear model, and writes three figures under `code/ch02_numpy/outputs/`. Read the console output next to this chapter: every printed shape is there so you can check your mental model against the machine.

```mermaid
flowchart LR
  seed[set_seed] --> demos[Array demos]
  demos --> data[Synthetic feature matrix]
  data --> gd[Vectorized gradient descent]
  gd --> plots[Save loss, fit, and weight-path plots]
```

## Motivation: Why Arrays Come Before Tensors

A machine-learning table is rarely a single number. One house has several measurements. One minibatch has many rows. One training step updates many weights at once. Python lists can store those values, but they do not know about columns, dtypes, or matrix products. Nested loops can compute a prediction, but they hide the algebra and they run slowly once the table grows.

NumPy sits between pure Python and PyTorch:

```text
Python lists          NumPy ndarray           PyTorch Tensor
-----------          --------------           --------------
flexible objects     typed numeric block      typed numeric block
slow loops           vectorized CPU math      CPU or GPU math
no broadcasting      broadcasting rules       same broadcasting rules
no autograd          no autograd              autograd + optimizers
```

If you can already see a dataset as an `(n_samples, n_features)` matrix, Chapter 03 becomes a change of container. The shapes stay the same. The gradient formula stays the same. What changes is that PyTorch can record the operations and run them on a GPU.

This chapter therefore spends its time on array thinking: layout, type, selection, broadcasting, and reductions. The mini project is linear regression because that model is almost entirely those ideas stacked together.

## Core Concepts

### The ndarray as a typed block of numbers

An `ndarray` stores elements of one dtype in a rectangular layout. The values live in a flat buffer. The `shape` tuple tells NumPy how to interpret that buffer as rows, columns, or higher-dimensional axes.

```text
values in memory (row-major sketch):

  [ 0, 1, 2, 3, 4, 5 ]

shape (2, 3) interprets them as:

        col0  col1  col2
  row0    0     1     2
  row1    3     4     5

shape (3, 2) interprets the same six numbers as:

        col0  col1
  row0    0     1
  row1    2     3
  row2    4     5
```

That sketch is the reason `reshape` is cheap when the total number of elements stays the same: the buffer can stay put while the shape metadata changes.

Useful constructors in this chapter:

| Call | Result |
|------|--------|
| `np.array([[1, 2], [3, 4]])` | array built from nested lists |
| `np.zeros((n, d))` | all zeros, default float64 |
| `np.ones(n)` | all ones |
| `np.arange(12)` | integers `0 .. 11` |
| `np.linspace(0, 1, 5)` | five evenly spaced floats |
| `np.random.uniform(...)` | synthetic features in the lab |

Always print the metadata of a new array before you trust a formula that uses it. The lab helper `describe_array` prints `shape`, `ndim`, `dtype`, and `size` for exactly this reason.

### dtype: the contract for every element

`dtype` is the type of every element. Common choices in this book:

| dtype | Typical use |
|-------|-------------|
| `int64` | counts, class indices, `arange` output |
| `float32` | many neural-network weights later |
| `float64` | default for scientific NumPy work and this lab |
| `bool` | masks from comparisons |

Integer arrays and float arrays do not behave the same way under division and under in-place updates. In modern NumPy, `np.array([1, 2, 3]) / 2` promotes to floats, but `//` still floors. A more dangerous pattern is writing a float into an integer array:

```python
counts = np.array([1, 2, 3], dtype=np.int32)
# counts[0] = 1.8   # stores 1, silently truncating
```

The lab converts integer tables to `float64` before regression. Training code later in the book will usually keep features and weights in floating point from the start.

A second dtype habit: reductions such as `mean` often promote integers to floats, which is convenient, but you should still know the dtype you started with. Mixed integer and float arithmetic produces floats. That promotion is helpful until a later `astype(int)` throws the fraction away.

### Shape, ndim, and size

Three attributes answer most layout questions:

- `ndim`: how many axes
- `shape`: length of each axis
- `size`: product of the shape entries, the element count

```text
scalar-like array     shape ()        ndim 0    size 1
vector                shape (n,)      ndim 1    size n
matrix                shape (n, d)    ndim 2    size n*d
batch of matrices     shape (b, n, d) ndim 3    size b*n*d
```

A 1-D array of length `n` is **not** the same object as a column matrix of shape `(n, 1)` or a row matrix of shape `(1, n)`, even though all three hold `n` numbers. Broadcasting and matrix multiplication treat them differently. This distinction returns in every later chapter.

```mermaid
flowchart TD
  arr[ndarray] --> ndim[ndim: number of axes]
  arr --> shape[shape: length of each axis]
  arr --> size[size: total elements]
  arr --> dtype[dtype: element type]
  shape --> layout[How indexing and matmul interpret the buffer]
```

Axis numbering is zero-based and follows the shape tuple. For a matrix of shape `(n, d)`:

```text
axis 0  -->  rows, usually samples
axis 1  -->  columns, usually features
```

When a function takes `axis=0`, it collapses rows and leaves one value per column. When it takes `axis=1`, it collapses columns and leaves one value per row. Drawing the axes on paper prevents most reduction bugs.

### Indexing and slicing

Indexing a matrix uses commas, one entry per axis:

```python
table[1, 2]      # single element, row 1, column 2
table[1]         # entire row 1, shape (d,)
table[:, 2]      # entire column 2, shape (n,)
table[1:3, 0:2]  # rows 1 and 2, columns 0 and 1
```

Slicing uses the half-open interval familiar from Python lists: start is included, stop is excluded. Negative indices count from the end. A bare colon keeps the whole axis.

Boolean masks select entries or rows that satisfy a condition:

```python
mask = table[:, 0] >= 6.0     # shape (n,), dtype bool
kept = table[mask]            # rows whose first feature is large
```

```text
table rows:     0    1    2    3
first column:   0    3    6    9
mask >= 6:      F    F    T    T
kept rows:                2    3
```

Masks are how later chapters drop invalid labels, keep a validation split, or inspect large residuals. The mask length must match the axis being filtered.

Fancy indexing with an integer array, such as `table[[0, 2, 3]]`, also selects rows. Unlike a simple slice, many fancy-indexing results are copies. When you are unsure, print whether a later write changes the original table.

### Views versus copies

A basic slice of an ndarray is often a **view**: a new Python object that still points at the same buffer. Writing through the view changes the original array.

```text
table[:, 1]  is a view of column 1

   table                 view
  +-----------+         +---+
  | 0  1  2   | ------> | 1 |
  | 3  4  5   |         | 4 |
  | 6  7  8   |         | 7 |
  | 9 10 11   |         |10 |
  +-----------+         +---+

view[0] = -99  also changes table[0, 1]
```

A `.copy()` allocates a new buffer. Writes to the copy leave the original alone. The lab demonstrates both behaviors on purpose. Accidental view writes are a common source of “the dataset changed and I do not know why” bugs.

`reshape` often returns a view when the new shape is compatible with the existing memory layout. `flatten` always copies. If a later operation must not disturb the source table, copy first.

### Broadcasting

Broadcasting lets NumPy combine arrays whose shapes are not identical, as long as the shapes are compatible. Compare shapes from the **right**. Two axis lengths are compatible when they are equal, or when one of them is 1.

```text
X        shape (4, 3)
col_mean shape    (3,)     treated as (1, 3)
--------------------------------
result   shape (4, 3)      each row minus the same mean vector
```

ASCII picture of column centering:

```text
X                         col_mean
[ 1, 10, 100 ]            [ 2.5, 25, 250 ]
[ 2, 20, 200 ]     minus  [ 2.5, 25, 250 ]
[ 3, 30, 300 ]            [ 2.5, 25, 250 ]
[ 4, 40, 400 ]            [ 2.5, 25, 250 ]

centered
[-1.5, -15, -150 ]
[-0.5,  -5,  -50 ]
[ 0.5,   5,   50 ]
[ 1.5,  15,  150 ]
```

A length-`n` vector does **not** broadcast as a column against an `(n, d)` matrix unless you reshape it to `(n, 1)`:

```text
row_scale shape (4,)     vs X shape (4, 3)   --> error or wrong alignment
row_scale shape (4, 1)   vs X shape (4, 3)   --> each row scaled
```

```mermaid
flowchart TD
  align[Align shapes from the right] --> equal{Axis lengths equal?}
  equal -->|yes| ok[Keep that length]
  equal -->|no| one{One length is 1?}
  one -->|yes| stretch[Stretch the length-1 axis]
  one -->|no| fail[Broadcasting error]
  stretch --> ok
  ok --> next[Move one axis left]
```

Broadcasting is powerful and quiet. A wrong reshape can produce a numerically plausible array with the wrong meaning. After every broadcasted expression in early labs, print the result shape and a few values.

### Vectorization versus Python loops

Vectorization means expressing a computation as operations on whole arrays. The Python interpreter then steps aside while compiled loops walk the numeric buffer.

The lab compares two ways to compute column means of a `(4000, 8)` matrix:

```python
# loop baseline
for j in range(n_features):
    total = 0.0
    for i in range(n_samples):
        total += float(X[i, j])
    means[j] = total / n_samples

# vectorized form
means = X.mean(axis=0)
```

Both should agree numerically. The vectorized form is shorter, closer to the math, and typically much faster. The exact timing depends on the machine; the lesson is the gap, and the habit of reaching for array operations first.

```mermaid
flowchart LR
  math[Math: mean of each column] --> loop[Python nested loops]
  math --> vec["X.mean(axis=0)"]
  loop --> slow[Interpreter overhead per element]
  vec --> fast[Compiled reduction over the buffer]
```

Vectorization is not a ban on every loop. Training still loops over steps or epochs. The inner work of one step — prediction, residual, gradient — should be array-wide.

### Matrix multiplication

For linear models, the central operation is matrix multiplication. If `X` has shape `(n, d)` and `w` has shape `(d,)`, then `X @ w` has shape `(n,)`. Entry `i` is the dot product of row `i` with `w`.

```text
X (3, 2)          w (2,)         X @ w (3,)
[ 1  2 ]          [  0.5 ]       [ 1*0.5 + 2*(-1) ] = [-1.5]
[ 3  4 ]    @     [ -1.0 ]   =   [ 3*0.5 + 4*(-1) ]   [-2.5]
[ 5  6 ]                         [ 5*0.5 + 6*(-1) ]   [-3.5]
```

The inner dimensions must match: `(n, d) @ (d,)` or `(n, d) @ (d, k)`. `X.T @ X` produces the `(d, d)` Gram matrix used by closed-form least squares and by many gradient formulas.

Prefer `@` over `np.dot` in new code when you mean matrix multiplication. `*` is element-wise multiplication and will broadcast; it is the wrong operator for a linear layer.

### Reshape

`reshape` changes how the same elements are grouped. The product of the new shape must equal `size`. One dimension may be `-1`, meaning “infer this length.”

```text
X shape (3, 2)  --reshape(-1)-->  flat shape (6,)
flat            --reshape(3, 2)--> restored shape (3, 2)
```

Reshape is the tool that turns a batch of images into a matrix, or a length-`n` prediction into an `(n, 1)` column for broadcasting. It does not sort, transpose, or invent values. If you need to swap axes, use `.T` or `transpose`.

### Reductions

A reduction collapses one or more axes into a summary statistic. In this chapter the important ones are `sum`, `mean`, `std`, `min`, `max`, and `np.linalg.norm`.

```text
X shape (n, d)

X.sum()         -> scalar, all elements
X.sum(axis=0)   -> shape (d,), one sum per feature
X.sum(axis=1)   -> shape (n,), one sum per sample
X.mean(axis=0)  -> shape (d,), column means used for centering
```

Mean squared error is a reduction: square the residual vector, then take the mean. The gradient of that loss uses a matrix-vector product and then relies on the residual being reduced against every row of `X`. Once you can see MSE as “element-wise error, then reduce,” later loss functions look familiar.

```mermaid
flowchart LR
  yhat[predictions] --> resid[residual = yhat - y]
  y[targets] --> resid
  resid --> sq[square each entry]
  sq --> mean[mean over samples]
  mean --> loss[scalar MSE]
```

## Worked Example: Walking Through the Lab

The lab is split into two files. `data.py` builds the synthetic table. `main.py` runs the concept demos and the regression mini project. Both follow the Chapter 01 import pattern: the repository root is added to `sys.path`, then shared helpers are imported from `code.common`.

### Shared setup

```python
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.ch02_numpy.data import add_bias_column, make_regression_table
from code.common.seed import set_seed
from code.common.viz import plot_contour_path, plot_curve, plot_scatter_with_line
```

`parents[2]` walks from `main.py` to `ch02_numpy`, then `code`, then the repository root. Seeding happens once in `main`, so the synthetic table is reproducible. Plots are written with the shared visualization helpers.

### Synthetic feature matrix

`make_regression_table` draws features uniformly from `[-2, 2]`, then builds targets from a known linear rule:

```text
y = X @ w_true + b_true + noise
```

Default ground truth in the lab:

```text
w_true = [ 1.75, -0.85 ]
b_true = 0.40
n      = 160 samples
d      = 2 features
```

Returned shapes:

```text
X        (160, 2)  float64
y        (160,)    float64
weights  (2,)      float64
bias     Python float
```

```mermaid
flowchart TD
  rng[Seeded RNG] --> X["X ~ Uniform(-2, 2), shape (160, 2)"]
  rng --> noise["noise ~ Normal(0, 0.28), shape (160,)"]
  X --> y["y = X @ w_true + b_true + noise"]
  w[true weights and bias] --> y
  noise --> y
```

`add_bias_column` appends a column of ones. After that, a single matrix-vector product can express both the feature weights and the intercept:

```text
X_aug = [ X | 1 ]     shape (160, 3)
theta = [ w ; b ]     shape (3,)
y_hat = X_aug @ theta
```

```text
row i of X_aug:   [ x_i1,  x_i2,  1 ]
theta:            [ w1,    w2,    b ]
prediction:       w1*x_i1 + w2*x_i2 + b
```

This “design matrix with a ones column” pattern is the NumPy form of a linear layer with bias. Chapter 03 will write the same idea with tensors.

### Demo: array basics

`demo_array_basics` builds a small integer matrix from nested lists, casts it to `float64`, and constructs `zeros`, `ones`, and `linspace` arrays. The printed dtypes show that a list of Python ints becomes `int64`, while `linspace` becomes `float64`.

The division lines are there to make promotion visible:

```text
ints / 2    -> [0.5, 1.0, 1.5]     true division
ints // 2   -> [0, 1, 1]           floor division
floats / 2  -> [0.5, 1.0, 1.5]
```

If a later metric looks strangely quantized, check whether an intermediate array was still integer.

### Demo: indexing, slicing, and masks

`demo_indexing_slicing` builds `np.arange(12).reshape(4, 3)`:

```text
[[ 0,  1,  2],
 [ 3,  4,  5],
 [ 6,  7,  8],
 [ 9, 10, 11]]
```

The printed slices match the diagrams earlier in this chapter. The mask `table[:, 0] >= 6` keeps the last two rows. Then the demo writes `-99` through a column view and shows that `table` itself changed. A later `.copy()` write does not leak back. Run this demo once, then change the slice bounds yourself and predict the printed block before looking at the output.

### Demo: broadcasting

`demo_broadcasting` uses a 4-by-3 matrix whose columns live on very different scales: ones, tens, and hundreds. Column means are a `(3,)` vector. Subtracting that vector from `X` broadcasts across rows and produces a centered matrix whose column means are numerically zero.

A second step reshapes a length-4 scale vector to `(4, 1)` and multiplies. Each row of the centered matrix is scaled by its own factor. If you delete the `.reshape(4, 1)` and re-run, NumPy will refuse the multiply or, in other shape pairings, broadcast along the wrong axis. That failure is useful. Read the error, then restore the column shape.

### Demo: vectorization versus loops

`column_means_loop` is intentionally plain. It exists so you can read the algorithm without array sugar. `demo_vectorization_vs_loop` times that function against `X.mean(axis=0)` on a `(4000, 8)` normal matrix and prints the maximum absolute difference, which should be zero or a tiny floating-point residue.

Do not treat the printed milliseconds as a benchmark of your laptop. Treat them as evidence that the interpreter-level double loop is the expensive way to say “mean of each column.”

### Demo: matmul, reshape, reductions

`demo_matmul_reshape_reductions` multiplies a `(3, 2)` matrix by a length-2 weight vector and prints `X @ w` together with `X.T @ X`. It then flattens and restores the matrix, and finally reduces a residual vector with `sum`, `mean`, and an L2 norm written as `sqrt(sum(squares))`.

These four operations — matmul, transpose-matmul, reshape, reduce — are the entire computational core of the mini project. The regression section only adds a loop over gradient-descent steps around them.

### Mini project: vectorized linear regression

The regression routine standardizes features, fits coefficients by gradient descent, maps the coefficients back to the original scale, and compares the result with `np.linalg.lstsq`.

```mermaid
flowchart TD
  table[make_regression_table] --> shapes[Print X, y, X_aug shapes]
  shapes --> std[Standardize columns of X]
  std --> aug[Append bias column]
  aug --> init[theta = zeros]
  init --> pred["y_hat = X_std_aug @ theta"]
  pred --> loss[MSE]
  loss --> grad["grad = (2/n) X^T residual"]
  grad --> update[theta = theta - lr * grad]
  update --> pred
  update --> recover[Map weights back to original scale]
  recover --> check[Compare with lstsq]
  check --> figs[Save three plots]
```

#### Why standardize

Raw features in the lab already share a similar range, but standardization is still shown because it is the habit you want before gradient descent. For each column:

```text
X_std[:, j] = (X[:, j] - mean_j) / std_j
```

Broadcasting makes that a one-line expression: `feature_mean` and `feature_std` have shape `(2,)`, and they align with the columns of `X`. After standardization, each column has mean near 0 and standard deviation near 1. The printed values in the lab output are the check.

Standardization changes the meaning of the learned weights. Gradient descent therefore runs in standardized coordinates. After training, the lab converts back:

```text
w_orig_j = theta_std_j / std_j
b_orig   = theta_std_bias - sum_j theta_std_j * mean_j / std_j
```

That inverse map is ordinary algebra: the standardized model is still linear in the original features.

#### Prediction, loss, and gradient

The three numeric kernels are deliberately tiny:

```python
def predict(X_aug, theta):
    return X_aug @ theta

def mse_loss(y_hat, y):
    residual = y_hat - y
    return float(np.mean(residual ** 2))

def mse_grad(X_aug, y_hat, y):
    n_samples = y.shape[0]
    residual = y_hat - y
    return (2.0 / n_samples) * (X_aug.T @ residual)
```

Shape check for one step, using the standardized design matrix:

```text
X_std_aug     (160, 3)
theta         (3,)
y_hat         (160,)
residual      (160,)
X_std_aug.T   (3, 160)
grad          (3,)
```

```text
          X_aug (n, 3)                 theta (3,)
        +------------------+           +----+
sample0 | x1   x2   1      |           | w1 |
sample1 | ...              |     @     | w2 |   =   y_hat (n,)
  ...   |                  |           | b  |
        +------------------+           +----+
```

The factor `2/n` comes from differentiating mean squared error. You do not need to re-derive it to run the lab, but you should notice that the gradient has the same shape as `theta`. An update that changes shape is a bug.

#### Gradient descent loop

`fit_linear_gd` starts at `theta = 0`, records MSE, and applies

```text
theta <- theta - learning_rate * grad
```

for 80 steps with learning rate `0.15`. The console prints step 1, then every 20th step, then the last step. A typical run drops from an initial MSE near `5.4` to a final MSE near `0.068`, which is close to the variance of the injected noise. The recovered original-scale weights land near `[1.75, -0.85]` and the bias near `0.40`. They will not match exactly, because the targets contain noise and the sample is finite.

The least-squares check solves the same linear problem without gradient descent. After a successful run, `max |GD - lstsq|` is near `1e-12`. That agreement is the strongest evidence that the manual gradient and the scale conversion are correct.

#### Plots

Three figures are written with shared helpers:

| File | What it shows |
|------|----------------|
| `regression_loss.png` | MSE versus gradient-descent step |
| `pred_vs_actual.png` | predicted targets against true targets, with the identity line |
| `weight_path.png` | trajectory of the two standardized feature weights |

The loss curve should fall quickly and then flatten. The predicted-versus-actual scatter should hug the diagonal. The weight path should leave the origin and settle near the standardized coefficients, roughly `[2.07, -0.95]` on a seeded run. If the loss rises, the learning rate is too large. If the scatter is a cloud with no diagonal trend, the design matrix or the target alignment is wrong.

```text
loss
  | *
  |  *
  |    *
  |      **
  |        ****
  |            ********
  +---------------------- step
```

## Common Mistakes

### Confusing `(n,)`, `(n, 1)`, and `(1, n)`

A prediction vector of shape `(n,)` and a target vector of shape `(n, 1)` can broadcast into an `(n, n)` residual matrix. The subsequent `mean` still returns a number, so the bug can hide until the learned weights look nonsense. Print shapes of `y_hat` and `y` before subtracting.

### Using `*` when you meant `@`

`X * w` tries to broadcast `w` across rows and multiplies element-wise. For a length-`d` weight vector and an `(n, d)` matrix this may even run, producing an `(n, d)` array of scaled features. Linear models need matrix multiplication, which returns `(n,)` predictions.

### Reducing the wrong axis

`X.mean(axis=1)` averages across features and returns one value per sample. Feature standardization needs `axis=0`. If standardized “columns” still have different scales, check the axis.

### Writing through a view

A slice such as `X_train = X[:100]` may be a view. Shuffling or scaling `X_train` in place can mutate `X`. Copy when a subset must become an independent table.

### Integer features or labels in a float pipeline

Casting after a truncating operation is too late. Convert to floating point before division, standardization, or gradient updates.

### Broadcasting a length-`n` vector as if it were a column

Row-wise scaling needs shape `(n, 1)`. A bare `(n,)` vector aligns with the last axis, which is the feature axis of an `(n, d)` matrix when `d == n`, and fails otherwise. The failure is lucky; the silent success when `n == d` is worse.

### Forgetting the bias column or the bias term

If you fit `X @ w` with no intercept, the model must pass through the origin in feature space. The lab’s true bias is `0.40`, so a no-bias fit leaves a systematic residual. Either append ones or keep an explicit bias parameter.

### Comparing standardized weights with original-scale truth

After standardization, the learned feature weights are not supposed to equal `[1.75, -0.85]`. Convert back to the original scale before comparing with the data-generating coefficients or with `lstsq` on the raw design matrix.

### Trusting a falling loss without a shape audit

A bug can still reduce some scalar. The lab prints shapes at each stage so that a falling MSE is interpreted together with `X_aug.shape`, `theta.shape`, and `y_hat.shape`.

## Exercises

1. **Metadata drill.** Create a `(5, 4)` array of `float32` zeros. Print `shape`, `ndim`, `dtype`, and `size`. Cast it to `int64` and explain what happens to any non-zero fractional values you write before the cast.

2. **Slice prediction.** Without running code, write down the shape and contents of `table[::2, 1:]` for the lab’s 4-by-3 `arange` table. Then verify.

3. **Masking.** From the synthetic regression table, keep only rows whose first feature is positive. Report how many rows remain and the mean target on that subset.

4. **Broadcast repair.** Take a length-160 vector of per-sample weights and multiply it onto `X` so that each row is scaled. Show the failing shape and the repaired shape.

5. **Loop versus vector.** Rewrite `column_means_loop` so that it also returns column standard deviations, still with loops. Then write the vectorized equivalent with `axis=0` and compare.

6. **No standardization.** Run gradient descent on the raw `X_aug` matrix with a smaller learning rate. Record how many steps you need to approach the `lstsq` solution, and explain the change.

7. **Bias ablation.** Remove the ones column and refit. Compare final MSE with the biased model. Relate the gap to the true intercept `0.40`.

8. **Residual inspection.** After fitting, compute the residual vector and print its mean, standard deviation, and the five rows with the largest absolute residual. Confirm that the residual mean is near zero for a model with intercept.

9. **Manual Gram solve.** Using only `@`, `.T`, and `np.linalg.solve`, compute `theta = solve(X_aug.T @ X_aug, X_aug.T @ y)`. Compare with `lstsq`. This is the normal-equation form of the same linear fit.

10. **Shape journal.** For every array in `run_linear_regression`, write a one-line journal entry: name, shape, and meaning. Keep that journal; Chapter 03 will reuse the same names with tensors.

## Summary

NumPy arrays are typed rectangular buffers. Most mistakes in early machine-learning code are layout mistakes: the wrong `dtype`, a missing axis, a view that aliased the dataset, or a broadcast that succeeded for the wrong reason. The constructive habits are equally concrete. Print metadata. Align shapes from the right. Prefer vectorized operations for inner numeric work. Use `@` for linear maps. Reduce along the axis that matches the question you are asking.

The mini project assembled those habits into a complete fit. A synthetic feature matrix, a bias column, standardized inputs, matrix-vector prediction, MSE, and a gradient written as `(2/n) X.T @ residual` were enough to recover the data-generating weights. Least squares agreed with gradient descent, which is the numeric check that the manual algebra is consistent.

You now have a working CPU array language for tables and linear models. The next chapter keeps the same shapes and the same regression story, and changes the container.

## Preview of Chapter 03: PyTorch Tensors

Chapter 03 introduces `torch.Tensor`. A tensor looks like an ndarray: it has `shape`, `dtype`, indexing, broadcasting, matrix multiplication, and reductions. Two capabilities are new and central.

First, tensors can live on a CPU or on an accelerator device. The numeric result of `X @ w` should match NumPy when both run on CPU with the same dtype, but the device becomes part of the metadata you must print.

Second, tensors can record operations for automatic differentiation. In this chapter you wrote `mse_grad` by hand. In Chapter 03 you will compute the same gradient by calling backward on a scalar loss, then compare the autograd result with the NumPy formula you already trust.

```mermaid
flowchart LR
  np[NumPy lab: manual grad] --> check[Same shapes and MSE]
  torch[Tensor lab: autograd] --> check
  check --> train[Later chapters: full training loops]
```

Keep the Chapter 02 lab nearby when you start Chapter 03. If a tensor expression is confusing, rewrite it with ndarrays first, print the shapes, and only then move the expression back to PyTorch. The array thinking from this chapter is the debugging language for everything that follows.
