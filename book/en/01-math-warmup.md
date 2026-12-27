# Chapter 01 — Math Warm-up for Machine Learning

> Companion code: `code/ch01_math_warmup/main.py`  
> Run from the repository root: `python -m code.ch01_math_warmup.main`

This chapter rebuilds the small set of mathematical ideas that every later training loop depends on. You already know Python: variables, lists, functions, and loops. That is enough. Vectors will be ordered lists of numbers, matrices will be tables, derivatives will be slopes, and gradient descent will be a loop that nudges parameters downhill. Probability appears as the story behind why a loss is a sensible number to minimize.

The companion lab uses NumPy so the arithmetic stays visible, and it leaves PyTorch for later chapters. Chapter 02 makes NumPy itself the subject. Chapter 03 replaces those arrays with PyTorch tensors and lets automatic differentiation compute the same gradients you will derive by hand here.

## Learning Objectives

By the end of this chapter you should be able to:

- Represent a data example as a vector and a dataset as a matrix.
- Compute a dot product, a vector length, and a small matrix product by hand.
- Explain a derivative as a local slope and a partial derivative as a slope along one coordinate.
- Apply the chain rule to a two-step scalar computation and to a simple loss.
- Run one step of gradient descent on paper and predict how the learning rate changes the path.
- Interpret mean squared error as an average of squared residuals, and connect that average to a Gaussian noise story.
- Read `code/ch01_math_warmup/main.py` and match each function to the math it implements.
- Spot the common shape, sign, and learning-rate mistakes that later appear as NaNs or stalled training.

```mermaid
flowchart TD
  python[Python lists and loops] --> vectors[Vectors and matrices]
  vectors --> dots[Dot products and matmul]
  dots --> models[Linear models]
  models --> loss[Loss as a number]
  loss --> deriv[Derivatives and partials]
  deriv --> chain[Chain rule]
  chain --> gd[Gradient descent]
  gd --> lab[Chapter 01 lab]
  lab --> numpy[Chapter 02 NumPy]
```

## Motivation

A neural network is a stack of arithmetic. Inputs arrive as numbers. Weights mix those numbers. A loss compares the mixed result with a target. Training asks: if I nudge this weight a little, does the loss go up or down, and by how much?

That question is calculus. The objects being nudged are vectors and matrices. The comparison with the target is a loss, often justified with a probability story. The loop that applies the nudges is gradient descent.

You can postpone some of this and still call a library. The cost shows up later. A shape error in a matrix product becomes a cryptic traceback. A learning rate that is too large looks like a mysterious explosion. A loss that refuses to fall looks like a broken model when the gradient simply has the wrong sign. This chapter is the translation layer between the Python you already write and the training loops you will write.

Consider a tiny prediction problem. A shop records hours of advertising `x` and daily sales `y`. A linear model says `ŷ = w * x + b`. Here `w` is the slope and `b` is the intercept. If the true relationship is close to `y = 2.5 x - 1`, a good learner should recover numbers near those values. The lab does exactly that with synthetic points. Before any code runs, you need to know what `w` and `b` are, how a residual `ŷ - y` is formed, how the average of squared residuals becomes a loss, and how the slope of that loss tells you which way to move `w` and `b`.

```text
advertising x ----+
                  |     linear mix      prediction ŷ
weights w, b -----+---->  w*x + b  ---->     |
                                             |  compare
observed y  ---------------------------------+----> loss L
                                                     |
                                                     v
                                              gradient of L
                                                     |
                                                     v
                                              update w and b
```

The rest of the chapter fills each box with a definition, a picture, and a numeric example you can check with a calculator.

## Vectors

A **vector** is an ordered list of numbers. In Python you already write such a list: `house = [120.0, 3.0, 8.0]` for area, rooms, and age. In machine learning the same object is a feature vector. Order matters. The first slot is area, the second is rooms, the third is age. Swapping two slots changes the meaning of every later weight that multiplies them.

We write a column vector as a vertical stack, and a row vector as a horizontal list. For hand work the distinction is mostly about which way a matrix multiplies. For now, treat a vector of length `n` as `n` aligned numbers.

```text
column vector x                 row vector x^T

    [ 120 ]                       [ 120  3  8 ]
    [   3 ]
    [   8 ]
```

### Addition and scaling

Two vectors of the same length add slot by slot. A scalar multiplies every slot. Let `a = [1, 2, -1]` and `b = [3, 0, 4]`. Then

```text
a + b = [1+3, 2+0, -1+4] = [4, 2, 3]
2 a   = [2, 4, -2]
a - b = [1-3, 2-0, -1-4] = [-2, 2, -5]
```

Python loops make the same operations obvious:

```python
add = [ai + bi for ai, bi in zip(a, b)]
scaled = [2 * ai for ai in a]
```

Later, NumPy and PyTorch perform these loops in compiled code. The meaning stays slot-wise.

### Dot product

The **dot product** of two vectors of equal length multiplies matching slots and sums the products: `a · b = a1*b1 + a2*b2 + ... + an*bn`. With the same `a` and `b`:

```text
a · b = (1)(3) + (2)(0) + (-1)(4) = 3 + 0 - 4 = -1
```

A linear model is a dot product plus a bias. If a house vector is `x = [area, rooms, age]` and the weight vector is `w = [w_area, w_rooms, w_age]`, the prediction is `ŷ = w · x + b`. The dot product is the mixing step. Each weight says how strongly one feature contributes.

```mermaid
flowchart LR
  x1[x1 area] --> m1[times w1]
  x2[x2 rooms] --> m2[times w2]
  x3[x3 age] --> m3[times w3]
  m1 --> s[sum]
  m2 --> s
  m3 --> s
  s --> plus[plus bias b]
  plus --> yhat[prediction]
```

### Length and direction

The Euclidean length of a vector is `||a|| = sqrt(a · a)`. For `a = [1, 2, -1]`:

```text
a · a = 1 + 4 + 1 = 6
||a|| = sqrt(6) ≈ 2.449
```

Length appears later when we talk about the size of a gradient. A long gradient means the loss is changing quickly at the current point. Gradient descent uses that size, scaled by a learning rate, as the step length. Two vectors point in similar directions when their dot product is large relative to their lengths. You do not need the full cosine formula yet. Remember the operational fact: the gradient of a loss is a vector that points toward the steepest increase. Descent walks the opposite way.

### A dataset as a stack of vectors

If you have 80 houses, you have 80 feature vectors. Stacking them produces a matrix. For the Chapter 01 lab, the linear-fit example is simpler: each example is a single number `x`, so the feature “vector” has length 1, and the dataset is a 1-D array of 80 values.

```text
one example:     x_i
one prediction:  ŷ_i = w * x_i + b
a batch:         x = [x_0, x_1, ..., x_79]
predictions:     ŷ = w * x + b     (the same w, b applied to every x_i)
```

Broadcasting that scalar `w` across the array is a NumPy convenience. The math is still “multiply each `x_i` by `w` and add `b`.”

## Matrices and Matrix Multiplication

A **matrix** is a rectangular table of numbers. Rows often index examples. Columns often index features.

```text
X  (3 examples, 2 features)

        area   rooms
ex 0  [  50      1  ]
ex 1  [  80      2  ]
ex 2  [ 120      3  ]
```

The shape is written `(rows, columns)`, here `(3, 2)`. Shape is the first thing to print when a training script fails. Most beginner bugs are shape bugs.

### Matrix times vector

Multiplying a matrix by a vector is a stack of dot products. Each row of the matrix dots with the vector and produces one output number. Let

```text
A = [ 1  2 ]        v = [ 4 ]
    [ 0  3 ]            [ 5 ]
    [-1  1 ]
```

Then

```text
row0 · v = 1*4 + 2*5 = 14
row1 · v = 0*4 + 3*5 = 15
row2 · v = -1*4 + 1*5 = 1
A v = [14, 15, 1]^T
```

If `A` holds three examples and `v` holds two weights, `A v` holds three predictions before bias. That is a batch linear layer with no bias term.

```mermaid
flowchart TD
  A[matrix A: 3 by 2] --> r0[row 0 dot v]
  A --> r1[row 1 dot v]
  A --> r2[row 2 dot v]
  v[vector v: length 2] --> r0
  v --> r1
  v --> r2
  r0 --> o0[output 0]
  r1 --> o1[output 1]
  r2 --> o2[output 2]
```

### Matrix times matrix

Matrix multiplication `C = A B` requires the inner dimensions to match. If `A` is `(m, k)` and `B` is `(k, n)`, then `C` is `(m, n)`. Entry `C[i, j]` is the dot product of row `i` of `A` with column `j` of `B`.

```text
A = [ 1  2 ]        B = [ 0  1 ]
    [ 3  4 ]            [ 2  3 ]

C00 = 1*0 + 2*2 = 4     C01 = 1*1 + 2*3 = 7
C10 = 3*0 + 4*2 = 8     C11 = 3*1 + 4*3 = 15
C = [ 4   7 ]
    [ 8  15 ]
```

ASCII layout of the same product, with the inner index running across a row of `A` and down a column of `B`:

```text
          B columns
          [ 0 ] [ 1 ]
          [ 2 ] [ 3 ]

A row0 [1 2]  ->  1*0+2*2=4    1*1+2*3=7
A row1 [3 4]  ->  3*0+4*2=8    3*1+4*3=15
```

Order matters. `B A` is a different matrix:

```text
B A = [ 0  1 ] [ 1  2 ] = [  3   4 ]
      [ 2  3 ] [ 3  4 ]   [ 11  16 ]
```

In code, `A @ B` and `B @ A` are both legal for square matrices and usually give different answers. A linear layer written as `X @ W` assumes `X` is `(batch, in_features)` and `W` is `(in_features, out_features)`. Swapping them fails the inner-dimension check, or silently computes the wrong mix if the numbers happen to be square.

### Why matmul is the workhorse

A dense neural-network layer is a matrix product plus a bias, then usually a nonlinearity: `H = X W + b`, then `Z = activation(H)`. Even the Chapter 01 line fit is a degenerate matmul: a column of `x` values times a 1-by-1 weight. Later chapters grow the width of `W`. The arithmetic stays the same: rows of examples, columns of weights, one output row per example.

```text
X (batch, in)     W (in, out)      b (out,)        H (batch, out)

[ x00 x01 ]       [ w00 w01 ]      [ b0 b1 ]       [ h00 h01 ]
[ x10 x11 ]   @   [ w10 w11 ]  +   broadcast  =    [ h10 h11 ]
[ x20 x21 ]                                        [ h20 h21 ]
```

Keep this picture. Chapter 07 builds a regression network that is almost exactly this diagram.

The identity matrix `I` leaves a vector unchanged: `I v = v`. The transpose `A^T` swaps rows and columns. If `A` is `(3, 2)`, then `A^T` is `(2, 3)`. Transposes appear in gradient formulas because the chain rule has to send error signals back through the same mixing, only reversed. You do not need a catalog of matrix identities for this book. You do need to check shapes before you multiply, and to know that a batch of predictions is a matrix-vector or matrix-matrix product.

## Derivatives and Partial Derivatives

A **derivative** measures how a function’s output changes when its input changes by a tiny amount. For a function of one variable, `f(x)`, the derivative `f'(x)` is the slope of the tangent line at `x`.

```text
          f(x)
            ^
            |                 /
            |               /
            |             •  <- point (x, f(x))
            |           /|
            |         /  |  rise
            |       /    |
            |     /______| run
            +-------------------> x
                 tangent slope = f'(x)
```

If `f'(x)` is positive, a small increase in `x` increases `f`. If it is negative, a small increase in `x` decreases `f`. If it is zero, the tangent is flat: a candidate minimum, maximum, or plateau.

### A numeric slope from first principles

The definition used in calculus is a limit. For computation, a small finite difference is enough to build intuition: `f'(x) ≈ [f(x + h) - f(x)] / h` for a small `h`. Let `f(x) = x^2` and `x = 3`. Take `h = 0.001`:

```text
f(3)     = 9
f(3.001) = 9.006001
slope    ≈ (9.006001 - 9) / 0.001 = 6.001
```

The exact derivative of `x^2` is `2x`, so `f'(3) = 6`. The finite difference landed nearby. PyTorch autograd does not use this finite-difference trick for training; it uses the chain rule. Finite differences remain a useful check when you write a gradient by hand, which is exactly what the lab does.

### Rules you will actually use

```text
constant:          d/dx [c]     = 0
power:             d/dx [x^n]   = n x^(n-1)
sum:               d/dx [f+g]   = f' + g'
product:           d/dx [f g]   = f' g + f g'
scale:             d/dx [c f]   = c f'
square:            d/dx [x^2]   = 2x
```

Let `f(x) = (x - 1)^2`. Expand: `f(x) = x^2 - 2x + 1`, so `f'(x) = 2x - 2 = 2(x - 1)`. At `x = -2`, `f'(-2) = 2(-2 - 1) = -6`. The lab’s bowl loss uses this same derivative on its first coordinate.

### Partial derivatives

A loss in machine learning almost never depends on a single number. It depends on many parameters. A **partial derivative** asks for the slope along one parameter while the others stay fixed. Let

```text
f(w0, w1) = (w0 - 1)^2 + 2 (w1 + 0.5)^2
```

This is the bowl loss in the lab. Treat `w1` as a constant when you differentiate with respect to `w0`: `∂f/∂w0 = 2 (w0 - 1)`. Treat `w0` as a constant when you differentiate with respect to `w1`: `∂f/∂w1 = 4 (w1 + 0.5)`. The factor `4` appears because the second term has a coefficient `2` in front of a square, and the square contributes another factor `2`.

At the lab’s starting point `w = [-2, 2]`:

```text
∂f/∂w0 = 2 (-2 - 1) = -6
∂f/∂w1 = 4 (2 + 0.5) = 10
∇f(w)  = [-6, 10]
```

The **gradient** is that vector of all partial derivatives.

```text
start w = (-2, 2)
gradient = (-6, 10)

meaning:
  increasing w0 would decrease the loss  (partial is negative)
  increasing w1 would increase the loss  (partial is positive)

descent therefore:
  increases w0
  decreases w1
```

On a contour map of the loss, the gradient is perpendicular to the contour and points uphill. Contours are curves of equal loss. Walking along a contour keeps the loss unchanged. Walking along the gradient changes the loss as quickly as possible.

```text
loss contours of the bowl, minimum near (1, -0.5)

        w1
         ^
     2   |  .  .  .  .  .  .
         | .              .
     0   | .      * min    .     * = (1, -0.5)
         | .              .
    -1   |  .  .  .  .  .  .
         +-------------------> w0
              -2    0    1    2
```

The lab starts at `(-2, 2)`, which sits on a high contour, and walks toward `(1, -0.5)`. If a model has a million weights, the gradient is a million-long vector. Each entry is still a partial derivative: how does the loss change if I nudge this one weight and freeze the rest? Training computes them with the chain rule, then subtracts a small multiple of the whole vector from the weights.

## The Chain Rule

Models are compositions. A prediction depends on weights. A loss depends on the prediction. The **chain rule** says that the derivative of a composition is the product of the local derivatives. For scalars: if `y = f(u)` and `u = g(x)`, then `dy/dx = (dy/du) * (du/dx)`.

```mermaid
flowchart LR
  x[x] --> g[u = g of x]
  g --> f[y = f of u]
  f --> y[y]
  y -.->|dy/du| f
  f -.->|du/dx| g
  g -.->|product dy/dx| x
```

The solid arrows are the forward computation. The dashed arrows are the backward derivatives. Training always has this two-pass shape: compute the value, then send sensitivities backward.

### Lab scalar demo, worked by hand

The function `chain_rule_demo` in `code/ch01_math_warmup/main.py` uses `u = 3x + 1` and `y = u^2`, evaluated at `x = 2`.

```text
forward:   x = 2,  u = 3*2 + 1 = 7,  y = 7^2 = 49
locals:    dy/du = 2u = 14,  du/dx = 3
chain:     dy/dx = 14 * 3 = 42
expand:    y = (3x + 1)^2 = 9x^2 + 6x + 1
           dy/dx = 18x + 6;  at x = 2:  36 + 6 = 42
finite h:  y(2.001) = 7.003^2 = 49.042009
           (49.042009 - 49) / 0.001 = 42.009
```

The three methods agree. That is the standard you should demand of any gradient you write: analytic formula, expanded formula, and a small finite difference should match within rounding.

### Chain rule through a squared residual

A single-example squared error for the line model is `ŷ = w x + b`, `r = ŷ - y`, `L = r^2`. Take `x = 2`, `y = 4`, `w = 0.5`, `b = 0`:

```text
ŷ = 1,   r = -3,   L = 9
dL/dr = 2r = -6,   dr/dŷ = 1,   dŷ/dw = 2,   dŷ/db = 1
dL/dw = (-6) * 1 * 2 = -12
dL/db = (-6) * 1 * 1 = -6
```

```mermaid
flowchart TD
  w[w] --> yhat[ŷ = w x + b]
  b[b] --> yhat
  x[x] --> yhat
  yhat --> r[r = ŷ - y]
  y[y] --> r
  r --> L[L = r squared]
  L -.->|dL/dr = 2r| r
  r -.->|dr/dŷ = 1| yhat
  yhat -.->|dŷ/dw = x| w
  yhat -.->|dŷ/db = 1| b
```

The negative `dL/dw` says that increasing `w` would decrease the loss at this point. The prediction `1` is below the target `4`, and `x` is positive, so raising `w` lifts the prediction toward the target.

### Mean squared error uses the same chain, averaged

The lab’s `linear_mse` averages squared residuals over `n` examples: `L = (1/n) * sum_i (w x_i + b - y_i)^2`. Differentiating through the average multiplies by `1/n`. Differentiating each square multiplies by `2` times the residual. Differentiating the residual with respect to `w` multiplies by `x_i`. Collecting terms:

```text
dL/dw = (2/n) * sum_i residual_i * x_i
dL/db = (2/n) * sum_i residual_i
```

That is exactly `linear_grads` in the lab: `dw = (2/n) * np.dot(residual, x)` and `db = (2/n) * np.sum(residual)`. The `np.dot(residual, x)` is the sum of `residual_i * x_i`. The vectorized line is the chain rule written as a loop that NumPy unrolls.

A deep network is a long chain: input, layer 1, layer 2, and so on, then the loss. Backpropagation is the chain rule applied from the loss back to the first layer, reusing intermediate values computed on the forward pass. You will meet that machinery in Chapter 03 as PyTorch autograd. The scalar demo in this chapter is the same idea with two links, while a deep net may have twenty.

## Gradient Descent

**Gradient descent** updates parameters by stepping opposite the gradient: `w <- w - learning_rate * ∇L(w)`. The learning rate is a positive scalar. It converts “how steep” into “how far to walk.”

```mermaid
flowchart TD
  init[choose starting parameters] --> eval[compute loss and gradient]
  eval --> step[subtract learning_rate times gradient]
  step --> check{enough steps or loss small?}
  check -->|no| eval
  check -->|yes| done[report parameters]
```

This loop is the skeleton of every optimizer in later chapters. Adam and friends change how the step is scaled. They still walk against a gradient.

### One-dimensional picture

Let `L(w) = (w - 1)^2`. Then `L'(w) = 2(w - 1)`. Start at `w = -2` with learning rate `0.1`:

```text
step 0:  w = -2,   L = 9,   L' = -6
         w <- -2 - 0.1*(-6) = -1.4
step 1:  w = -1.4, L = 5.76, L' = -4.8
         w <- -1.4 - 0.1*(-4.8) = -0.92
```

Each step moves toward `w = 1`, where the slope is zero and the loss is zero. The steps shrink as the slope shrinks. Near the bottom the ground is flatter.

```text
L
^
| *
|  *
|    *
|      *  *
|          *   *
|              *  *  *
|                    * * *  min at w=1
+---------------------------------> w
  -2  -1.4 -0.92              1
```

### The lab bowl, first two steps by hand

The lab minimizes `L(w0, w1) = (w0 - 1)^2 + 2 (w1 + 0.5)^2` with start `w = [-2, 2]` and learning rate `0.15`. Start loss and gradient:

```text
L = (-2-1)^2 + 2(2+0.5)^2 = 9 + 12.5 = 21.5
∇L = [-6, 10]
w  <- [-2, 2] - 0.15 * [-6, 10] = [-1.1, 0.5]
L  = (-1.1-1)^2 + 2(0.5+0.5)^2 = 4.41 + 2 = 6.41
```

Second gradient at `[-1.1, 0.5]` is `[-4.2, 4]`. Second update:

```text
w <- [-1.1, 0.5] - 0.15 * [-4.2, 4] = [-0.47, -0.1]
L = (-0.47-1)^2 + 2(-0.1+0.5)^2 = 2.1609 + 0.32 = 2.4809
```

These three losses — `21.5`, `6.41`, `2.4809` — are the first three values the lab records. After 35 steps the same loop reaches approximately `w = [0.99999, -0.5]` with a loss near `1.3e-10`. The minimum of this bowl is exactly `(1, -0.5)`, where both partials vanish.

```mermaid
flowchart LR
  s0["start (-2, 2) L=21.5"] --> s1["(-1.1, 0.5) L=6.41"]
  s1 --> s2["(-0.47, -0.1) L=2.48"]
  s2 --> sN["... 35 steps ..."]
  sN --> sE["near (1, -0.5) L≈0"]
```

### Learning rate

```text
too small:   each step is timid; loss falls, but slowly
workable:    loss falls smoothly toward a minimum
too large:   steps overshoot; loss may oscillate or grow
```

```text
loss
 ^
 |  *                         too large: bounce
 |    *     *     *
 |      * *   * *
 |        min
 |
 |  *                         workable: settle
 |   **
 |     ***
 |        ****
 |            ***** min
 |
 |  *                         too small: crawl
 |  **
 |   **
 |    **
 |     **
 |      **  ... still far from min
 +----------------------------> step
```

On the bowl, the second coordinate has a steeper curvature because of the factor `2` in the loss. A learning rate that is safe for `w0` can still be aggressive for `w1`. The lab’s `0.15` is comfortable for this particular bowl. If you change the bowl’s coefficients, you may need a different rate. Chapter 06 returns to this theme with real optimizers.

The lab’s linear fit uses **batch** gradient descent: every step looks at all 80 points, computes one average gradient, and updates once. **Stochastic** gradient descent would update after each single point. **Mini-batch** descent updates after a small group. All three use the same formula. They differ in how many residuals enter the average. For 80 synthetic points, batch descent is stable and easy to plot. For millions of images, mini-batches are the practical default.

The lab stops after a fixed number of steps: 35 for the bowl, 120 for the line. Other stopping rules watch the loss change or the gradient length. For this chapter, a fixed step count keeps the plots comparable when you change the learning rate.

## Probability Intuition for Losses

A loss is a number that is small when predictions match targets. Probability explains why certain formulas are reasonable choices, and why averaging is the right way to combine many examples.

### Residuals as noise

Suppose the true line is `y = 2.5 x - 1`, and each observation is that value plus a small unpredictable error: `y_i = 2.5 x_i - 1 + ε_i`. The lab draws each `ε_i` from a normal distribution with mean `0` and standard deviation `0.35`. Most errors are modest. Large errors are rare.

```text
typical residual histogram for Gaussian noise

count
  ^
  |        ██
  |      ██████
  |    ██████████
  |  ██████████████
  |██████████████████
  +-------------------> residual
       -1  0  +1
```

If the noise is Gaussian and independent across examples, the parameters that make the observed data most probable are the parameters that minimize the sum of squared residuals. That statement is the maximum-likelihood story behind mean squared error. You do not need the full derivation to use the result. You need the intuition: squared error treats large misses as especially costly, which matches a world where huge Gaussian noise is rare and therefore surprising.

### Mean squared error

`MSE = (1/n) * sum_i (ŷ_i - y_i)^2`. Worked example with three points. Let `ŷ = [2.0, 0.0, 3.0]` and `y = [2.5, -0.5, 2.0]`. Residuals are `[-0.5, 0.5, 1.0]`. Squared residuals are `[0.25, 0.25, 1.00]`. Then `MSE = (0.25 + 0.25 + 1.00) / 3 = 0.50`.

The third point contributes four times as much as each of the first two, because its residual is twice as large and the square turns `2` into `4`. Squared loss is sensitive to outliers. That sensitivity is useful when large errors are truly bad, and awkward when a few labels are simply wrong. Later chapters on metrics and error analysis return to that trade-off.

The sum of squared residuals grows if you collect more data, even when the model is equally good. Dividing by `n` reports an average miss. Average losses from datasets of different sizes become comparable. Gradients also stay on a similar scale, which makes a single learning rate more reusable. The lab’s factor `2/n` in the gradient comes from two places: the `2` from differentiating a square, and the `1/n` from the mean. Some textbooks drop the `2` and absorb it into the learning rate. The lab keeps the `2` so the printed gradient matches the calculus exactly.

This chapter’s lab is regression, so MSE is the star. Classification uses a different probability story. A model emits scores that become probabilities, often through a softmax. The loss then asks how surprised the model was by the true class. That surprise is cross-entropy. Chapter 06 treats those losses in detail. The shared idea is already here: a loss is a scalar summary of mismatch, and training reduces that scalar.

When people say “the expected loss,” they mean the average loss you would see if you could draw unlimited fresh examples from the same process. A finite dataset gives a sample average. Gradient descent on that sample average is an attempt to reduce the long-run average. More data usually makes the sample average a better stand-in. That is one reason Chapter 04 spends time on data preparation: a biased sample produces a biased average, and the optimizer will faithfully minimize the wrong number.

```mermaid
flowchart TD
  process[data-generating process] --> sample[finite dataset]
  sample --> mse[sample MSE]
  mse --> gd[gradient descent]
  gd --> params[fitted w and b]
  process -.->|true average loss| hope[hope: sample fit generalizes]
  params --> hope
```

## Worked Walkthrough of the Lab Code

Open `code/ch01_math_warmup/main.py`. The file is a single script with small functions. This section walks the file in execution order and ties each block to the math above.

The script adds the repository root to `sys.path`, then imports `set_seed` and three plotting helpers. `main` calls `set_seed(42)` so the synthetic noise is identical on every run. Figures land in `code/ch01_math_warmup/outputs/`. From the repository root, run `python -m code.ch01_math_warmup.main`. CPU is enough. The lab writes four PNG files and prints numeric summaries.

```mermaid
flowchart TD
  seed[set_seed 42] --> chain[chain_rule_demo]
  chain --> bowl[run_bowl_descent]
  bowl --> plots1[bowl loss curve and contour path]
  plots1 --> data[make_synthetic_line]
  data --> fit[fit_line_gd]
  fit --> plots2[scatter fit and MSE curve]
  plots2 --> done[print Done]
```

### Chain-rule demo

`chain_rule_demo` sets `x = 2.0`, computes `u = 3x + 1` and `y = u^2`, then multiplies `dy/du = 2u` by `du/dx = 3`. This is the hand calculation from the chain-rule section. Expected printout:

```text
--- Chain-rule scalar demo ---
x=2.0, u=3x+1=7.0, y=u^2=49.0
dy/du=14.0, du/dx=3.0, dy/dx=42.0
```

If your printout differs, you are not running this file, or a local edit changed the constants.

### Bowl loss, gradient, and descent

`bowl_loss` implements `L(w) = (w0 - 1)^2 + 2 (w1 + 0.5)^2`. `bowl_grad` returns `[2 (w0 - 1), 4 (w1 + 0.5)]`. Index `0` is `w0`. Index `1` is `w1`. There is no autograd here. If you change `bowl_loss` and forget to change `bowl_grad`, descent will walk in the wrong direction. That is a useful failure to try once, on purpose, after you have a correct baseline.

`run_bowl_descent` copies the start vector, records the path and losses, then repeats `w = w - learning_rate * bowl_grad(w)`. `main` overrides the defaults: start `[-2, 2]`, learning rate `0.15`, `35` steps. The `.copy()` calls matter. Without them, `path` would store aliases of the same array, and every recorded point would look like the final point.

```text
step  0:  w = [-2.0000,  2.0000]    loss = 21.5000
step  1:  w = [-1.1000,  0.5000]    loss =  6.4100
step  2:  w = [-0.4700, -0.1000]    loss =  2.4809
step  5:  w ≈ [ 0.4958, -0.4744]    loss ≈  0.2555
step 10:  w ≈ [ 0.9153, -0.4997]    loss ≈  0.0072
step 35:  w ≈ [ 0.99999, -0.5000]   loss ≈  1.3e-10
```

The printed summary should look like:

```text
--- Quadratic bowl descent ---
start w=[-2.  2.], loss=21.5000
end   w=[ 0.99998864 -0.5       ], loss=0.0000
```

The loss prints with four decimals, so a near-zero final loss shows as `0.0000`. `plot_curve` draws loss versus step. You should see a steep drop in the first handful of steps, then a flattening tail. `plot_contour_path` draws the `(w0, w1)` trajectory from the green start to the red end. The path is not a straight line, because the two coordinates have different curvature and the gradient direction changes as the point moves.

### Synthetic line, MSE, and fit

`make_synthetic_line` builds `x = np.linspace(-2.0, 2.0, 80)` and `y = 2.5 x - 1 + noise` with `noise_std = 0.35`. With seed 42, the first three targets are about `-5.826`, `-5.922`, and `-5.520`. The true noiseless values at those `x` would be `-6.0`, about `-5.873`, and about `-5.747`. Because `x` is symmetric around 0, the mean of `x` is essentially 0. On this draw, `mean(y) ≈ -1.043`. A well-fitted intercept should land near that value, and the lab’s final `b` does.

`linear_mse` returns the mean of squared residuals. `linear_grads` builds `residual = (w * x + b) - y` and applies the `(2/n)` formulas derived above. At `w = 0`, `b = 0`, every prediction is 0, so the MSE equals the mean of `y^2`, about `9.800`. The gradients are about `dw ≈ -6.858` and `db ≈ 2.087`. Negative `dw` means increasing `w` reduces the loss: the cloud of points slopes upward, and `w` is still 0.

`fit_line_gd` starts at `w = 0`, `b = 0`, records the current MSE, then updates with learning rate `0.08` for 120 steps. Record first, then update. The last history value is the loss after 119 updates, and the returned `w, b` are the parameters after 120 updates. For this run the two losses agree to many decimals because the fit has already settled.

```text
step 0:  w = 0.0000   b =  0.0000   MSE ≈ 9.800
         dw ≈ -6.858  db ≈  2.087
         w <- 0 - 0.08*(-6.858) ≈ 0.549
         b <- 0 - 0.08*( 2.087) ≈ -0.167
step 1:  w ≈ 0.549    b ≈ -0.167    MSE ≈ 6.129
step 2:  w ≈ 0.977    b ≈ -0.307    MSE ≈ 3.857
step 10: w ≈ 2.296    b ≈ -0.861    MSE ≈ 0.206
step 20: w ≈ 2.490    b ≈ -1.011    MSE ≈ 0.112
step 50: w ≈ 2.508    b ≈ -1.043    MSE ≈ 0.111
```

Final printed summary, with seed 42:

```text
--- Linear fit via gradient descent ---
estimated w=2.5083, b=-1.0433 (true ~ 2.5, -1.0)
final MSE=0.1108
```

The slope recovered `2.5` closely. The intercept sits near `-1.04`, a little away from `-1.0`, because the finite noise sample has a nonzero mean. The leftover MSE near `0.111` is mostly the variance of the noise. With `noise_std = 0.35`, a perfect recovery of the true line would still leave MSE near `0.35^2 = 0.1225` on a large sample. Landing near `0.11` means the optimizer did its job. Driving MSE to zero would mean fitting the noise, which a two-parameter line cannot and should not do on 80 points.

```text
y
^
|                 *  *
|              *    *
|           *  *  *
|        *   *
|     *  *
|   * *
| *
+-----------------------> x
 -2                    2

fitted line:  ŷ ≈ 2.508 x - 1.043
true line:    y  = 2.500 x - 1.000
```

`plot_scatter_with_line` overlays the 80 noisy points with the fitted line. `plot_curve` draws MSE versus step. You should see a rapid early drop from about `9.8` to below `0.2`, then a long flat tail near `0.11`.

### What to change after the first successful run

Change one setting at a time, as the preface recommends.

1. Set the bowl learning rate to `0.01`. The path still reaches the minimum, but more slowly. Loss after 35 steps will still be visibly above zero.
2. Set the bowl learning rate to `0.6`. Watch the loss. If it grows or oscillates, you have overshot.
3. Set `noise_std` to `0.0`. The line fit should recover `w` and `b` extremely close to `2.5` and `-1.0`, and the final MSE should be near zero.
4. Set `noise_std` to `1.0`. The fitted slope and intercept wander farther from the true values, and the leftover MSE grows.
5. Start the line fit at `w = 10`, `b = 10` by editing `fit_line_gd`. With this learning rate the run may still converge, but the early loss will be large. If you also raise the learning rate, the start can become unstable.

Each experiment is a sentence in the language of this chapter: curvature, step size, noise, and initialization.

## Common Mistakes

**Mismatched lengths in a dot product.** A weight vector of length 3 cannot dot with a feature vector of length 2. Print shapes before you mix.

**Swapped matmul order.** `X @ W` and `W @ X` answer different questions. For a batch of rows, examples come first: `(batch, in) @ (in, out)`.

**Forgetting the factor of 2, or the factor of 1/n.** If a finite-difference check disagrees with your analytic gradient by a factor of 2 or by a factor of `n`, you almost certainly dropped one of those constants. The lab keeps both.

**Wrong residual sign.** The lab uses `residual = prediction - target`. If you write `target - prediction` and keep the same update formula, you ascend the loss.

**Updating with the gradient instead of against it.** Descent is `w - lr * grad`. The plus sign is ascent, which is the wrong sign for fitting this line.

**Learning rate copied from a different problem.** `0.15` works on the lab bowl. It is not a universal constant. When a new model explodes, try a smaller rate before you rewrite the architecture.

**Aliasing recorded history.** In the bowl loop, `path.append(w)` without `.copy()` stores a reference. After the loop, every entry shows the final `w`. Copy when you snapshot an array you will mutate later.

**Expecting MSE to reach zero on noisy data.** A leftover loss near the noise variance is success. Zero training loss on noisy labels is often a warning that the model is fitting the noise.

**Treating the gradient as a probability.** A gradient is a vector of slopes. Probability language belongs to the noise model and to classification scores.

**Skipping the seed when you compare runs.** Without `set_seed(42)`, the synthetic `y` values change, and your printed `w` and `b` will not match this chapter.

```mermaid
flowchart TD
  bug[training looks wrong] --> lossQ{does loss fall?}
  lossQ -->|rises| sign[check residual sign and update sign]
  lossQ -->|NaN or explode| lr[reduce learning rate and check scales]
  lossQ -->|falls then stalls high| noise[compare leftover loss to noise level]
  lossQ -->|shape error| shapes[print every array shape]
  sign --> recheck[recompute one gradient by hand]
  lr --> recheck
  noise --> recheck
  shapes --> recheck
```

## Exercises

Work these on paper first, then use Python as a checker. Place solutions in `exercises/` if you want a personal record.

1. **Vector arithmetic.** Let `p = [2, -1, 4]` and `q = [0, 3, -2]`. Compute `p + q`, `p - q`, `3p`, `p · q`, and `||p||`. Then write a five-line Python snippet that prints the same five results.

2. **Matrix product.** Let `A` be the `(2, 3)` matrix with rows `[2, 0, 1]` and `[1, -1, 3]`, and let `B` be the `(3, 2)` matrix with rows `[1, 2]`, `[0, 1]`, and `[4, 0]`. Compute `A B` by hand. State the shapes of `A`, `B`, and `A B`. Explain why `B A` is undefined.

3. **Partials on the bowl.** For `L(w0, w1) = (w0 - 1)^2 + 2 (w1 + 0.5)^2`, compute the gradient at `(0, 0)` and at `(1, -0.5)`. Take one gradient-descent step from `(0, 0)` with learning rate `0.2`. Report the new point and the new loss.

4. **Chain rule, expanded and factored.** Let `y = (2x - 5)^2`. Compute `dy/dx` at `x = 4` in three ways: expand the square, apply the chain rule with `u = 2x - 5`, and estimate a finite difference with `h = 0.001`. Confirm that the three answers agree.

5. **MSE by hand.** Four residuals are `[0.2, -0.4, 0.0, 0.6]`. Compute the MSE. Then suppose a fifth residual `2.0` is added. Recompute the MSE and explain, in one or two sentences, why the average jumped.

6. **One linear-regression step.** Use a toy dataset of three points: `(x, y) = (0, -1)`, `(1, 1)`, `(2, 4)`. Start at `w = 0`, `b = 0`. Compute the three residuals, the MSE, `dL/dw`, and `dL/db` using the lab formulas. Take one step with learning rate `0.1`.

7. **Lab experiment.** Run `python -m code.ch01_math_warmup.main`. Then change only the line-fit learning rate from `0.08` to `0.01` and re-run. Record the final `w`, `b`, and MSE. Explain why 120 steps may no longer be enough.

8. **Gradient check.** Write a short function that estimates `bowl_grad` with finite differences, using `h = 1e-5` on each coordinate. Compare it with the analytic `bowl_grad` at `[-2, 2]` and at `[0.3, -0.7]`. Report the largest absolute difference you observe.

## Summary

Machine learning training is arithmetic plus bookkeeping. Vectors hold features and parameters. Matrices hold batches and weight tables. Matrix multiplication mixes features into predictions. A loss turns predictions and targets into one scalar. Partial derivatives collect into a gradient. The chain rule builds that gradient through composed operations. Gradient descent subtracts a learning-rate multiple of the gradient, step after step.

The Chapter 01 lab made those sentences concrete. A scalar chain produced `dy/dx = 42`. A quadratic bowl fell from loss `21.5` to nearly zero. A noisy line with true slope `2.5` and intercept `-1` was recovered near `2.508` and `-1.043`, with leftover MSE near the noise floor. Every one of those numbers came from formulas you can now recompute by hand.

Keep three habits from this chapter. Print shapes. Check one gradient with a finite difference when you write it yourself. Change one hyperparameter at a time and predict the plot before you look at it.

## Preview of Chapter 02: NumPy

Chapter 02 turns the lists and hand-written loops of this chapter into NumPy arrays. You will create arrays, read their shapes and dtypes, slice them, and use broadcasting so that `w * x + b` applies to a whole dataset in one expression. You will also rewrite linear regression in vectorized form, which is the same math as `linear_mse` and `linear_grads`, expressed with array operations.

The mental model stays the same. A NumPy array of shape `(80,)` is still a vector of 80 numbers. A matrix product is still a table of dot products. Gradient descent is still a loop that subtracts `learning_rate * gradient`. NumPy makes the loop shorter and faster, and it prepares the ground for PyTorch tensors in Chapter 03, where the same arrays gain automatic gradients and optional GPU placement.

When you open Chapter 02, keep `code/ch01_math_warmup/main.py` nearby. Almost every NumPy pattern in the next lab already appears here in miniature: `np.array`, `np.linspace`, `np.mean`, `np.dot`, `np.random.normal`, and elementwise arithmetic on whole arrays.
