# Chapter 06 — Loss Functions and Optimizers

> Companion code: `code/ch06_loss_and_optimizers/main.py`  
> Run from the repository root: `python -m code.ch06_loss_and_optimizers.main`

Chapter 05 built a training pipeline: minibatches, an `nn.Module`, a loss, an optimizer, validation, and a checkpoint. Two of those pieces still deserve a closer look. The **loss** defines what “wrong” means. The **optimizer** decides how the parameters move after autograd fills the gradients. Change either one and the same architecture can follow a different path.

The companion lab is a sequence of small, full-batch demos. Full-batch training keeps the comparison easy to read: every step sees the whole toy set, so a curve changes because the loss or the optimizer changed. Later chapters return to minibatches. The instruments stay the same.

## Learning Objectives

By the end of this chapter you should be able to:

- Write MSE and MAE for a regression residual and explain how outliers pull each fit.
- Train a binary classifier with `BCEWithLogitsLoss` and convert logits to probabilities only at evaluation time.
- Train a multiclass classifier with `CrossEntropyLoss` and show that it matches `NLLLoss` on `log_softmax` logits.
- Contrast SGD and Adam on the same tiny MLP and the same data.
- Apply a `StepLR` schedule and read the learning rate from `optimizer.param_groups`.
- Compute a global gradient L2 norm and clip it with `nn.utils.clip_grad_norm_`.
- Keep logits, targets, and loss modules in the shapes and dtypes each loss expects.
- Choose a loss from the task, then choose an optimizer and a learning rate that make the curve fall.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch06_loss_and_optimizers.main
```

The script seeds the run, prints six demos, and writes curves under `code/ch06_loss_and_optimizers/outputs/`. Read the console next to this chapter.

```mermaid
flowchart LR
  seed[set_seed] --> mse[MSE vs MAE]
  mse --> bce[Binary BCE with logits]
  bce --> ce[Cross-entropy vs NLL]
  ce --> opt[SGD vs Adam]
  opt --> sched[StepLR schedule]
  sched --> clip[Gradient clipping]
```

## Motivation: The Update Rule Has Two Jobs

A training step always looks like this:

```text
prediction = model(x)
loss_value = loss(prediction, target)
loss_value.backward()
optimizer.step()
```

The model decides what can be represented. The loss decides which mistakes are expensive. The optimizer decides how far to move given the gradient of that loss.

```text
same data, same model
        |
        +-- MSE  --> one fitted line
        +-- MAE  --> another fitted line
        |
        +-- SGD  --> one loss curve
        +-- Adam --> another loss curve
```

```mermaid
flowchart TD
  task{What is the target?}
  task -->|continuous number| reg[MSE or MAE]
  task -->|two classes| bce[BCE with logits]
  task -->|three or more classes| ce[Cross-entropy]
  reg --> opt{How to step?}
  bce --> opt
  ce --> opt
  opt --> sgd[SGD]
  opt --> adam[Adam]
  sgd --> extra[Optional schedule and clipping]
  adam --> extra
```

If the loss does not match the task, a falling curve can still be the wrong victory. If the optimizer or learning rate is a poor match, a correct loss can stall or explode. This chapter trains those two judgments with small, inspectable examples.

## Core Concepts

### Residuals, MSE, and MAE

A regression residual is `pred - target`. Two common reductions turn a vector of residuals into one scalar.

**Mean squared error**

```text
MSE = mean( (pred - target)^2 )
```

**Mean absolute error**

```text
MAE = mean( |pred - target| )
```

Squaring makes a residual of 4 contribute 16, while a residual of 1 contributes 1. Absolute error makes those contributions 4 and 1. MSE therefore spends more of its attention on the worst misses. MAE treats each unit of error more evenly.

```text
residual     |r|     r^2
    0.2      0.2     0.04
    1.0      1.0     1.00
    4.0      4.0    16.00
```

```mermaid
flowchart TD
  pred[Prediction] --> res[residual]
  tgt[Target] --> res
  res --> mae[absolute value, mean]
  res --> mse[square, mean]
  mse --> pull[large misses dominate]
  mae --> even[misses count linearly]
```

The lab builds a line `y = 1.8 x - 0.4` plus small noise, then kicks 10 of 120 points several units away. Those outliers are the teaching device. An MSE fit is willing to tilt toward them because their squared residuals are huge. An MAE fit is more willing to stay with the majority of ordinary points.

A seeded run printed:

```text
MSE fit: w=1.758  b=-0.471  (true w=1.8, b=-0.4)
MAE fit: w=1.813  b=-0.437
final MSE-loss value=1.6149  final MAE-loss value=0.5198
```

The two final loss values are not comparable with each other: one is a mean square, the other is a mean absolute error. Compare each fit with the true slope and intercept, and look at the scatter plots `mse_fit.png` and `mae_fit.png`. The MAE slope landed closer to `1.8` on this seeded draw. Your later tables may reverse that ranking if the outliers happen to sit differently. The durable lesson is the mechanism.

```text
MSE line, cartoon

  y |  o                 o  outlier
    |     *  *  *
    |  *           *          fitted line lifted toward outliers
    |                 o
    +---------------------- x

MAE line, cartoon

  y |  o                 o
    |     *  *  *
    |  *           *          fitted line stays with the band
    |
    +---------------------- x
```

PyTorch names:

| Math | Module | Notes |
|------|--------|-------|
| MSE | `nn.MSELoss()` | default reduction is mean |
| MAE | `nn.L1Loss()` | L1 is the absolute-error name |

`fit_linear_torch` uses `nn.Linear(1, 1)` and SGD. Inputs and targets are unsqueezed to shape `(n, 1)` so the linear layer and the loss see matching columns. The MSE run uses learning rate `0.08`. The MAE run uses `0.05`, a slightly smaller step because absolute-error gradients do not shrink as the residual shrinks.

### Binary classification and BCE with logits

A binary classifier can emit one logit per example. The logistic sigmoid turns that logit into a probability:

```text
p = 1 / (1 + exp(-logit))
```

Binary cross-entropy then compares `p` with a target in `{0, 1}`:

```text
BCE = - [ y log p + (1 - y) log (1 - p) ]
```

`nn.BCEWithLogitsLoss` takes the **logit**, applies a numerically stable sigmoid internally, and returns the BCE. That is the module the lab uses. Feeding it a probability that you already passed through sigmoid would apply the squash twice.

```mermaid
flowchart LR
  x[2-D features] --> lin[Linear 2 to 1]
  lin --> logit[logit]
  logit --> loss[BCEWithLogitsLoss]
  y[target 0 or 1] --> loss
  logit --> sig[sigmoid at eval]
  sig --> acc[threshold 0.5]
```

`train_binary_bce` builds two Gaussian blobs, trains `nn.Linear(2, 1)` for 80 steps, then reports accuracy after thresholding sigmoid probabilities at 0.5. A seeded run printed:

```text
binary accuracy after 80 steps: 0.985
```

```text
logit     sigmoid     class if threshold 0.5
 -4.0      0.018       0
  0.0      0.500       1   (the boundary convention in the lab is >= 0.5)
  3.2      0.961       1
```

Shape rules for this loss:

```text
logits: (B,) or (B, 1)
targets: same shape, float32, values 0.0 or 1.0
```

The lab squeezes the linear output from `(B, 1)` to `(B,)` and keeps `y` as a float vector of zeros and ones. Integer labels belong to `CrossEntropyLoss`. Mixing the two conventions is a common first-week bug.

### Multiclass cross-entropy and the NLL identity

A multiclass model emits one logit per class. Softmax turns the logit vector into a probability vector that sums to 1. Cross-entropy is the negative log of the probability assigned to the true class:

```text
p = softmax(logits)
CE = - log p[true_class]
```

`nn.CrossEntropyLoss` expects logits of shape `(B, C)` and integer labels of shape `(B,)`. It applies log-softmax internally.

The same number can be written in two steps:

```text
log_probs = log_softmax(logits, dim=1)
loss = NLLLoss(log_probs, labels)
```

The lab trains with `CrossEntropyLoss`, then after training evaluates both `CE` and `NLLLoss(log_softmax(logits))`. A seeded run printed:

```text
after training: CE=0.275470  NLL(log_softmax)=0.275470
multiclass accuracy=0.946  matching NLL=0.2755
```

The two values match to the printed digits. That identity is the check that you understand what `CrossEntropyLoss` computes.

```mermaid
flowchart TD
  logits["logits (B, 3)"] --> ce[CrossEntropyLoss]
  labels["labels (B,) int64"] --> ce
  logits --> lsm[log_softmax dim=1]
  lsm --> nll[NLLLoss]
  labels --> nll
  ce --> same[same scalar]
  nll --> same
```

```text
one example, three classes

logits:     [ 2.0,  0.5, -1.0]
softmax:    [ 0.79, 0.18, 0.04]     sketch
true class: 0
CE:         -log(0.79) ≈ 0.24
```

Do not put a softmax layer in front of `CrossEntropyLoss`. Do not pass one-hot float labels unless you deliberately use a different API. The lab’s `make_multiclass_blobs` returns integer labels in `{0, 1, 2}`.

### SGD: step against the gradient

Stochastic gradient descent, in the form this book uses, updates each parameter by

```text
param <- param - lr * param.grad
```

The lab’s `torch.optim.SGD(model.parameters(), lr=lr)` does exactly that, with no momentum. The learning rate `lr` is the step size. Too small, and the curve crawls. Too large, and the loss oscillates or climbs.

```text
loss
  | *
  |  *
  |    *
  |      **
  |        ****
  +---------------- step     healthy SGD

loss
  | *     *
  |   * *   *
  |  *   *    *              learning rate too large
  +---------------- step
```

SGD is easy to reason about because the update is the gradient itself, scaled by `lr`. Feature scale, loss scale, and batch size all change the typical gradient magnitude, so the useful learning rate changes with those choices. Chapter 07 will show that dependence on a regression table with mixed units.

### Adam: adaptive steps per parameter

Adam keeps two running averages for each parameter: a mean of recent gradients, and a mean of recent squared gradients. The update divides by the square root of the second average, so parameters with historically large gradients take relatively smaller steps, and parameters with small gradients take relatively larger steps.

```text
SGD:   step = lr * grad
Adam:  step ≈ lr * mean(grad) / (sqrt(mean(grad^2)) + eps)
```

```mermaid
flowchart TD
  g[gradient] --> m[running mean of g]
  g --> v[running mean of g squared]
  m --> upd[adaptive update]
  v --> upd
  lr[learning rate] --> upd
  upd --> p[parameter]
```

The lab trains the same `TinyClassifier` twice on the same multiclass blobs: two inputs, a hidden width of 16, `Tanh`, three logits. SGD uses `lr=0.08`. Adam uses `lr=0.05`. A seeded run printed:

```text
SGD  start=1.1963  end=0.3619
Adam start=1.0950  end=0.0739
```

After 40 full-batch epochs, Adam reached a lower training cross-entropy. That outcome is common on small MLPs and is not a law. Adam’s default learning rate is often near `1e-3` on larger networks; the lab uses larger rates because the toy problem is tiny and the epoch budget is short. Always treat the learning rate as part of the optimizer choice.

Adam also stores optimizer state: the two running averages. Chapter 05 saved `optim_state` in the checkpoint for that reason. A resumed Adam run without those buffers is a different optimizer for the first few steps.

### Learning-rate schedules

A schedule changes the learning rate during training. A common pattern starts with a larger rate so the model moves quickly, then reduces the rate so later steps can settle.

The lab uses `StepLR`:

```python
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
```

Every 10 epochs, the learning rate is multiplied by `0.5`. The initial rate is `0.12`. The lab records the rate **before** `scheduler.step()`, so the printed values are the rates used on that epoch:

```text
epoch 01  lr=0.1200  loss=1.3136
epoch 10  lr=0.1200  loss=0.5771
epoch 11  lr=0.0600  loss=0.5428
epoch 20  lr=0.0600  loss=0.4292
epoch 21  lr=0.0300  loss=0.4195
epoch 30  lr=0.0300  loss=0.3809
epoch 31  lr=0.0150  loss=0.3771
epoch 40  lr=0.0150  loss=0.3608
```

```text
lr
  | ****
  |     ****
  |         ****
  |             ****
  +---------------- epoch
    1    11   21   31
```

```mermaid
flowchart LR
  ep[Epoch update] --> rec[Record current lr]
  rec --> step[scheduler.step]
  step --> next[Next epoch uses new lr]
```

Call `scheduler.step()` once per epoch in this lab, after the optimizer step. Calling it every batch would drop the rate far too quickly. Read the live rate from `opt.param_groups[0]["lr"]` when you log.

`schedule_loss.png` and `schedule_lr.png` are meant to be read together. A drop in learning rate often shows up as a quieter loss curve.

### Gradient clipping

Sometimes a batch produces a huge gradient. The optimizer then takes a huge step, and the next loss explodes. Clipping rescales the gradient when its global norm exceeds a ceiling:

```text
if ||g|| > max_norm:
    g <- g * (max_norm / ||g||)
```

The direction stays the same. The length becomes `max_norm`.

The lab’s `gradient_l2_norm` walks every parameter, sums the squares of its gradient entries, and takes a square root. `grad_clip_demo` builds a deliberately steep problem: inputs scaled by 8, MSE, SGD with `lr=0.35`. It records the raw norm, clips to `max_norm=1.0`, records the clipped norm, then steps.

A seeded run printed:

```text
raw grad norms:     [54.431, 83.351, 54.465, 83.317, 54.497, 83.286, 54.529, 83.255, 54.558, 83.226, 54.587, 83.199]
clipped grad norms: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

Every raw norm sat far above 1, so every clipped norm landed on the ceiling.

```text
raw norm     clipped norm
  54.4    ->    1.0
  83.4    ->    1.0
   0.4    ->    0.4     (clipping would leave a small gradient unchanged)
```

```mermaid
flowchart TD
  bwd[loss.backward] --> raw[measure raw L2 norm]
  raw --> clip["clip_grad_norm_(params, 1.0)"]
  clip --> after[measure clipped norm]
  after --> step[optimizer.step]
```

Place clipping **after** `backward` and **before** `optimizer.step`. Clipping after the step is too late. The lab’s call is:

```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
```

Clipping is a safety rail. It does not replace a sane learning rate or scaled inputs. If every step hits the ceiling, first ask why the raw norms are huge.

## Worked Example: Walking Through the Lab

Open `code/ch06_loss_and_optimizers/main.py` beside this section.

### Step 1 — seed and the full-batch note

`main` calls `set_seed(42)` and prints `BATCH_NOTE`. Every comparison in this lab uses the whole toy set each step. That choice removes minibatch noise from the curves.

### Step 2 — MSE versus MAE

`make_regression_with_outliers` returns `x` and `y` as `float32` vectors. Two calls to `fit_linear_torch` train separate `nn.Linear(1, 1)` models. The function returns the learned weight, bias, and loss history. The lab then draws a dense `x_line` and plots each fitted line over the scatter. Two more plots show the training curves. MSE and MAE curves use different vertical units; read each curve against itself.

### Step 3 — binary BCE

`train_binary_bce` constructs blobs, a linear model, `BCEWithLogitsLoss`, and SGD. After 80 steps it reports accuracy. `bce_curve.png` should fall toward a small loss as the two blobs separate.

### Step 4 — cross-entropy identity

`train_multiclass_ce` trains `nn.Linear(2, 3)` with `CrossEntropyLoss`. After training it prints CE and NLL side by side. If those two numbers ever disagree, the evaluation path applied softmax or log-softmax incorrectly.

### Step 5 — SGD versus Adam

`train_with_optimizer` rebuilds the blobs and a fresh `TinyClassifier` for each name. Rebuilding matters: the comparison is fair only if both runs start from a newly initialized model and the same seeded data. The printed start losses differ slightly because SGD and Adam runs each construct their own model after the global seed has already been consumed by earlier demos. Read the end losses and the two curve files.

### Step 6 — StepLR

`train_with_schedule` prints selected epochs so you can see the rate halve at epochs 11, 21, and 31. Confirm those prints against `schedule_lr.png`.

### Step 7 — clipping

`grad_clip_demo` returns two lists of length 12. The lab prints both lists and writes `grad_raw.png` and `grad_clipped.png`. The clipped curve should be a flat line at 1.0 on this steep toy.

### Figures written by the lab

| File | What it shows |
|------|----------------|
| `mse_fit.png` | scatter plus the MSE line |
| `mae_fit.png` | scatter plus the MAE line |
| `mse_curve.png` | MSE versus step |
| `mae_curve.png` | MAE versus step |
| `bce_curve.png` | binary loss versus step |
| `ce_curve.png` | multiclass cross-entropy versus step |
| `sgd_curve.png` | TinyClassifier trained with SGD |
| `adam_curve.png` | TinyClassifier trained with Adam |
| `schedule_loss.png` | loss under StepLR |
| `schedule_lr.png` | learning rate under StepLR |
| `grad_raw.png` | raw gradient norms |
| `grad_clipped.png` | norms after clipping |

### Shape journal

```text
regression x, y          (120,) then unsqueeze to (120, 1)
binary features          (200, 2)
binary logits            (200,)
binary targets           (200,) float 0/1
multiclass features      (240, 2)
multiclass logits        (240, 3)
multiclass labels        (240,) int64
TinyClassifier hidden    (240, 16)
```

## Choosing Instruments on a New Task

```mermaid
flowchart TD
  start[New supervised task] --> kind{Target type}
  kind -->|real number| out{Outliers dominate?}
  out -->|yes, try robust fit| mae[MAE]
  out -->|no, or squared cost| mse[MSE]
  kind -->|two classes, one logit| bce[BCEWithLogitsLoss]
  kind -->|C classes, C logits| ce[CrossEntropyLoss]
  mae --> opt[Start with Adam, modest lr]
  mse --> opt
  bce --> opt
  ce --> opt
  opt --> watch[Watch the curve]
  watch --> sched[Add a schedule if late training jitters]
  watch --> clip[Add clipping if norms explode]
```

A practical order:

1. Match the loss to the target.
2. Confirm shapes and dtypes on one batch.
3. Train with a conservative learning rate and plot the loss.
4. If the curve crawls, raise the rate or switch optimizer.
5. If the curve explodes, lower the rate, scale inputs, or clip.
6. If late training bounces around a good region, decay the rate.

## Common Mistakes

**Comparing MSE and MAE final losses as if they shared units.**  
`1.61` and `0.52` in the lab are different reductions. Compare fits, residuals, and plots.

**Applying sigmoid before `BCEWithLogitsLoss`.**  
The module already includes the stable sigmoid. Pass logits.

**Applying softmax before `CrossEntropyLoss`.**  
The module already includes log-softmax. Pass logits.

**Integer targets for BCE, or float targets for cross-entropy.**  
BCE wants float `0.0` / `1.0`. Cross-entropy wants `int64` class indices.

**Shape `(B, 1)` versus `(B,)` mismatches.**  
Squeeze or unsqueeze so prediction and target match. A silent broadcast can invent a meaningless loss.

**Using one learning rate copied from a different optimizer.**  
Adam at `0.05` and SGD at `0.05` are different step rules. Tune them separately.

**Calling `scheduler.step()` every batch when the schedule was written per epoch.**  
The rate then decays far faster than the plot title suggests.

**Clipping after `optimizer.step()`.**  
The huge update has already happened. Clip after backward, before the step.

**Forgetting to rebuild the model between SGD and Adam.**  
The second run would inherit the first run’s weights, and the comparison would be meaningless.

**Reading a falling training loss as a finished model.**  
This lab’s demos are full-batch training curves. Chapter 05’s validation protocol still decides whether the fit generalizes.

**Leaving outliers in a metric and then blaming the optimizer.**  
If ten points sit five units off the line, MSE will stay large even after a good fit to the majority. Inspect the scatter.

A short instrument audit:

```text
1. loss matches the target type
2. logits, never pre-softmaxed probabilities, enter CE or BCE-with-logits
3. prediction and target shapes match
4. optimizer.zero_grad before backward
5. clip after backward, before step, if you clip at all
6. scheduler.step at the intended frequency
7. plot the curve; do not trust a single final number
```

## Exercises

1. **Hand residuals.** For residuals `[0.5, -1.5, 4.0]`, compute MAE and MSE by hand. Which reduction is larger, and why?

2. **Outlier count.** Change `OUTLIER_COUNT` from 10 to 0 and re-run demo 1. Do the MSE and MAE slopes move closer together?

3. **MAE learning rate.** Train the MAE fit with `lr=0.08` and with `lr=0.01`. Record the final slope and the last loss.

4. **Sigmoid twice.** In `train_binary_bce`, pass `torch.sigmoid(logits)` into `BCEWithLogitsLoss`. Describe the curve and the accuracy.

5. **Softmax twice.** In `train_multiclass_ce`, pass `softmax(logits)` into `CrossEntropyLoss`. Compare the printed CE with the original run.

6. **NLL without log.** Evaluate `NLLLoss` on raw logits after training. Explain the mismatch with CE.

7. **Same learning rate.** Train SGD and Adam both at `lr=0.05`. Record start and end losses. Did the ranking change?

8. **StepLR gamma.** Set `gamma=0.2` and re-run demo 5. Write down the learning rate at epochs 1, 11, 21, and 31.

9. **Clip ceiling.** Change `max_norm` from `1.0` to `10.0`. Which clipped norms stay below the ceiling, if any?

10. **Clip placement.** Move `clip_grad_norm_` to after `opt.step()` and print the raw norms again. Why is that placement useless?

11. **Momentum.** Repeat the SGD TinyClassifier run with `torch.optim.SGD(..., momentum=0.9)`. Compare the end loss with plain SGD.

12. **Instrument journal.** For each of the six demos, write one line: task, loss, optimizer, learning rate, and the printed outcome.

## Summary

The loss defines the cost of a mistake. MSE squares residuals and listens closely to outliers. MAE uses absolute residuals and stays closer to the typical point. Binary classifiers train with `BCEWithLogitsLoss` on logits. Multiclass classifiers train with `CrossEntropyLoss` on logits, which matches `NLLLoss` after `log_softmax`.

The optimizer turns the gradient into a step. SGD subtracts `lr * grad`. Adam rescales each parameter with running averages of gradient moments. A schedule such as `StepLR` lowers the rate on a timetable. Gradient clipping caps the global norm when a steep batch would otherwise jump.

The lab made those choices visible on small full-batch problems: two regression lines, a binary accuracy of `0.985`, matching CE and NLL values, an Adam curve that finished below SGD on the tiny MLP, a learning rate that halved every ten epochs, and raw gradient norms near 50 to 80 that clipping pressed to `1.0`. Later chapters keep these instruments and change the model.

## Preview of Chapter 07: Regression Networks

Chapter 07 uses MSE and MAE on a real regression workflow. A greenhouse table maps three mixed-scale inputs to stem length. You will train a linear regressor and a shallow MLP, watch SGD struggle on raw features, and report MSE, MAE, and RMSE in centimeters after inverse-transforming predictions.

```mermaid
flowchart LR
  loss[Chapter 06 losses] --> reg[Regression networks]
  opt[Chapter 06 optimizers] --> reg
  reg --> scale[Feature and target scaling]
  scale --> metrics[Held-out MAE and RMSE]
```

Keep the MSE-versus-MAE scatter plots nearby. Chapter 07 will train one MLP with each loss and then score both models with several metrics. The instrument you train with and the metrics you report can differ, and the report should say so.
