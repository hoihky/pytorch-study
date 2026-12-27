# Chapter 19 — Debugging Training

> Companion code: `code/ch19_debugging_training/main.py`  
> Run from the repository root: `python -m code.ch19_debugging_training.main`

Earlier chapters treated a falling loss as the usual outcome of a correctly written loop. Real training runs fail in ordinary ways. A label tensor keeps an extra axis. A learning rate is two orders of magnitude too large. A ReLU layer starts with biases so negative that every hidden unit outputs zero. The model code can look tidy while the numbers go bad.

This chapter treats debugging as a measurement habit. The lab first trains a healthy baseline on overlapping Gaussian blobs and records loss, validation accuracy, gradient norm, and dead-ReLU fraction. It then injects three recoverable bugs: a shape mismatch, NaNs from `BAD_LR = 8.0`, and a sabotaged first layer. Each failure is caught with a checklist, repaired, and compared with the healthy run. The goal is a triage card you can reuse on later models, including the Transformer from Chapter 18 and the deployment path in Chapter 20.

## Learning Objectives

After this chapter you should be able to:

- Train a tiny MLP baseline and record the healthy ranges of loss, accuracy, gradient norm, and dead-ReLU fraction
- State a batch contract for features, labels, dtypes, and class ranges
- Detect rank-2 labels and short feature rows before the loss becomes a mystery
- Recognize an exploding or non-finite loss caused by an oversized learning rate
- Stop a run when loss or gradient norm becomes non-finite
- Measure the fraction of ReLU hidden units that are exactly zero
- Explain why dead ReLUs shrink first-layer gradients
- Repair each injected bug and confirm recovery on the same validation split
- Follow a six-step triage card that changes one factor at a time
- Separate data-contract bugs, optimization bugs, and initialization bugs

## Motivation: A Quiet Bug Wastes More Time Than a Crash

A crash is loud. A shape error that broadcasts, a loss that slowly becomes `nan`, or a hidden layer that never activates can look like “the model is weak.” Students then widen the network, add epochs, or rewrite the architecture. The cheaper move is to print a few health numbers and compare them with a tiny baseline that is known to learn.

```mermaid
flowchart TD
  run[training run looks wrong] --> base[compare with healthy baseline]
  base --> shapes[check batch contract]
  shapes --> finite[check finite loss and grads]
  finite --> dead[check dead ReLU fraction]
  dead --> one[change one factor]
  one --> rerun[retrain from a fresh init]
```

The lab’s sandbox model is deliberately small:

```text
Linear 6 -> 24, ReLU, Linear 24 -> 3
```

Three classes, six features, 384 training rows, 96 validation rows. A healthy run reaches perfect validation accuracy. That success is the reference. Every later demo is judged against it.

## The Healthy Training Loop as a Measuring Instrument

`TinyClassifier` exposes both logits and hidden activations:

```python
def forward(self, x):
    hidden = self.act(self.fc1(x))
    return self.fc2(hidden)

def hidden_activations(self, x):
    return self.act(self.fc1(x))
```

The extra method exists so the lab can measure dead units without rewriting the forward pass.

`make_synthetic_classification` draws three Gaussian blobs. Class centers sit on a line, and the first two features receive a small class-dependent shift. The blobs overlap enough that a linear model would struggle, and a 24-unit ReLU MLP can separate them.

```text
class 0 blob     class 1 blob     class 2 blob
    ***              ***              ***
   *****            *****            *****
    ***              ***              ***
```

`tensor_health` reports shape, finiteness, min, max, and mean. The healthy baseline prints:

```text
x_train: shape=(384, 6) finite=True min=-3.3827 max=3.7414 mean=0.0439
y_train: shape=(384,) finite=True min=0.0000 max=2.0000 mean=0.9948
```

Those two lines already check a large part of the contract. Features are rank-2 with 6 columns. Labels are rank-1. Label values lie in `{0, 1, 2}`. Features are finite and live on a modest numeric scale.

### Gradient global norm

```python
def grad_global_norm(model):
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        total += float(param.grad.detach().pow(2).sum().item())
    return total ** 0.5
```

The global norm is the square root of the sum of squared gradient entries across all parameters. A healthy run keeps this number on the order of 1 or smaller. A sudden jump to hundreds or billions is a warning that the step size or the numeric scale is wrong.

### Dead-ReLU fraction

```python
hidden = model.hidden_activations(x)
dead = (hidden == 0).float().mean()
```

ReLU outputs exact zeros for non-positive pre-activations. A moderate zero fraction is normal: ReLU is supposed to turn some units off. A fraction near 1.0 means the hidden layer has gone silent.

```mermaid
flowchart LR
  x[features] --> fc1[Linear]
  fc1 --> z[pre-activations]
  z --> relu[ReLU]
  relu --> h[hidden]
  h --> fc2[Linear]
  fc2 --> logits[3 logits]
  h --> dead["fraction of zeros"]
```

## The Batch Contract

`assert_batch_contract` turns silent mistakes into readable errors:

```python
if xb.ndim != 2:
    raise ValueError(...)
if xb.shape[1] != n_features:
    raise ValueError(...)
if yb.ndim != 1:
    raise ValueError(...)
if yb.dtype not in (torch.int64, torch.long):
    raise ValueError(...)
if int(yb.min()) < 0 or int(yb.max()) >= n_classes:
    raise ValueError(...)
```

| Check | Healthy value | Common bug |
|-------|---------------|------------|
| feature rank | 2 | a missing batch axis, or an image left unflattened |
| feature width | 6 | dropped columns, or a scaler that changed width |
| label rank | 1 | labels kept as `(batch, 1)` |
| label dtype | int64 | labels stored as floats |
| label range | 0 .. 2 | 1-based class ids, or a stray `-1` |

`CrossEntropyLoss` expects logits `(batch, classes)` and labels `(batch,)`. Rank-2 labels are a frequent leftover from code that unsqueezed targets for a regression loss.

The training loop calls the contract check on every batch when `check_contract=True`. The healthy path keeps that flag on. A production loop can keep a cheaper version of the same asserts during development and remove them only after the data pipeline is stable.

## Demo 0: Healthy Baseline

The baseline uses SGD at `HEALTHY_LR = 0.05` for 18 epochs. A representative CPU run reports:

```text
=== Demo 0: healthy baseline ===
  epoch 01  train_loss=0.8356  val_acc=0.677  grad_norm=0.7368  dead_relu=0.571  nan=False
  epoch 02  train_loss=0.5173  val_acc=0.865  grad_norm=0.4760  dead_relu=0.572  nan=False
  epoch 03  train_loss=0.4081  val_acc=0.948  grad_norm=0.3253  dead_relu=0.569  nan=False
  epoch 05  train_loss=0.2918  val_acc=0.990  grad_norm=0.2427  dead_relu=0.565  nan=False
  epoch 07  train_loss=0.2182  val_acc=1.000  grad_norm=0.3293  dead_relu=0.562  nan=False
  epoch 18  train_loss=0.0697  val_acc=1.000  grad_norm=0.1237  dead_relu=0.543  nan=False
```

Read the healthy ranges:

| Quantity | Healthy observation |
|----------|---------------------|
| train loss | falls from 0.84 to 0.07 |
| val accuracy | rises from 0.677 to 1.000 |
| grad norm | stays below 1, often near 0.1 to 0.7 |
| dead ReLU | about 0.54 to 0.57 |
| nan flag | False |

A dead-ReLU fraction near 0.55 is **not** a failure on this run. About half the hidden outputs are zero on the probe batch, and the model still learns. The later sabotage demo drives the fraction to 1.000. The checklist therefore uses a loose threshold, `dead_frac < 0.85`, rather than demanding that every unit stay active.

```text
healthy val acc
1.00 |        ***********
0.68 | *
     +------------------ epoch
      1  3  5         18
```

The checklist prints:

```text
--- Checklist: healthy baseline ---
  [PASS] loss finite: last=0.0697
  [PASS] val accuracy rising: 0.677 -> 1.000
  [PASS] dead ReLU modest: dead_frac=0.543
  [PASS] eval finite: val_loss=0.0635
```

`healthy_loss.png` and `healthy_acc.png` store the curves. Keep those figures beside any later failed run.

```mermaid
sequenceDiagram
  participant Loop
  participant Contract
  participant Model
  participant Health
  Loop->>Contract: assert batch shapes and dtypes
  Loop->>Model: forward, loss, backward
  Loop->>Health: grad norm and finite checks
  Loop->>Model: SGD step
  Loop->>Health: val acc and dead ReLU fraction
```

## Demo 1: Shape Mismatch

The shape demo builds one healthy batch and two broken variants:

```python
yb_bad = yb_ok.unsqueeze(1)       # [batch, 1] instead of [batch]
xb_bad = xb[:, : N_FEATURES - 2]  # drop two columns
```

Healthy contract printout:

```text
Healthy contract:
  xb=(32, 6) yb=(32,) logits will be [batch, 3]
```

Bug A keeps labels as a column vector:

```text
Bug A — labels kept as a column vector:
  yb_bad=(32, 1) dtype=torch.int64
  detected: ValueError: class labels must be rank-1 [batch], got shape (32, 1)
```

Bug B drops two feature columns:

```text
Bug B — feature width does not match Linear.in_features:
  xb_bad=(32, 4)
  detected: ValueError: expected 6 features, got 4
```

The contract check catches both bugs before a confusing loss error. The repair squeezes the labels and restores the original feature width:

```text
Fix: squeeze labels to rank-1 and keep the original feature width.
  repaired logits=(32, 3) y=(32,) loss=1.1782
```

```text
--- Checklist: shape mismatch ---
  [PASS] column labels rejected: rank-2 targets are illegal for CrossEntropyLoss
  [PASS] short feature rows rejected: Linear expects in_features columns
  [PASS] repair restores contract: loss after fix=1.1782
```

```mermaid
flowchart TD
  batch[incoming batch] --> rank{y rank 1?}
  rank -->|no| errA[reject column labels]
  rank -->|yes| width{x width 6?}
  width -->|no| errB[reject short rows]
  width -->|yes| fwd[forward and loss]
```

If the contract check were turned off, `Linear` would raise on the short rows, and `CrossEntropyLoss` would raise or mis-handle the column labels depending on version and shapes. The lab’s asserts give the same diagnosis in one vocabulary.

### Broadcasting traps that do not always crash

Some shape bugs never raise. A prediction of shape `(batch, 1)` minus a target of shape `(batch,)` can broadcast to `(batch, batch)`. The loss becomes a number, and the number describes the wrong residual. Classification is safer when labels stay rank-1 and logits stay rank-2. Print all four shapes before the first backward:

```text
xb, yb, logits, loss inputs
```

## Demo 2: NaNs from an Oversized Learning Rate

The healthy SGD rate is `0.05`. The bug demo uses `BAD_LR = 8.0`, which is 160 times larger. A representative run reports:

```text
=== Demo 2: NaN / explosion from oversized learning rate ===
Using BAD_LR=8.0 (healthy reference is 0.05)
  epoch 01  train_loss=4914969684003667312640.0000  val_acc=0.333  grad_norm=577201098006.1683  dead_relu=0.689  nan=False
  epoch 02  train_loss=nan  val_acc=0.510  grad_norm=5971439388985439232.0000  dead_relu=0.782  nan=True
  stopping early: non-finite loss or gradient
```

Epoch 1 already shows the explosion. The loss is about `4.9e21`. The gradient norm is about `5.8e11`. Validation accuracy is 0.333, which is chance for three classes. Epoch 2 produces a non-finite loss, and the loop stops.

```text
healthy grad norm   ~ 0.1 to 0.7
bad-LR grad norm    ~ 1e11 and then worse
healthy loss        < 1 after epoch 1
bad-LR loss         astronomical, then nan
```

`train_one_epoch` treats a non-finite loss or gradient as a stop condition:

```python
if not torch.isfinite(loss):
    nan_seen = True
    losses.append(float("nan"))
    break
...
if not np.isfinite(last_grad):
    nan_seen = True
    losses.append(float("nan"))
    break
```

Stopping early keeps the log readable. Continuing after NaNs usually fills the parameters with NaNs and makes every later print useless.

The repair starts from a **fresh** `TinyClassifier` and retrains at the healthy learning rate:

```text
Fix: restore a sane learning rate and retrain from a fresh init.
  epoch 01  train_loss=0.8790  val_acc=0.656  grad_norm=0.8546  dead_relu=0.525  nan=False
  epoch 08  train_loss=0.2227  val_acc=1.000  grad_norm=0.2210  dead_relu=0.500  nan=False
```

```text
--- Checklist: NaN / bad learning rate ---
  [PASS] bad LR destabilized training: last_loss=nan
  [PASS] repaired loss finite: last=0.2227
  [PASS] repaired accuracy usable: val_acc=1.000
```

Fresh initialization matters. After an explosion, the old parameters may already be non-finite. Lowering the learning rate on a ruined model does not restore a healthy start.

`bad_lr_loss.png` plots non-finite losses as 0 so Matplotlib can still draw a curve. Read the printed `nan=True` flag together with that figure. A plotted zero is a stand-in, not a real loss of zero.

```mermaid
flowchart TD
  lr[learning rate] --> step[SGD step]
  step --> mag{loss and grads finite?}
  mag -->|yes| next[continue]
  mag -->|no| stop[stop early]
  stop --> fresh[new model]
  fresh --> sane[healthy learning rate]
```

### Other sources of NaNs

An oversized learning rate is the lab’s chosen cause. Other common causes include:

- non-finite inputs
- division by a zero standard deviation during scaling
- `log` of a non-positive value
- exploding recurrent states
- mixed precision overflow

The detection habit stays the same: assert finiteness, log the gradient norm, and compare with a healthy baseline.

## Demo 3: Dead ReLU Units

`force_dead_relu` sabotages the first layer:

```python
model.fc1.bias.fill_(-12.0)
model.fc1.weight.mul_(0.05)
```

The biases sit far below zero. The weights are shrunk. For inputs on the lab’s scale, almost every pre-activation is negative, so ReLU outputs zeros.

```text
Dead ReLU fraction immediately after sabotage: 1.000
```

A representative sabotaged run:

```text
  epoch 01  train_loss=1.0993  val_acc=0.354  grad_norm=0.2433  dead_relu=1.000  nan=False
  epoch 02  train_loss=1.0990  val_acc=0.312  grad_norm=0.1529  dead_relu=1.000  nan=False
  epoch 08  train_loss=1.0991  val_acc=0.312  grad_norm=0.1832  dead_relu=1.000  nan=False
```

The loss sits near `log(3) ≈ 1.099`, the chance cross-entropy for three classes. Validation accuracy falls to 0.312. The dead fraction stays 1.000. The learning rate is healthy, and the loss is finite. The run is stalled for a different reason.

```text
ReLU'(z) = 0  when z <= 0
```

If every hidden unit is off, the first-layer weights receive little or no useful gradient through those units. The second layer sees a zero hidden vector and can only adjust its bias toward the class prior. Training cannot revive units that never leave the zero region.

```text
dead ReLU fraction
1.00 | sabotaged ********
0.55 | healthy   ********
0.00 |
     +------------------ epoch
```

The repair constructs a fresh classifier with default `Linear` initialization:

```text
Fix: re-initialize with default Linear init and a modest bias.
Dead ReLU fraction after fresh init: 0.517
  epoch 01  train_loss=0.8350  val_acc=0.906  grad_norm=0.7943  dead_relu=0.530  nan=False
  epoch 08  train_loss=0.1898  val_acc=1.000  grad_norm=0.1600  dead_relu=0.515  nan=False
```

```text
--- Checklist: dead ReLU ---
  [PASS] sabotage created dead units: dead_frac=1.000
  [PASS] stalled or weak accuracy: val_acc=0.312
  [PASS] fresh init revived units: dead_frac=0.517
  [PASS] repaired accuracy recovered: 0.312 -> 1.000
```

`dead_relu_frac.png`, `dead_relu_loss.png`, and `repaired_relu_acc.png` store the sabotage and repair curves.

```mermaid
flowchart TD
  init[initialization] --> pre[pre-activations]
  pre --> relu{many z <= 0?}
  relu -->|moderate| ok[healthy sparse ReLU]
  relu -->|almost all| dead[dead hidden layer]
  dead --> stall[loss near chance]
  stall --> fresh[fresh default init]
```

### Dead units versus healthy sparsity

ReLU networks often have many zeros. The healthy baseline lived near 0.55. The diagnostic question is whether the fraction is extreme **and** whether accuracy is stuck. A high zero fraction with rising accuracy can be ordinary sparsity. A fraction of 1.000 with chance accuracy is a dead layer.

Leaky ReLU and GELU reduce the dead-unit failure mode because they keep a nonzero slope on the negative side. The lab stays with ReLU so the failure is easy to measure.

## Worked Walkthrough of the Lab Code

Open `code/ch19_debugging_training/main.py` beside this section. `main()` builds the blob dataset, splits validation from training, and runs the four demos in order. The device helper is called with `prefer_cuda=False`, so the debugging lab stays on CPU.

### Data split

```text
train=(384, 6) val=(96, 6) classes=3
```

The first 96 shuffled rows become validation. The remaining 384 become training. Every demo that retrains uses this same split.

### Order of demos

1. Healthy baseline, 18 epochs
2. Shape mismatch, no full retrain required
3. Bad learning rate, then repair for 8 epochs
4. Dead ReLU, then repair for 8 epochs
5. Triage card

The healthy baseline is first on purpose. Without it, a dead-ReLU fraction of 0.54 would look alarming, and a gradient norm of 0.7 would have no reference.

### Figures written by the lab

- `healthy_loss.png`, `healthy_acc.png`
- `bad_lr_loss.png`, `repaired_lr_loss.png`
- `dead_relu_frac.png`, `dead_relu_loss.png`, `repaired_relu_acc.png`

## The Triage Card

The lab ends by printing the card:

```text
=== Training triage card ===
1. Print shapes of x, y, logits, and loss inputs before the first backward.
2. Assert finite loss, logits, and parameters after every epoch.
3. Log gradient global norm; sudden 10x jumps usually mean LR or scale trouble.
4. Measure dead ReLU fraction on a fixed probe batch.
5. Compare against a tiny healthy baseline before changing architecture.
6. Change one factor at a time: data contract, LR, init, then capacity.
```

```mermaid
flowchart LR
  s[shapes] --> f[finite checks]
  f --> g[grad norm]
  g --> d[dead ReLU]
  d --> b[baseline compare]
  b --> c[one change]
```

Use the card in that order. Shape bugs are cheaper to catch than architecture searches. Finite checks prevent NaN logs from wasting an afternoon. Gradient norms catch explosions before accuracy plots become meaningless. Dead-unit fractions catch silent hidden layers. The baseline tells you what healthy looks like on this dataset. Changing one factor keeps the next run interpretable.

### A practical first hour on a broken run

```text
minute 0-10   print shapes, dtypes, min/max, class counts
minute 10-20  run one batch, print loss, logits, grad norm
minute 20-30  train two epochs of a tiny baseline
minute 30-40  compare the broken run with that baseline
minute 40-60  repair one suspected cause and re-run
```

If the tiny baseline cannot learn, the dataset or the loss contract is the first suspect. If the baseline learns and the large model does not, look at learning rate, initialization, and capacity.

## Optimizer and Mode Notes

The debugging lab uses SGD so the learning-rate explosion is easy to provoke. Adam can also diverge if the rate is huge. The detection numbers change; the triage card does not.

`evaluate` calls `model.eval()`. The sandbox MLP has no dropout, so train and eval currently match. Chapter 20 adds dropout and shows why eval mode matters at inference.

`optimizer.zero_grad()` without `set_to_none=True` is used here. Either form is acceptable if it happens before backward. Mixing leftover gradients from a previous batch is a separate bug: loss becomes noisy and norms inflate. If a run looks strangely unstable, print whether `zero_grad` ran.

## Hyperparameters Worth Changing

| Name | Lab value | What you should observe |
|------|-----------|-------------------------|
| `HEALTHY_LR` | 0.05 | the reference rate |
| `BAD_LR` | 8.0 | explosion and NaNs |
| `DEAD_BIAS` | -12.0 | fully dead ReLU layer |
| `HIDDEN` | 24 | the sandbox width |
| `HEALTHY_EPOCHS` | 18 | enough for the baseline to reach 1.0 val acc |
| `BUG_EPOCHS` | 8 | enough to see stall or repair |
| seed | 42 | blob draw and initialization |

Try `BAD_LR = 0.5` as a milder explosion. Try `DEAD_BIAS = -2.0` as a partial dead-unit case. Predict the checklist marks before you run.

## Common Mistakes and Debugging Tips

**Changing architecture before printing shapes.**  
Most first failures are contract failures. Print `x`, `y`, and logits.

**Treating any dead-ReLU fraction above 0.5 as fatal.**  
The healthy baseline lived near 0.55. Look for extremes plus stalled accuracy.

**Lowering the learning rate on a model that already contains NaNs.**  
Start from a fresh initialization after an explosion.

**Plotting NaN losses as zeros and reading the plot as a successful drop.**  
The lab’s bad-LR figure uses that stand-in. Trust the printed `nan` flag.

**Keeping column labels because a previous chapter used MSE.**  
`CrossEntropyLoss` wants rank-1 class indices.

**Using float labels for class ids.**  
Cast to `int64`.

**Ignoring a 10x jump in gradient norm because accuracy has not collapsed yet.**  
The bad-LR run showed a huge norm on epoch 1, before the NaN on epoch 2.

**Measuring dead ReLU on a different batch every time.**  
Use a fixed probe batch so fractions are comparable across epochs.

**Repairing two bugs at once.**  
If you change learning rate and initialization together, you will not know which repair mattered.

**Skipping the healthy baseline because the dataset looks easy.**  
The baseline is the measuring instrument.

**Forgetting `model.eval()` during the dead-ReLU probe.**  
The helper switches to eval, measures, and restores train mode.

**Assuming a finite loss means the run is healthy.**  
The dead-ReLU demo kept a finite loss near 1.099 while accuracy sat at chance.

A short debugging checklist:

```text
1. print x and y health reports
2. assert the batch contract on the first batch
3. train the healthy baseline and save its ranges
4. if a run fails, match the symptom to shape, NaN, or dead ReLU
5. repair one cause from a fresh init
6. re-run the same checklist and require PASS marks
```

## Exercises

1. **Contract drill.** Write the expected shapes and dtypes of `xb`, `yb`, and `logits` for this lab. Then create one illegal tensor for each contract rule and confirm the assert message.

2. **Squeeze repair.** Start from `yb_bad` and produce a legal label tensor with `squeeze`. Confirm the repaired loss is finite.

3. **Learning-rate ladder.** Train with rates `0.05`, `0.5`, and `8.0`. Record the first epoch whose loss is non-finite, or write “none.”

4. **Gradient-norm alarm.** Add a print when `grad_norm` exceeds 10 times the epoch-1 healthy norm. Does the alarm fire on the bad-LR run?

5. **Partial death.** Set `DEAD_BIAS = -2.0` and measure the dead fraction before training. Does accuracy still recover within 8 epochs?

6. **Leaky repair.** Replace ReLU with LeakyReLU and repeat the sabotage. Does the dead-or-inactive fraction stay at 1.000?

7. **Probe batch.** Measure dead-ReLU fraction on the first training batch and on the validation set. How different are the two numbers on the healthy model?

8. **Baseline first.** Skip Demo 0 and interpret a dead fraction of 0.54 from the healthy run as a bug. Write the mistaken conclusion, then restore the baseline comparison.

9. **One-factor log.** Keep a three-line log for one repair: symptom, single change, result. Use the bad-LR demo as the example.

10. **Checklist marks.** Re-run the lab and copy every PASS/FAIL line. If any FAIL appears on your machine, identify which measurement moved.

## Summary

Debugging training is a comparison against a healthy baseline, using a small set of measurements. The lab’s healthy MLP drove validation accuracy from 0.677 to 1.000, kept gradient norms below 1, and lived with a dead-ReLU fraction near 0.55. Those ranges made the later failures obvious.

A batch contract caught column labels and short feature rows with readable errors. An oversized learning rate produced an astronomical loss, a huge gradient norm, and then NaNs; the repair was a fresh model and the healthy rate. A sabotaged ReLU layer produced a dead fraction of 1.000 and chance-level accuracy; the repair was a fresh default initialization.

The triage card orders the work: shapes, finiteness, gradient norms, dead units, baseline comparison, and one change at a time. Later chapters reuse the same card when models are saved, deployed, or asked to make decisions.

## Preview of Chapter 20: Save, Infer, Deploy

A healthy trained model is useful only if it can be saved, reloaded, and run on new inputs with the same preprocessing. Chapter 20 trains a tiny score network with dropout, writes a checkpoint that includes `state_dict` plus the training-set mean and standard deviation, reloads that checkpoint in eval mode, and compares batch inference with single-sample inference.

Keep the debugging habit in mind. A deployment bug is often a contract bug: forgotten standardization, a missing batch axis, or dropout left on because `eval()` was never called. Chapter 20 makes those inference contracts explicit.
