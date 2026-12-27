# Chapter 09 — Basic Deep Learning with MLPs

> Companion code: `code/ch09_deep_mlp/main.py`  
> Run from the repository root: `python -m code.ch09_deep_mlp.main`

Chapters 07 and 08 used shallow networks on tabular regression. This chapter studies the **deep multilayer perceptron** as a classifier. Depth means several hidden layers stacked in a row. Each layer mixes the previous features, and a nonlinearity lets the stack draw a curved decision boundary. Initialization, activation choice, BatchNorm, and Dropout change how easily that boundary appears and how the model behaves at evaluation time.

The companion lab uses a synthetic lantern-and-halo dataset. Class 0 sits in a central disk. Class 1 forms a surrounding ring. A linear classifier can only draw a straight cut and stalls near chance. A deep ReLU MLP can wrap the core. The generator is original to this book. The training loop is the loop you already know.

## Learning Objectives

By the end of this chapter you should be able to:

- Explain why a linear classifier fails on a radially structured two-class problem.
- Build a three-hidden-layer MLP with optional BatchNorm and Dropout.
- Compare ReLU, Tanh, Sigmoid, and GELU on the same architecture and epoch budget.
- Initialize linear layers with Xavier, Kaiming, tiny, or large schemes and measure first-hidden standard deviation.
- Describe vanishing and exploding activations as practical training failures.
- Train with BatchNorm and explain why `train()` versus `eval()` now changes the forward pass.
- Train with Dropout and measure accuracy with masks on versus masks off.
- Read a decision-surface plot and a validation-accuracy summary.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch09_deep_mlp.main
```

The script seeds with `11`, trains a sequence of classifiers, prints an accuracy summary, and writes figures under `code/ch09_deep_mlp/outputs/`.

```mermaid
flowchart LR
  data[Lantern and halo] --> lin[Linear baseline]
  data --> deep[Deep ReLU MLP]
  deep --> act[Activation sweep]
  act --> init[Init probe and stress tests]
  init --> bn[BatchNorm]
  bn --> drop[Dropout]
  drop --> plots[Surfaces and curves]
```

## Motivation: Some Boundaries Are Not Lines

A linear classifier draws a hyperplane. In two dimensions that hyperplane is a straight line. Many useful patterns are not linearly separable:

- a healthy core surrounded by a stressed ring
- a safe operating region that is an island in a plane of sensor readings
- a class defined by distance from a center

```text
halo halo halo halo halo
halo                 halo
halo     CORE CORE     halo
halo     CORE CORE     halo
halo                 halo
halo halo halo halo halo
```

No single straight cut puts every core point on one side and every halo point on the other. Depth plus nonlinearity can build a radial score from the two coordinates.

```mermaid
flowchart TD
  xy[Two coordinates] --> lin[Linear classifier]
  xy --> mlp[Deep MLP]
  lin --> line[Straight boundary]
  mlp --> curve[Curved boundary]
  line --> chance[Accuracy near 0.50]
  curve --> high[Accuracy near 1.00]
```

The lab’s linear baseline is the evidence. If the linear model already solved the task, the deep stack would be optional. On this dataset it does not.

## Core Concepts

### The lantern-and-halo table

`make_lantern_halo` draws 520 points. Half are core points with radius near `0.62`. Half are halo points with radius near `1.72`. Angles are uniform. Mild coordinate noise keeps the boundary from being a perfect circle. Labels are shuffled with the points.

```text
train X=(364, 2) y=(364,)
val   X=(156, 2) y=(156,)
class balance train: 0.50 core / 0.50 halo
```

The two features already live on similar scales, so this lab does not standardize. The interesting geometry is radial.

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

`lantern_halo_data.png` shows the two clouds. Look at that figure before reading any accuracy number. The picture is the reason depth is required.

### Linear baseline

```python
class LinearClassifier(nn.Module):
    def __init__(self, in_features=2, n_classes=2):
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)

    def forward(self, x):
        return self.linear(x)
```

The model emits two logits. `CrossEntropyLoss` trains them. Prediction is `argmax`. A seeded run printed:

```text
--- Linear classifier baseline ---
  epoch 001  train=0.8466  val=0.7502  acc=0.506
  epoch 015  train=0.6906  val=0.6994  acc=0.506
  epoch 028  train=0.6902  val=0.6985  acc=0.506
  final val accuracy=0.506
```

Accuracy stuck near one half. The loss moved a little as the model learned class balance and a weak linear trend, then stalled. `linear_surface.png` shows a straight cut through a circular problem.

```text
linear cut, cartoon

  halo | halo | halo
  halo | CORE | halo     the line cannot wrap the core
  halo | CORE | halo
```

### Depth and the DeepMLP stack

`DeepMLP` stacks three hidden layers of width 20, then a linear classifier head. Optional BatchNorm sits after each hidden linear map. Optional Dropout sits after each activation.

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
  x[2 inputs] --> h1[Hidden 20]
  h1 --> h2[Hidden 20]
  h2 --> h3[Hidden 20]
  h3 --> logits[2 logits]
```

Each hidden layer is an affine map plus a nonlinearity. Without the nonlinearity, three linear maps collapse into one linear map. Depth would add parameters and no new family of functions. The activation is what makes the stack deep in the useful sense.

A seeded deep ReLU run with Kaiming initialization printed:

```text
--- Deep MLP + ReLU + Kaiming init ---
  epoch 001  train=0.7196  val=0.5397  acc=0.756
  epoch 015  train=0.0434  val=0.0458  acc=0.981
  epoch 030  train=0.0392  val=0.0228  acc=0.994
  epoch 045  train=0.0429  val=0.0613  acc=0.974
  epoch 060  train=0.0361  val=0.0366  acc=0.994
  final val accuracy=0.994
```

By epoch 15 the curved boundary was already in place. `deep_relu_surface.png` shows a region around the origin assigned to the core and an outer region assigned to the halo.

### Activations

The lab’s `activation_layer` table holds four choices:

| Name | Sketch | Practical note |
|------|--------|----------------|
| ReLU | `max(z, 0)` | cheap, sparse, default for many MLPs |
| Tanh | smooth, range `(-1, 1)` | zero-centered, can saturate |
| Sigmoid | smooth, range `(0, 1)` | saturates, historically harder in deep stacks |
| GELU | smooth ReLU-like | common in later Transformer chapters |

```text
ReLU          Tanh           Sigmoid
    |    /        |    ___       |    ___
    |   /         |   /          |   /
    |  /          |  /           |  /
----+------    ---+------     --+------
    |             |_/            |
```

A seeded 28-epoch sweep printed:

```text
activation relu     0.974
activation tanh     1.000
activation sigmoid  0.776
activation gelu     0.968
```

ReLU used Kaiming initialization. The others used Xavier. Sigmoid lagged on this budget: saturated units pass small gradients, and the deep stack learned slowly. Tanh reached a perfect validation accuracy on this seeded draw. Rankings can move with seed and epoch budget. The durable lesson is to treat activation as a hyperparameter and to keep initialization matched to the activation family.

```mermaid
flowchart TD
  z[Pre-activation] --> relu[ReLU]
  z --> tanh[Tanh]
  z --> sig[Sigmoid]
  z --> gelu[GELU]
  relu --> h[Hidden features]
  tanh --> h
  sig --> h
  gelu --> h
```

### Initialization

Weights that start too small keep hidden activations near zero. Weights that start too large push Tanh or Sigmoid into saturation and can explode ReLU pre-activations. The lab’s `init_weights` rewrites every `nn.Linear` and zeros the bias:

| Scheme | Rule | Intended use in the lab |
|--------|------|-------------------------|
| `xavier` | Xavier uniform | Tanh, Sigmoid, GELU |
| `kaiming` | Kaiming uniform, ReLU | ReLU stacks |
| `tiny` | Normal `std=0.002` | stress test, too small |
| `large` | Normal `std=1.5` | stress test, too large |

Xavier aims to keep activation variance stable across layers for saturating or linear-like units. Kaiming adjusts the scale for ReLU, which zeros half of a symmetric input.

The untrained probe measures the standard deviation of the first hidden activation on 64 training points:

```text
tiny     hidden std=0.0017
xavier   hidden std=0.2549
kaiming  hidden std=0.9071
large    hidden std=1.2607
```

Tiny initialization produced a nearly flat hidden layer. The network still has a path to learn, and the first epochs have little signal. Large initialization produced a wide spread. On this small ReLU problem the later stress tests still recovered:

```text
tiny init           0.974
large init          0.987
```

Those recoveries happened after 28 epochs of Adam on an easy 2-D task. Deeper or narrower problems punish bad initialization more harshly. The probe is the habit to keep: print a hidden statistic before you trust a long run.

```text
hidden std near 0     -> signal collapsed
hidden std near 1     -> usable spread on this lab
hidden std huge       -> risk of saturation or explosion
```

```mermaid
flowchart TD
  init[Initialize Linear weights] --> probe[Forward a probe batch]
  probe --> std[Measure hidden std]
  std --> ok{Spread usable?}
  ok -->|yes| train[Train]
  ok -->|no| change[Change scheme or scale]
```

A seeded large-init log started with a huge loss:

```text
--- Init stress test: large ---
  epoch 001  train=44.3924  val=18.0377  acc=0.513
  epoch 015  train=0.3410  val=0.2125  acc=0.968
  epoch 028  train=0.1422  val=0.1619  acc=0.987
```

Epoch 1 accuracy was near chance and the loss was enormous. Later epochs recovered. A training log that starts with a wild loss is a reason to inspect initialization.

### BatchNorm

`nn.BatchNorm1d(width)` normalizes each hidden channel across the batch, then applies a learned scale and shift. During training it uses batch statistics and updates running mean and variance. During evaluation it uses those running statistics.

```text
train:  normalize with the current batch, update running stats
eval:   normalize with the stored running stats
```

That is why `model.train()` and `model.eval()` are mandatory once BatchNorm is in the stack. The lab inserts BatchNorm after each hidden linear map and before the activation.

A seeded BatchNorm run printed:

```text
--- Deep MLP + BatchNorm ---
  epoch 001  train=0.3494  val=0.5171  acc=0.744
  epoch 015  train=0.1532  val=0.0558  acc=0.987
  epoch 028  train=0.1018  val=0.0647  acc=0.974
  final val accuracy=0.974
```

On this small, well-scaled 2-D problem, BatchNorm was optional. The deep ReLU model already reached high accuracy. BatchNorm earns its keep more clearly when layers are deeper, batches are larger, or activations drift. The lab still includes it so you can see the module in a working stack and so `eval()` becomes a real requirement.

```mermaid
flowchart LR
  lin[Linear] --> bn[BatchNorm1d]
  bn --> act[Activation]
  act --> next[Next layer]
```

BatchNorm’s batch dependence means a batch of size 1 is a poor training batch. The lab uses batch size 32.

### Dropout

`nn.Dropout(p)` zeros a random subset of activations during training and scales the survivors so the expected value stays similar. During evaluation it becomes the identity.

```text
train:  random mask, keep probability 1-p
eval:   pass activations through unchanged
```

The lab uses `dropout_p=0.35`. A seeded run printed:

```text
--- Deep MLP + Dropout p=0.35 ---
  epoch 001  train=0.9063  val=0.5652  acc=0.571
  epoch 015  train=0.1965  val=0.0877  acc=0.981
  epoch 028  train=0.1056  val=0.0360  acc=1.000
  final val accuracy=1.000
Dropout train acc with masks on=0.970  eval mode=0.970
```

On this run, train accuracy with masks on and eval-mode train accuracy both printed `0.970`. Dropout still changes the forward pass; the two numbers can differ on other seeds. The measurement exists so you remember to set the mode before you quote a score.

```mermaid
flowchart TD
  h[Hidden activations] --> mode{model.train?}
  mode -->|yes| mask[Apply random dropout mask]
  mode -->|no| ident[Identity]
  mask --> next[Next layer]
  ident --> next
```

Dropout is a regularizer. Chapter 10 studies overfitting on a tiny noisy training set, where that kind of noise injection matters more. Here the lantern table is large enough and clean enough that Dropout mainly teaches the train/eval distinction.

### Decision surfaces

`plot_decision_surface` builds a 220-by-220 grid over the validation range, predicts a class at every grid point, and draws filled contours under the validation scatter. The linear surface is a half-plane. The deep ReLU surface wraps the core.

```text
deep surface, cartoon

  111111111111
  111000000111
  110000000011
  111000000111
  111111111111
```

Read the surface together with accuracy. A high accuracy with a jagged surface that chases noise is a Chapter 10 warning. On this lab the deep surface should look like a disk.

## Worked Example: Walking Through the Lab

Open `code/ch09_deep_mlp/main.py` beside this section.

### Step 1 — data and baseline

`main` seeds, builds the lantern table, splits 70 / 30, prints shapes and class balance, and writes the scatter plot. The training loader shuffles batches of 32. The linear baseline trains for `COMPARE_EPOCHS = 28`.

### Step 2 — deep ReLU reference

The reference deep model uses ReLU, no BatchNorm, no Dropout, Kaiming init, and `EPOCHS = 60`. This is the long run that shows the curved boundary clearly.

### Step 3 — activation sweep

Four fresh models train for 28 epochs. ReLU gets Kaiming. The others get Xavier. Each run prints its own log and stores validation accuracy.

### Step 4 — initialization probe and stress tests

Four schemes are probed without training. Then tiny and large schemes train for 28 epochs. Compare the probe stds with the first-epoch losses.

### Step 5 — BatchNorm and Dropout

Each variant trains for 28 epochs from a fresh Kaiming initialization. After the summary, the Dropout model is scored on the training set in train mode and in eval mode.

### Step 6 — summary and figures

A seeded summary printed:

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

| File | What it shows |
|------|----------------|
| `lantern_halo_data.png` | the two classes |
| `linear_loss.png` | linear baseline val cross-entropy |
| `deep_relu_loss.png` | deep ReLU val cross-entropy |
| `batchnorm_loss.png` | BatchNorm val cross-entropy |
| `dropout_loss.png` | Dropout val cross-entropy |
| `linear_surface.png` | straight decision surface |
| `deep_relu_surface.png` | curved deep ReLU surface |
| `batchnorm_surface.png` | BatchNorm decision surface |

### Shape journal

```text
batch x            (32, 2)
after first Linear (32, 20)
after activation   (32, 20)
logits             (32, 2)
labels             (32,) int64
```

`CrossEntropyLoss` wants those integer labels. The two logits stay unnormalized.

## How a Deep Stack Builds a Radial Score

The halo task is almost a function of radius. A useful hidden unit can fire when `|x0|` is large, another when `|x1|` is large, and a later layer can combine those responses into “far from the origin.” ReLU makes those pieces easy to sketch: a unit with weights near `(1, 0)` and a negative bias fires on the right half-plane; another fires on the left; later units mix them.

```text
layer 1: half-plane detectors
layer 2: corners and bands
layer 3: a ring-like score
head:    core versus halo logits
```

```mermaid
flowchart LR
  xy[x0, x1] --> half[Half-plane ReLUs]
  half --> combo[Combinations]
  combo --> ring[Radial score]
  ring --> cls[Two logits]
```

You do not need to hand-design those units. Training discovers them when the architecture can represent them and the initialization lets gradients flow. The linear baseline cannot represent them, which is why its surface stays a straight cut.

A two-layer mental picture is enough for this chapter. You will not extract a clean radius formula from the trained weights. The decision-surface plot is the practical inspection tool.

## Train Mode, Eval Mode, and Quoted Accuracy

Chapter 05 already switched modes. This chapter is where the switch changes the numbers.

```text
accuracy()            calls model.eval(), then argmax
accuracy_train_mode() leaves Dropout masks active
```

Validation logs inside `train_classifier` call `model.eval()` before computing validation loss, then `accuracy` also sets eval mode. After the summary, the lab deliberately scores the Dropout model on training rows with masks on and with masks off. Copy that pair whenever a stochastic regularizer is present.

BatchNorm adds a second reason. In train mode, a validation batch would be normalized with its own mean and variance, so the score would depend on batch composition. In eval mode, the running averages collected during training are used. The lab’s `evaluate`-style helpers must keep `model.eval()`.

```mermaid
flowchart TD
  score[Need a quoted accuracy] --> eval[model.eval]
  eval --> nograd[no_grad]
  nograd --> fwd[forward]
  fwd --> argmax[argmax logits]
```

## What the Loss Curves Add to Accuracy

Accuracy is a thresholded metric. Cross-entropy watches confidence. The deep ReLU log showed validation accuracy `0.981` at epoch 15 and `0.994` at epoch 30, while validation loss continued to move. A model can keep the same argmax labels and still become more or less confident. Plot both. Chapter 10 will use validation **loss** for early stopping for that reason.

```text
acc high, loss still falling   -> labels stable, confidence improving
acc high, loss rising          -> same labels, worse confidence or new mistakes
acc stuck at 0.50              -> look at the surface; the model may be linear
```

## Common Mistakes

**Stacking linear layers with no activation.**  
The composition is still linear. The halo task will stall near chance.

**Judging the linear baseline after one epoch.**  
Give it the same budget as the comparison runs. On this lab it stays near 0.50 even after 28 epochs.

**Using Sigmoid in a deep stack and keeping a ReLU learning-rate habit.**  
Saturated sigmoids slow learning. Watch the first-epoch loss and the hidden std.

**Leaving default init after you changed activation.**  
Match Kaiming with ReLU and Xavier with Tanh-like units, or at least measure hidden std.

**Evaluating BatchNorm or Dropout in train mode.**  
Validation accuracy then depends on batch statistics or random masks. Call `model.eval()`.

**Training the next epoch without `model.train()`.**  
After evaluation, switch back or Dropout and BatchNorm stay frozen in eval behavior.

**Tiny batches with BatchNorm.**  
Channel statistics from one or two rows are noisy. Keep a reasonable batch size.

**Reading a recovered large-init run as proof that init does not matter.**  
Epoch 1 loss was `44`. A harder task may not recover.

**Comparing activation scores from different epoch budgets.**  
The lab’s deep ReLU reference uses 60 epochs. The sweep uses 28. Read each block against its own budget.

**Forgetting the linear baseline plot.**  
Accuracy 0.506 is the number. The straight surface is the picture that explains the number.

A short audit:

```text
1. plot the two classes
2. train the linear baseline
3. confirm the deep model uses activations
4. print first-hidden std after init
5. model.train() while updating
6. model.eval() while scoring
7. plot the decision surface
```

## Exercises

1. **Radius feature.** Add a third input `sqrt(x0^2 + x1^2)` and retrain the linear baseline. Does accuracy leave 0.50? What does that say about feature engineering versus depth?

2. **No activation.** Replace every activation in `DeepMLP` with `nn.Identity()`. Record validation accuracy.

3. **Width 4.** Set `HIDDEN_WIDTH = 4` and retrain the deep ReLU model for 60 epochs. Does the surface still wrap the core?

4. **Sigmoid budget.** Train the Sigmoid model for 60 epochs. Does accuracy catch the ReLU sweep?

5. **Init probe after training.** Measure first-hidden std on the trained deep ReLU model. How did the spread change from the untrained Kaiming probe?

6. **Dropout p.** Train with `dropout_p=0.0`, `0.35`, and `0.7`. Record validation accuracy at 28 epochs.

7. **Eval-mode bug.** Score the BatchNorm model with `model.train()` still active, several times. Do the accuracies wobble?

8. **Decision grid.** Change the mesh from 220 to 40 and replot. What visual artifact appears?

9. **Learning rate.** Train the deep ReLU model with `LEARNING_RATE = 0.001` and `0.05`. Record epoch-28 accuracy.

10. **Parameter count.** Count parameters of `DeepMLP` with width 20, no BatchNorm, no Dropout. Confirm with a short script.

11. **Class swap.** Relabel core as 1 and halo as 0. Does the deep model still reach high accuracy?

12. **Surface journal.** For the linear, deep ReLU, and BatchNorm surfaces, write one sentence describing the boundary you see.

## Summary

A deep MLP stacks affine maps and nonlinearities. Without the nonlinearities, depth collapses to a linear model. The lantern-and-halo lab made that concrete: the linear baseline sat at validation accuracy `0.506`, and the deep ReLU model reached `0.994` with a disk-shaped decision surface.

Activations and initialization control how signals travel through the stack. The seeded sweep favored Tanh and ReLU over Sigmoid on a 28-epoch budget. Tiny initialization collapsed first-hidden std to `0.0017`. Large initialization started with a huge loss and later recovered on this easy task. BatchNorm and Dropout change the forward pass between `train()` and `eval()`. Quote scores only in eval mode.

Chapter 10 keeps deep classifiers and asks what happens when capacity is high and the training set is small and noisy.

## Preview of Chapter 10: Regularization and Model Selection

Chapter 10 trains a wide MLP on a tiny two-moons set. Training accuracy can reach 1.0 while validation loss rises. You will watch that overfitting curve, restore an early-stopping checkpoint, add weight decay, compare a tiny MLP, and search a small grid of learning rates and decay values. Validation chooses. Test reports once.

```mermaid
flowchart LR
  deep[Chapter 09 deep MLP] --> over[High capacity, small data]
  over --> stop[Early stopping]
  over --> decay[Weight decay]
  stop --> search[Hyperparameter search]
  decay --> search
```

Keep `model.eval()` and the validation curve. Chapter 10’s early-stopping rule is the Chapter 05 checkpoint rule, applied to a model that can memorize.
