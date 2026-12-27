# Chapter 13 — Transfer Learning

> Companion lab: `code/ch13_transfer_learning/main.py`  
> Run from the repository root: `python -m code.ch13_transfer_learning.main`

Training a convolutional network from scratch is the right move when you have many labeled images. Many real projects have the opposite budget: a useful task, a small labeled set, and a need to start from something better than random filters. Transfer learning reuses a backbone trained on a source task, then adapts a head, and sometimes the backbone, to a target task.

This chapter keeps that story fully local. The lab trains a tiny CNN on synthetic source shapes, saves the backbone weights to disk, and treats those weights as "pretrained." No internet download is required. You then compare three target-task recipes: train from scratch, freeze the backbone and train a new head, and unfreeze for fine-tuning.

## Learning Objectives

After this chapter you should be able to:

- Separate a backbone (feature trunk) from a head (task-specific classifier)
- Explain why source features can help a related target task with few labels
- Freeze parameters with `requires_grad = False` and train only the head
- Fine-tune an unfrozen backbone with a smaller learning rate on the trunk
- Save and load a local `state_dict` as a stand-in for a public pretrained checkpoint
- Read the Chapter 13 comparison of scratch, frozen, and fine-tune runs

## Source Task, Target Task, Backbone, Head

Transfer learning needs two tasks.

- **Source task.** A task with enough labels to train a useful trunk. In the lab: classify horizontal bars, vertical bars, crosses, and blobs.
- **Target task.** The task you actually care about, often with fewer labels. In the lab: classify diagonals, rings, and checkerboards, with 12 training images per class.

The network is split in two:

```text
image -> [ backbone / trunk ] -> feature vector -> [ head ] -> class logits
```

The backbone is the convolutional part. The head is the small classifier that sits on the features. Transfer learning usually keeps the backbone, replaces the head, and decides whether the backbone stays frozen.

```mermaid
flowchart LR
  srcData[Source shapes with many labels] --> srcTrain[Train backbone plus source head]
  srcTrain --> save[Save backbone weights]
  save --> load[Load backbone into a new net]
  tgtData[Target shapes with few labels] --> recipes[Scratch / freeze / fine-tune]
  load --> recipes
  recipes --> scores[Compare early and final target scores]
```

Public vision models are trained on large photo collections. This lab simulates that situation at classroom scale: the source run is the "pretraining job," and `outputs/pretrained_backbone.pt` is the checkpoint.

## Why Features Transfer

Early convolutional filters often respond to edges, bars, and simple contrasts. Those patterns appear in many visual tasks. A backbone that already separates horizontal and vertical strokes has a head start on diagonals and rings, because those new shapes are still made of local strokes.

```text
source filters                 target shapes
--------------                 -------------
horizontal edge                diagonal uses angled edges
vertical edge                  ring uses curved edge pieces
corner / blob                  checker uses repeated edges
```

Transfer is a bet that the source and target share useful intermediate features. The bet is stronger when:

- Both tasks are images of similar scale and contrast
- The source backbone actually learned, rather than staying near chance
- The target set is too small to discover those filters reliably from scratch

The bet is weaker when the target is unrelated: spectrograms versus handwriting, or medical scans with a completely different intensity convention. In that case a frozen photo backbone may help little, and fine-tuning or a from-scratch model may be better.

```mermaid
flowchart TD
  pair[Source and target tasks] --> similar{Do they share local patterns?}
  similar -->|yes, few target labels| freezeFirst[Try a frozen backbone plus new head]
  similar -->|yes, more target labels| finetune[Fine-tune with a small backbone lr]
  similar -->|no| scratch[Train from scratch or choose a closer source]
  freezeFirst --> measure[Measure validation accuracy]
  finetune --> measure
  scratch --> measure
```

## Three Recipes

### 1. Train from scratch

Initialize a new backbone and a new head at random. Train everything on the target labels.

```text
random backbone + random head -> train all weights on target data
```

This is the baseline. With 36 target training images, the scratch model must discover edges and class boundaries from a tiny sample. It can still succeed on an easy synthetic set if you give it enough epochs. The interesting comparison is how quickly it gets there.

### 2. Freeze the backbone, train the head

Load the source backbone. Set `requires_grad = False` on every backbone parameter. Replace the head with a new classifier for the target classes. Train only the head.

```text
pretrained backbone [frozen] + new head [trainable]
```

The backbone becomes a fixed feature extractor. Each target image is mapped to a 256-dimensional vector, and the head learns a linear-plus-ReLU classifier on those vectors. This is the cheapest transfer recipe. It shines when the source features already separate the target classes.

```text
epoch 1, frozen head: validation accuracy can jump well above chance
because the features are already useful
```

### 3. Unfreeze and fine-tune

Load the same backbone, leave it trainable, and train backbone plus head on the target set. Use a smaller learning rate on the backbone than on the head.

```text
pretrained backbone [trainable, small lr] + new head [trainable, larger lr]
```

Fine-tuning lets the trunk adapt to target statistics: different shapes, heavier noise, new class geometry. The smaller backbone learning rate protects the source features from being overwritten in the first noisy steps.

```mermaid
flowchart TB
  ckpt[Local pretrained backbone] --> freeze[Freeze recipe]
  ckpt --> ft[Fine-tune recipe]
  rand[Random weights] --> scratch[Scratch recipe]
  freeze --> headOnly[Update head only]
  ft --> both[Update head and backbone]
  scratch --> allRandom[Update all random weights]
```

| Recipe | Backbone start | Backbone updates | Head start | Typical use |
|--------|----------------|------------------|------------|-------------|
| Scratch | random | yes | random | enough target labels, or a distant task |
| Frozen head | source | no | random | very few target labels, related task |
| Fine-tune | source | yes, small lr | random | related task, enough labels to adapt safely |

## Freezing in PyTorch

A parameter with `requires_grad = False` still participates in the forward pass. Autograd simply does not accumulate a gradient for it, and the optimizer should not step it.

```python
for param in model.backbone.parameters():
    param.requires_grad = False

optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-2,
)
```

The lab counts trainable parameters and prints them. A representative frozen run reports fewer trainable parameters than the scratch or fine-tune runs, because the convolutional trunk is locked.

Two details matter:

- Put the model in `train()` or `eval()` as usual. Freezing is about gradients, not about the train/eval flag.
- If the backbone contains batch-norm, frozen transfer sometimes also freezes batch-norm running statistics. This lab's tiny backbone uses convolution, ReLU, and pooling only, so that extra rule does not appear yet.

```text
forward:   image -> frozen convs -> features -> head -> logits
backward:  loss -> head gradients only
step:      head weights change; backbone weights stay put
```

## Saving a Local Pretrained Backbone

The lab trains the source model, then saves only the backbone:

```python
torch.save(source_model.backbone.state_dict(), "pretrained_backbone.pt")
```

Later:

```python
backbone = TinyBackbone()
backbone.load_state_dict(torch.load(path, map_location=device, weights_only=True))
```

`state_dict` is a dictionary of named tensors. Saving the backbone alone makes the transfer step obvious: the source head is discarded, because the target task has a different class count.

```text
source net
  backbone  ---- saved ----> pretrained_backbone.pt
  source head (4 classes)    discarded

target net
  backbone  <--- loaded ---- pretrained_backbone.pt
  target head (3 classes)    newly initialized
```

This is the same mechanical pattern used with public checkpoints. The difference is provenance: here you watched the source training happen, so "pretrained" is not a magic word. It means "already trained on a related task in this lab."

## Learning Rates for Fine-Tuning

If the head is random and the backbone is pretrained, they start in different conditions. A large learning rate on the backbone can destroy useful filters before the head has learned to read them.

A common pattern:

```text
head lr      = 1e-3
backbone lr  = 2e-4     # smaller, because the trunk is already useful
```

PyTorch parameter groups express that split:

```python
optimizer = torch.optim.Adam(
    [
        {"params": model.backbone.parameters(), "lr": 2e-4},
        {"params": model.head.parameters(), "lr": 1e-3},
    ]
)
```

The frozen recipe can use a larger head learning rate, such as `1e-2`, because only the new head is moving.

```mermaid
sequenceDiagram
  participant Head as New head
  participant Trunk as Pretrained trunk
  Head->>Head: random, needs larger steps
  Trunk->>Trunk: already structured, needs smaller steps
  Head->>Trunk: after the head is competent, trunk can adapt slowly
```

Some projects train the head alone for a few epochs, then unfreeze. That staged schedule is a cousin of the lab's two transfer recipes: frozen first, fine-tune second.

## The Lab's Source and Target Pictures

Source classes, many labels:

```text
hbar     vbar     cross     blob
----      |        -+-      ****
----      |         |      ******
----      |        -+-      ****
```

Target classes, few labels:

```text
diag        ring       checker
    /      ****        # # # #
   /      **  **       # # # #
  /        ****        # # # #
```

The target generator uses heavier noise (`0.16` versus `0.10` on the source). The training set has 12 images per class, 36 in total. Validation has 60 images. Test has 90.

```text
source train: 90 per class, 4 classes
target train: 12 per class, 3 classes
```

That imbalance is the point. Pretraining spends labels where they are plentiful. Transfer spends the scarce target labels on the new head, and optionally on gentle trunk updates.

```mermaid
flowchart LR
  src[Source: 360 labeled shapes] --> trunk[Train TinyBackbone]
  trunk --> feat[Edge-like features]
  feat --> tgt[Target: 36 labeled shapes]
  tgt --> head[Learn a 3-class head]
```

## What the Comparison Should Show

On this toy problem, final test accuracy can saturate if you train long enough. The lab therefore trains the target recipes for 12 epochs and reports:

- held-out test accuracy
- validation accuracy after epoch 1
- validation accuracy after epoch 5
- the first epoch that reached validation accuracy 0.90

A representative run:

```text
mode          test   val@1   val@5  epoch>=0.90
scratch      0.922   0.333   0.767  8
frozen       1.000   1.000   1.000  1
finetune     1.000   0.900   1.000  1
```

Read the table as a sample-efficiency result:

- Scratch starts at chance (`0.333` on three classes) and needs several epochs to climb.
- The frozen head is already perfect on validation after the first epoch. The source features made the new classes easy to separate.
- Fine-tuning starts high (`0.900` at epoch 1) and reaches the 0.90 bar immediately, while still allowing the trunk to move.

```text
val accuracy
  1.0 |  frozen ************************
      |  fine-tune   *******************
      |  scratch           *************
  0.5 |  scratch      ****
      |  scratch  ****
  0.3 |  scratch *
      +-------------------------------- epoch
        1    3    5    8    12
```

If your run differs in the last decimals, keep the same reading order: early validation accuracy first, final test accuracy second. Transfer learning is often a story about reaching a useful model with fewer labels and fewer updates.

## The Chapter 13 Lab, Step by Step

The script is `code/ch13_transfer_learning/main.py`. It uses the Chapter 01 path pattern, `set_seed`, `get_device`, and `plot_curve`.

### Step 1: source training

`TinyBackbone` is two conv-pool blocks ending in a flatten to 256 features. `TransferNet` attaches a small MLP head. The source head has four outputs. After 12 epochs the lab prints source validation accuracy, saves `source_val_acc.png`, and writes `pretrained_backbone.pt`.

A representative source line:

```text
source val acc=0.948
saved in-lab pretrained backbone to .../pretrained_backbone.pt
```

If source accuracy were near chance, transfer would have nothing useful to reuse. Always check the source run before interpreting the target comparison.

### Step 2: target data

The lab draws diagonals, rings, and checkers, saves a grid, and builds loaders. It prints the tiny training size so the few-label setting stays visible.

### Step 3a: scratch

`set_seed(7)` starts a new random backbone and a 3-class head. All 9571 parameters are trainable. The run is the baseline.

### Step 3b: frozen head

A fresh `TinyBackbone` loads the local checkpoint. `set_backbone_trainable(..., False)` locks the trunk. The new head trains with `lr=1e-2`. Trainable parameter count drops because the convolutions are frozen.

### Step 3c: fine-tune

The checkpoint is loaded again. The trunk is trainable. Adam receives two parameter groups: backbone `2e-4`, head `1e-3`.

### Step 4: comparison plot

`transfer_compare.png` overlays the three validation-accuracy curves. The frozen and fine-tune curves should rise earlier than scratch.

```text
outputs/
  source_shapes.png
  source_val_acc.png
  pretrained_backbone.pt
  target_shapes.png
  transfer_compare.png
```

## What the Backbone Actually Hands to the Head

After the source run, the backbone maps a 16 x 16 image to 256 numbers. Those numbers are not class labels. They are coordinates in a feature space. The source head learned a 4-class split of that space. The target head learns a 3-class split of the same space, or of a gently adapted version of it.

```text
source feature space                 target feature space
      blob                                 ring
     ****                                 ****
hbar ----     cross                      checker
     vbar                                  diag
```

If the source training worked, images with similar strokes land in related regions. A diagonal is not a horizontal bar, but both are thin bright strokes on a dark field. A frozen linear-plus-ReLU head can often separate the new classes because the hard work of stroke detection is already done.

A random backbone also produces 256 numbers. Those numbers are not organized. The scratch recipe must organize them and learn the head at the same time, using only 36 labeled target images.

```mermaid
flowchart TD
  img[Target image] --> frozen[Frozen pretrained backbone]
  img --> random[Random backbone]
  frozen --> good[Structured 256-vector]
  random --> weak[Unstructured 256-vector]
  good --> head1[Head learns quickly]
  weak --> head2[Head and trunk must learn together]
```

This is also why a failed source run poisons transfer. If the saved backbone never left chance, "pretrained" features are just a different random projection. Always print source validation accuracy before you celebrate a frozen-head result.

## A Protocol You Can Reuse

Write this protocol in your lab notes and reuse it whenever you compare transfer recipes.

```text
1. Define source and target tasks, including class names.
2. Train the source model and record source validation accuracy.
3. Save the backbone state_dict only.
4. Build the target splits and freeze them.
5. Train scratch, frozen, and fine-tune with the same target budget.
6. Reset the seed before each target recipe.
7. Record val@1, val@5, epoch-to-0.90, and test accuracy.
8. Choose with validation curves, then report test once.
9. Inspect a few target mistakes if one recipe lags.
```

```text
comparison sheet
----------------
source val acc:     ______
scratch  val@1 / test: ______ / ______
frozen   val@1 / test: ______ / ______
finetune val@1 / test: ______ / ______
winner on validation: ______
```

The sheet keeps the experiment honest. It also stops a common slide: looking at test accuracy after every recipe tweak until the number looks good.

## Label Budget Intuition

Transfer learning is most valuable when target labels are expensive.

```text
target labels per class     likely useful recipe
-----------------------     --------------------
a handful                   frozen head
dozens                      frozen head or light fine-tune
hundreds to thousands       fine-tune, sometimes scratch
very large                  scratch can match transfer
```

The lab sits in the "dozens" row, actually closer to a handful: 12 training images per class. That is why epoch-1 accuracy is so informative. A frozen head that already works after one pass over 36 images has demonstrated reuse. A scratch model that needs eight epochs to reach 0.90 has demonstrated the cost of starting from random filters.

If you later have thousands of target images, rerun the comparison. Transfer may still win on speed, while final accuracy gaps shrink.

## When to Choose Which Recipe

```text
few target labels, related images     -> frozen head first
more target labels, related images    -> fine-tune with small backbone lr
many target labels, or distant task   -> scratch is a fair competitor
source model never learned            -> fix pretraining before transferring
```

```mermaid
flowchart TD
  start[New target task] --> labels{How many target labels?}
  labels -->|very few| frozen[Frozen backbone plus new head]
  labels -->|moderate| ft[Fine-tune]
  labels -->|many| either[Fine-tune or scratch]
  frozen --> val[Compare on validation]
  ft --> val
  either --> val
  val --> pick[Keep the recipe that wins on validation]
```

The lab does not search those choices automatically. It shows the three curves so you can practice the comparison. In a real project, the choice still belongs on a validation split, as in Chapter 10.

## Relationship to Public Pretrained Models

Later, you may load a backbone trained on a large photo collection. The steps stay the same:

1. Create the same architecture that the checkpoint expects
2. Load the weights
3. Replace the head to match your class count
4. Freeze or fine-tune
5. Normalize inputs the way the source model expects

This lab skips the download and the large architecture so the mechanism stays visible. The synthetic source task is small, but the engineering pattern is the real one: checkpoint in, new head on, compare freeze versus fine-tune.

Input normalization is the detail most often missed with public models. A backbone trained on standardized RGB photos expects that same scaling. The lab's source and target images are both generated in `[0, 1]` grayscale, so the local checkpoint and the target loader already agree.

## Inspecting One Target Batch After Loading

A useful smoke test after `load_state_dict` is to run one target batch through the frozen backbone and confirm three facts:

```text
1. The checkpoint loaded without missing-key errors.
2. Feature vectors are finite: no NaN, no Inf.
3. Two different target classes do not produce identical features.
```

```python
model.eval()
with torch.no_grad():
    feats = model.backbone(xb.to(device))
print(feats.shape)          # expect N x 256
print(torch.isfinite(feats).all())
print(feats.std(dim=0).mean())
```

If the standard deviation across the batch is near zero, the backbone is collapsing every image to the same code. That can happen with a broken load or an untrained trunk. If the load raised a key error, the architecture and the checkpoint do not match.

```text
healthy load                 broken load
------------                 -----------
feats shape N x 256          missing keys / size mismatch
finite values                NaNs after a bad save
class means differ           every image maps to one vector
```

This check takes seconds and saves a long, confusing target run.

## Common Mistakes

**Calling random ImageNet-shaped code without loading weights.** An architecture name is not a pretrained model. The weights are the transfer.

**Forgetting to replace the head.** A 4-class source head cannot emit 3 target logits without a shape error, and even a matching class count would still be the wrong label set.

**Leaving frozen parameters in the optimizer by accident.** It is safer to pass only `requires_grad=True` parameters, as the lab does.

**Using the same large learning rate on a pretrained trunk.** Fine-tuning can collapse into a worse model than the frozen head.

**Evaluating transfer on the source task.** The question is target performance.

**Skipping the scratch baseline.** Without scratch, you cannot tell whether transfer helped.

**Training the source model on target labels.** That leaks the target task into "pretraining."

**Downloading a checkpoint when the assignment is to simulate locally.** This lab's contract is an in-lab backbone.

**Comparing recipes with different epoch budgets or seeds by accident.** The lab resets `set_seed(7)` before each target recipe.

**Judging only final accuracy on an easy toy set.** Also read epoch-1 validation accuracy and the epoch that first reached 0.90.

**Mismatched preprocessing.** Source and target pipelines must agree on size, channels, and scaling.

## Exercises

1. **Parameter count.** Print trainable parameters for all three recipes by hand from the architecture. Match the lab's printed counts.

2. **Head-only learning rate.** Train the frozen recipe with head `lr=1e-3` instead of `1e-2`. Does epoch-1 validation accuracy change?

3. **Backbone learning rate.** Fine-tune with backbone `lr=1e-3`, matching the head. Does the early curve get worse?

4. **Fewer labels.** Cut the target training set to 4 images per class. Which recipe degrades most?

5. **Heavier noise.** Raise target `noise_std` to 0.28. Does the frozen head still beat scratch at epoch 5?

6. **Scratch longer.** Train the scratch model for 25 epochs. Can it catch the transfer recipes on final test accuracy? What does that say about sample efficiency versus eventual fit?

7. **Source failure.** Train the source model for only 1 epoch, save that weak backbone, and repeat transfer. What happens to the frozen head?

8. **Feature visualization.** Pass one target image through the frozen backbone and print the 256-vector's mean and max. Compare with a random backbone.

9. **Staged fine-tune.** Freeze for 4 epochs, then unfreeze with a small backbone lr. Plot validation accuracy and compare with the three lab recipes.

10. **New target class.** Add a fourth target class, a filled square. Replace the head and report the comparison table again.

## Mini Reference: Freeze, Load, Fine-Tune

```python
# freeze
for p in model.backbone.parameters():
    p.requires_grad = False

# load local pretrained trunk
model.backbone.load_state_dict(
    torch.load("pretrained_backbone.pt", map_location=device, weights_only=True)
)

# fine-tune with two learning rates
opt = torch.optim.Adam(
    [
        {"params": model.backbone.parameters(), "lr": 2e-4},
        {"params": model.head.parameters(), "lr": 1e-3},
    ]
)
```

```text
source: train trunk + 4-class head
save:   trunk only
target: load trunk + new 3-class head
compare: scratch vs frozen vs fine-tune
```

## Summary

- Transfer learning reuses a backbone trained on a source task and adapts a head to a target task.
- This lab pretrains locally on synthetic shapes and saves `pretrained_backbone.pt`. No internet download is required.
- A frozen backbone is a fixed feature extractor. A new head can learn quickly when those features already separate the target classes.
- Fine-tuning unfreezes the trunk and usually needs a smaller backbone learning rate.
- Always keep a scratch baseline, check that the source model actually learned, and compare early target accuracy when final accuracy saturates.
- The Chapter 13 lab prints test accuracy, validation accuracy at epochs 1 and 5, and the first epoch that reached 0.90, so the freeze/unfreeze comparison stays visible.

## Next Chapter

Images are one structured input. Sequences are another: text, sensor traces, and time series. Chapter 14 introduces recurrent networks that carry a hidden state from step to step.

Continue with [Chapter 14 — Recurrent Neural Networks](14-rnn.md).
