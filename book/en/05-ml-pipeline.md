# Chapter 05 — Machine Learning Training and Test Pipeline

> Companion code: `code/ch05_ml_pipeline/main.py`  
> Run from the repository root: `python -m code.ch05_ml_pipeline.main`

Chapter 04 prepared a table: split first, scale with training statistics, wrap rows so a loader can emit minibatches. This chapter turns those minibatches into a complete training system. The model becomes an `nn.Module`. The loss becomes `CrossEntropyLoss`. The update becomes an optimizer step. Validation loss decides which weights to keep. The test loader stays closed until that choice is frozen.

The companion lab trains a small classifier on synthetic greenhouse readings. Each row has six numeric features. Each label is one of three climate-stress classes. The generator is original to this book. The pipeline is the part you will reuse for every later architecture.

## Learning Objectives

By the end of this chapter you should be able to:

- Assemble a train / validation / test split, a train-only standardizer, and three `DataLoader` objects with the correct shuffle flags.
- Define a classifier as an `nn.Module` whose `forward` returns class logits.
- Count parameters and relate that count to the layer widths.
- Write `train_one_epoch` with `model.train()`, gradient clearing, backward, and an optimizer step.
- Write `evaluate` with `model.eval()`, `torch.no_grad()`, and sample-weighted averages of loss and accuracy.
- Log epoch metrics and save a checkpoint whenever validation loss improves.
- Restore the best checkpoint into a fresh model and score the held-out test loader once.
- Read training and validation curves together and recognize a widening gap as a warning.
- Explain why the test score is reported after restore.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch05_ml_pipeline.main
```

The script seeds the run, selects a device, trains for 35 epochs, writes a checkpoint and three figures under `code/ch05_ml_pipeline/outputs/`, and prints a final test score. Read the console next to this chapter.

```mermaid
flowchart LR
  data[Greenhouse table] --> split[Split and train-only scale]
  split --> loaders[Three DataLoaders]
  loaders --> train[Epoch loop]
  train --> ckpt[Save best val checkpoint]
  ckpt --> restore[Restore best weights]
  restore --> test[Score test once]
  train --> plots[Loss and accuracy curves]
```

## Motivation: A Loop Is Not Yet a Pipeline

Chapter 03 already trained a two-parameter line. That loop computed a prediction, a loss, a backward pass, and a manual update. A usable project needs more than that loop:

1. Data must arrive in minibatches, with training shuffled and evaluation stable.
2. The model must be a named object whose parameters an optimizer can find.
3. Validation must run without updating weights.
4. The best validation snapshot must survive later epochs that overfit.
5. The test portion must be scored with that snapshot.

```text
Chapter 03 loop                 Chapter 05 pipeline
----------------                -------------------
full-batch tensors              Dataset + DataLoader
manual parameters               nn.Module parameters
manual SGD                      torch.optim
one training curve              train and val curves
no checkpoint                   best-val checkpoint
no held-out test protocol       restore, then test once
```

```mermaid
flowchart TD
  batch[Minibatch] --> fwd[model forward]
  fwd --> loss[loss]
  loss --> bwd[backward]
  bwd --> step[optimizer step]
  step --> batch
  epoch[End of epoch] --> val[evaluate val loader]
  val --> better{val loss improved?}
  better -->|yes| save[save checkpoint]
  better -->|no| next[next epoch]
  save --> next
```

The rest of this chapter names each piece, then walks the lab that wires them together.

## Core Concepts

### From prepared arrays to three loaders

The lab’s `make_greenhouse_table` draws 720 rows. Labels are uniform over three classes. Features start as class centers plus Gaussian noise, then two columns are rescaled so the pipeline still has to standardize:

```text
features[:, 0] = 18.0 + 4.5 * features[:, 0]
features[:, 3] = 40.0 + 12.0 * features[:, 3]
```

Those two columns now live near 18 and 40. The other columns stay near unit scale. Chapter 04 already argued that mixed scales belong in a train-only standardizer. This lab repeats that habit and then moves on.

`split_arrays` shuffles once and cuts 60 / 20 / 20:

```text
splits  train=432  val=144  test=144  features=6  classes=3
train class counts=[149, 140, 143]
```

The class counts are nearly balanced, so a plain shuffle is enough here. Chapter 04’s stratified split remains the safer default when a class is rare.

`fit_standardizer` uses training rows only. The same mean and std transform train, val, and test. After that, `make_loader` wraps each pair of arrays in a `TensorDataset` and a `DataLoader`:

```python
dataset = TensorDataset(
    torch.from_numpy(features),
    torch.from_numpy(labels),
)
return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
```

```text
train loader: batch 32, shuffle True,  14 batches per epoch
val loader:   batch 32, shuffle False,  5 batches per epoch
test loader:  batch 32, shuffle False,  5 batches per epoch
```

432 / 32 = 13.5, so the training loader yields 13 full batches and a last batch of 16. The printed `batches/epoch train=14` counts that leftover batch. Validation and test each have 144 rows, which is 4 full batches plus a last batch of 16, hence 5.

```mermaid
flowchart TD
  raw[720 greenhouse rows] --> shuf[Shuffle indices]
  shuf --> tr[432 train]
  shuf --> va[144 val]
  shuf --> te[144 test]
  tr --> stats[Fit mean and std]
  stats --> scale[Scale all three portions]
  scale --> ltr[Train loader shuffle]
  scale --> lva[Val loader no shuffle]
  scale --> lte[Test loader no shuffle]
```

`torch.from_numpy` shares memory with the NumPy array when the dtype already matches. The lab casts features to `float32` and labels to `int64` before that conversion, which is the dtype pair `CrossEntropyLoss` expects: floating logits later, integer class indices as targets.

### nn.Module as a named bundle of parameters

An `nn.Module` stores parameters, submodules, and a `forward` method. Calling `model(x)` runs `forward` and keeps the autograd graph. The lab’s classifier is a short multilayer perceptron:

```python
class ClimateMLP(nn.Module):
    def __init__(self, n_features=6, hidden=24, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)
```

```text
x: (B, 6)
  -> Linear 6 -> 24     (B, 24)
  -> ReLU
  -> Linear 24 -> 24    (B, 24)
  -> ReLU
  -> Linear 24 -> 3     (B, 3)   logits
```

```mermaid
flowchart LR
  x[6 features] --> h1[Linear 24]
  h1 --> r1[ReLU]
  r1 --> h2[Linear 24]
  h2 --> r2[ReLU]
  r2 --> out[Linear 3 logits]
```

The last layer returns **logits**, raw class scores. It does not return probabilities. `CrossEntropyLoss` applies log-softmax internally. Adding a softmax in `forward` and then calling `CrossEntropyLoss` would apply the normalization twice.

Parameter count follows the linear-layer rule `in * out + out`:

```text
Linear 6 -> 24:   6*24 + 24 = 168
Linear 24 -> 24: 24*24 + 24 = 600
Linear 24 -> 3:  24*3  +  3 =  75
total                         843
```

The lab prints `model parameters=843`. Counting by hand is a useful check that the module you think you built is the module PyTorch actually holds.

`model.to(device)` moves every parameter to CPU or CUDA. Every batch must then move to the same device inside the loop. The lab prints `device=cpu` on a machine without a visible GPU; the same source still runs on CUDA because the device comes from `get_device(prefer_cuda=True)`.

### Cross-entropy, accuracy, and the training step

For a batch of logits `z` with shape `(B, C)` and integer labels `y` with shape `(B,)`, cross-entropy is the average negative log-probability of the true class after softmax:

```text
p_k = softmax(z)_k
loss = mean_i  -log p_{y_i}
```

A confident correct prediction drives the loss toward 0. A confident wrong prediction drives the loss up. The lab constructs the loss once:

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
```

Adam is the optimizer. Weight decay is a small L2-style penalty that Chapter 10 will study on purpose. Here it is part of a realistic default.

One training step is five actions:

```text
1. optimizer.zero_grad(set_to_none=True)
2. logits = model(xb)
3. loss = loss_fn(logits, yb)
4. loss.backward()
5. optimizer.step()
```

```mermaid
flowchart LR
  zero[zero_grad] --> fwd[forward]
  fwd --> loss[CrossEntropyLoss]
  loss --> bwd[backward]
  bwd --> step[optimizer.step]
```

`set_to_none=True` clears gradients by releasing the buffers. The next backward allocates fresh ones. Chapter 03 cleared `.grad` by filling zeros. Both habits prevent accumulation. The important point is that clearing happens every step, before the new backward.

Accuracy is not the training loss. After the logits exist, the predicted class is `argmax` along the class axis:

```python
preds = torch.argmax(logits, dim=1)
correct = (preds == yb).sum()
```

The lab records accuracy on validation and test. Training prints loss. Both numbers belong in a notebook; they answer different questions.

### train() versus eval(), and why evaluate uses no_grad

`model.train()` and `model.eval()` switch module behavior. Dropout and BatchNorm, which arrive in Chapter 09, change their math between those modes. Even though `ClimateMLP` has neither, the lab still sets the mode correctly. The habit must already be in the pipeline when those layers appear.

`evaluate` is decorated with `@torch.no_grad()`. Evaluation does not need a graph, and skipping the graph saves memory:

```python
@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == yb).sum().item())
        total_count += int(xb.shape[0])
    return total_loss / total_count, total_correct / total_count
```

The loss returned by `CrossEntropyLoss` is already a mean over the batch. Multiplying by `xb.shape[0]` recovers the batch sum, so the final division by `total_count` is a true sample average even when the last batch is smaller.

```text
batch losses:  mean_1, mean_2, ..., mean_k
weights:       n_1,    n_2,    ..., n_k
epoch loss = sum(mean_b * n_b) / sum(n_b)
```

Averaging the batch means without weights would over-count a short last batch. The lab’s weighted form is the one to copy.

```mermaid
flowchart TD
  evalmode[model.eval] --> nograd[no_grad]
  nograd --> loop[for each val batch]
  loop --> fwd[forward]
  fwd --> acc[accumulate weighted loss and correct count]
  acc --> avg[divide by sample count]
```

### The epoch loop, logging, and the best-validation checkpoint

One epoch walks every training batch, then evaluates validation:

```text
for epoch in 1 .. 35:
    train_loss = train_one_epoch(...)
    val_loss, val_acc = evaluate(...)
    if val_loss < best_val:
        save checkpoint
    maybe print a log line
```

The lab logs epoch 1, every 5th epoch, the last epoch, and every epoch that improved validation loss. Improved lines carry the marker `*saved*`. A seeded CPU run printed, in part:

```text
epoch 01  train_loss=0.5238  val_loss=0.1315  val_acc=0.951  *saved*
epoch 04  train_loss=0.0945  val_loss=0.1194  val_acc=0.951  *saved*
epoch 05  train_loss=0.0666  val_loss=0.1086  val_acc=0.951  *saved*
epoch 08  train_loss=0.0721  val_loss=0.0999  val_acc=0.951  *saved*
epoch 10  train_loss=0.0539  val_loss=0.1490  val_acc=0.938
epoch 20  train_loss=0.0257  val_loss=0.2098  val_acc=0.931
epoch 35  train_loss=0.0957  val_loss=0.2167  val_acc=0.951

Best validation loss=0.0999 at epoch 8
```

Read that log as a story. Training loss generally falls. Validation loss reaches its minimum at epoch 8 and then rises, even while validation accuracy stays high. Accuracy can hide a model that is becoming overconfident. Loss notices the extra confidence on mistakes. That is why the checkpoint rule uses validation **loss**.

```text
val loss
  | *
  |  *
  |    *  *
  |      *     *     *
  |         *     *
  +---------------------- epoch
           ^
           epoch 8, best checkpoint
```

```mermaid
flowchart TD
  ep[Epoch finished] --> vl[Compute val loss]
  vl --> cmp{val loss < best?}
  cmp -->|yes| save[Write best_climate_mlp.pt]
  cmp -->|no| skip[Keep previous checkpoint]
  save --> log[Maybe print]
  skip --> log
```

A checkpoint is a dictionary, not a bare `state_dict`:

```python
payload = {
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optim_state": optimizer.state_dict(),
    "val_loss": val_loss,
    "val_acc": val_acc,
}
torch.save(payload, path)
```

Saving optimizer state lets a later run resume with Adam’s moment estimates intact. Saving the epoch and validation metrics lets the restore step print what it loaded. `state_dict` is an ordered map from parameter names to tensors. `load_state_dict` copies those tensors into a model with the same architecture.

```text
checkpoint file
 ├── epoch
 ├── model_state     weights and biases
 ├── optim_state     Adam moments
 ├── val_loss
 └── val_acc
```

### Restore, then test once

After training, the live model holds epoch-35 weights. Those are not the weights the validation rule selected. The lab builds a fresh `ClimateMLP`, loads the checkpoint, moves the restored model to the device, and only then opens the test loader:

```text
restored epoch=8  recorded val_acc=0.951
test_loss=0.0911  test_acc=0.979
```

```mermaid
sequenceDiagram
  participant T as Training loop
  participant C as Checkpoint
  participant M as Fresh model
  participant S as Test loader
  T->>C: save whenever val loss improves
  T->>M: construct empty ClimateMLP
  C->>M: load best model_state
  M->>S: evaluate once
  S->>M: test loss and accuracy
```

`torch.load(..., map_location="cpu")` reads the file onto CPU first. The lab then calls `restored.to(device)`. That pattern is portable: a checkpoint saved on GPU can still load on a CPU-only machine.

The test score is allowed to be a little different from the recorded validation accuracy. Test is a different 144 rows. The protocol matters more than the exact decimal: test was unused while the checkpoint was chosen.

### Reading the three curves

The lab writes:

| File | Curve |
|------|--------|
| `train_loss.png` | training cross-entropy versus epoch |
| `val_loss.png` | validation cross-entropy versus epoch |
| `val_accuracy.png` | validation accuracy versus epoch |

A healthy early run shows both losses falling. A later rise in validation loss while training loss keeps falling is the overfitting signature Chapter 10 will treat with early stopping and stronger regularization. Validation accuracy can stay flat or even look fine during that rise, which is why the loss curve is the more sensitive instrument.

```text
train loss falling, val loss rising

  loss
    | *
    |  *          val
    |   *       *
    |    **   *
    |      ***
    |        ****** train
    +---------------- epoch
```

## Worked Example: Walking Through the Lab

Open `code/ch05_ml_pipeline/main.py` beside this section.

### Step 1 — seed, device, output paths

```python
set_seed(42)
device = get_device(prefer_cuda=True)
out_dir = Path(__file__).resolve().parent / "outputs"
ckpt_path = out_dir / "best_climate_mlp.pt"
```

The seed locks the table, the split, and the initial weights. The checkpoint path lives next to the figures so one folder holds the run’s artifacts.

### Step 2 — table, split, scale, loaders

`main` builds the greenhouse table, splits, fits the standardizer on training features, and scales all three portions. It prints split sizes and training class counts. Then it builds the three loaders. At this moment the test loader exists, and the training loop still must not iterate it.

### Step 3 — model, loss, optimizer

`ClimateMLP().to(device)` creates 843 parameters on the selected device. `CrossEntropyLoss` and Adam are constructed once and reused every step. Printing the parameter count and the batches per epoch is the last sanity check before the loop.

### Step 4 — train_one_epoch

`train_one_epoch` sets `model.train()`, walks the training loader, moves each batch, clears gradients, computes logits and loss, calls backward, steps the optimizer, and returns the sample-weighted training loss. It does not compute training accuracy. You could add that; the lab keeps the training print focused on loss.

Notice the order inside the batch:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(xb)
loss = loss_fn(logits, yb)
loss.backward()
optimizer.step()
```

Clearing after `step` would also work if the next iteration cleared before backward. Clearing at the start of the step is the easier invariant to audit: every backward begins with empty gradient buffers.

### Step 5 — evaluate and the checkpoint rule

After each epoch, `evaluate` scores validation. If `val_loss` is strictly smaller than `best_val`, the lab updates `best_val`, records `best_epoch`, and writes the checkpoint. Strict inequality means a later epoch must beat the record, not merely match it.

### Step 6 — restore and test

A new model loads `best_climate_mlp.pt`. The printed `payload['epoch']` should match the epoch that last printed `*saved*` as the best. Test loss and accuracy are computed with the same `evaluate` function used for validation. Using one evaluation function for both loaders keeps the metric definition identical.

### Step 7 — plots

Three `plot_curve` calls write the training loss, validation loss, and validation accuracy histories. Overlay them in your notes even though the files are separate. The epoch-8 minimum on the validation-loss curve is the checkpoint you restored.

### Shape journal for one training batch

```text
xb                 (32, 6)   float32, on device
yb                 (32,)     int64, on device
logits             (32, 3)   float32
loss               ()        scalar
preds              (32,)     int64
model.parameters   843 scalars across six tensors
```

If `yb` arrives as `float32`, `CrossEntropyLoss` will complain or misread the targets. If `logits` arrive as `(32,)` because someone squeezed the class axis, the loss no longer sees three classes. Print shapes on the first batch of a new pipeline.

## Common Mistakes

**Scoring test every epoch and keeping the best test score.**  
Test then steers model choice. Choose with validation. Touch test after restore.

**Keeping the last-epoch weights.**  
The seeded run’s best validation loss was at epoch 8. Epoch 35 had higher validation loss. The last epoch is a convenient snapshot and a poor default.

**Forgetting `model.eval()` before validation.**  
This lab’s MLP has no Dropout, so the bug can hide. Chapter 09 will make the same omission change the score.

**Forgetting `model.train()` at the start of the next epoch.**  
After `evaluate`, the model is still in eval mode. Training must switch back.

**Averaging batch losses without weighting by batch size.**  
The last batch is often smaller. Weight by `xb.shape[0]`.

**Calling `CrossEntropyLoss` on probabilities.**  
The loss expects logits. Softmax belongs at inference time if you want probabilities, after training.

**Leaving labels as floats.**  
Class indices are `int64`. One-hot floats are a different API.

**Device mismatch.**  
`model.to(device)` without `xb.to(device)` fails as soon as the model lives on CUDA. Move the model once and every batch every step.

**Shuffle on the validation or test loader.**  
Metrics should be deterministic given the weights. Shuffle training only.

**Fitting the scaler on all 720 rows.**  
Chapter 04’s leakage lesson still applies. This lab fits on the 432 training rows.

**Saving only `state_dict` and then loading into a different architecture.**  
`load_state_dict` requires matching names and shapes. Reconstruct `ClimateMLP` before loading.

**Using `loss.item()` inside a graph you still need.**  
`.item()` is correct for logging. Keep the tensor `loss` for `backward()`.

A short pipeline audit:

```text
1. train / val / test disjoint, scaler fit on train
2. train shuffle True, val and test shuffle False
3. model.train() in the update loop, model.eval() in evaluate
4. zero_grad, forward, loss, backward, step
5. checkpoint on validation loss improvement
6. restore best checkpoint
7. evaluate test once
8. plot train loss and val loss on the same epoch axis
```

## Exercises

1. **Parameter count.** Change `HIDDEN` from 24 to 16. Compute the new parameter count by hand, then confirm against the printed `model parameters`.

2. **Last-batch sizes.** For 432 training rows and batch size 32, write down every batch size in one epoch. Repeat for 144 validation rows.

3. **Checkpoint epoch.** Run the lab and record `best_epoch`. Change `EPOCHS` to 8 and confirm that the restored epoch is at most 8. Did the test score change?

4. **Accuracy versus loss.** From the printed log, find an epoch where validation accuracy stayed high while validation loss rose. Explain why the checkpoint rule ignored that epoch.

5. **No restore.** Evaluate the epoch-35 model on test without loading the checkpoint. Compare with the restored test accuracy. Which protocol matches this chapter?

6. **Shuffle the val loader.** Set `shuffle=True` on `val_loader` and run twice with different seeds after training. Do the validation numbers stay identical?

7. **Weighted average by hand.** Suppose two validation batches have losses `0.10` and `0.40` with sizes 32 and 16. Compute the sample-weighted epoch loss and the unweighted mean of the two batch losses.

8. **Learning-rate edit.** Train with `LEARNING_RATE = 0.003` and with `0.1`. Record best validation loss and the epoch where it occurred.

9. **Weight decay off.** Set `WEIGHT_DECAY = 0.0`. Compare the validation-loss curve with the default run. Chapter 10 will return to this knob.

10. **Resume sketch.** Load the checkpoint into a new model **and** a new Adam optimizer, then train five more epochs. Print the starting epoch from the payload. You do not need a full resume system; the point is to see that `optim_state` exists.

11. **Logits versus probabilities.** After restore, take one test batch, print `logits[0]`, then print `softmax(logits[0])`. Confirm that `argmax` is unchanged.

12. **Pipeline checklist.** Paste the eight-line audit from the mistakes section into your notes and tick each line against `main.py`.

## Summary

A training pipeline is a loop plus a protocol. Minibatches arrive from loaders. An `nn.Module` maps features to logits. Cross-entropy measures classification error. An optimizer updates parameters. Validation runs in eval mode without gradients. A checkpoint stores the weights that achieved the best validation loss. Test is scored after those weights are restored.

The greenhouse lab made the protocol visible. Training used 432 scaled rows. Validation loss bottomed at epoch 8 with value `0.0999`. Later epochs kept training, and validation loss rose. Restoring the epoch-8 checkpoint and scoring 144 untouched test rows produced `test_acc=0.979`. The last-epoch model was not the model the pipeline reported.

You now have a reusable train / validation / test skeleton. The next chapter looks inside two of its pieces: the loss that defines “wrong,” and the optimizer that decides how to move.

## Preview of Chapter 06: Loss Functions and Optimizers

Chapter 06 keeps the training step and studies the choices inside it. You will compare MSE and MAE on a regression line with outliers; train binary and multiclass classifiers with `BCEWithLogitsLoss` and `CrossEntropyLoss`; contrast SGD with Adam; follow a `StepLR` schedule; and clip gradient norms when a steep problem produces huge updates.

```mermaid
flowchart LR
  pipe[Chapter 05 pipeline] --> loss[Choose a loss]
  pipe --> opt[Choose an optimizer]
  loss --> step[Same backward and step]
  opt --> step
  step --> curves[Compare training curves]
```

Keep the greenhouse loop nearby. When a later loss or optimizer looks mysterious, drop it into `train_one_epoch` and `evaluate` and watch the same validation protocol. The pipeline stays; the instruments change.
