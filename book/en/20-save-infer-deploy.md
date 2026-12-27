# Chapter 20 — Save, Infer, Deploy

> Companion code: `code/ch20_save_infer_deploy/main.py`  
> Run from the repository root: `python -m code.ch20_save_infer_deploy.main`

Training produces a set of numbers that live in a process. Those numbers disappear when the process ends unless you write them to disk. **Saving** a model means writing the trained parameters, and the preprocessing statistics the model expects, into a checkpoint. **Inference** means loading that checkpoint, putting the network in evaluation mode, and turning new feature rows into class predictions. **Deployment**, in this book’s small sense, means a repeatable command that can train, or infer, or do both, without rewriting the model.

This chapter trains `TinyScoreNet`, a three-class MLP with dropout, on synthetic five-feature records. The classes are named `calm`, `watch`, and `alert`. After training, the lab saves a checkpoint, demonstrates the train-versus-eval dropout gap, reloads the checkpoint, and checks that batch inference and single-sample inference agree. Command-line flags switch among `all`, `train`, and `infer` modes, and an optional `--features` flag scores one raw row.

## Learning Objectives

After this chapter you should be able to:

- Explain why a checkpoint must store more than raw weights
- Train a small classifier and record validation accuracy
- Save `state_dict`, feature mean, feature std, and architecture metadata with `torch.save`
- Reload a checkpoint with `map_location` and `load_state_dict`
- Standardize new inputs with the **training-set** mean and standard deviation
- Call `model.eval()` and `torch.no_grad()` for inference
- Show that dropout makes train-mode forwards stochastic
- Run batch inference and single-sample inference and compare their predictions
- Use CLI modes `all`, `train`, and `infer`, plus an optional feature vector
- Recognize deployment mistakes: missing scaler stats, forgotten eval mode, and architecture mismatch

## Motivation: Training Is Not the Product

A training script that prints a good validation score has finished only half the job. Someone later needs to score a new row. That later process must rebuild the same architecture, load the same weights, apply the same scaling, and turn logits into named classes. If any of those pieces is missing, the reloaded model can run and still be wrong.

```mermaid
flowchart LR
  train[train on scaled features] --> ckpt[checkpoint on disk]
  ckpt --> load[rebuild model and load weights]
  load --> eval[eval mode]
  raw[new raw features] --> scale[apply saved mean and std]
  scale --> eval
  eval --> pred[class name and probabilities]
```

The lab’s default command does the whole path:

```bash
python -m code.ch20_save_infer_deploy.main
```

That invocation uses `--mode all`: train, save, then infer. Later you can train once and infer many times:

```bash
python -m code.ch20_save_infer_deploy.main --mode train
python -m code.ch20_save_infer_deploy.main --mode infer
python -m code.ch20_save_infer_deploy.main --mode infer --features 0.2,-1.1,0.0,0.4,0.3
```

## The Score Dataset and the Model

`make_synthetic_scores` draws 540 rows of five Gaussian features. A hidden score mixes those features, including a product term:

```text
score = 0.9 x0 - 0.6 x1 + 0.4 x2 + 0.25 x3 x4
class = calm   if score <= -0.15
        watch  if -0.15 < score <= 0.85
        alert  if score > 0.85
```

```text
CLASS_NAMES = ("calm", "watch", "alert")
```

The product term means a purely linear model is incomplete. The MLP can still learn a useful decision surface.

`TinyScoreNet` is:

```text
Linear 5 -> 20, ReLU, Dropout 0.25,
Linear 20 -> 20, ReLU, Dropout 0.25,
Linear 20 -> 3
```

Dropout is present so train mode and eval mode differ. During training, dropout randomly zeros hidden units and scales the survivors. During evaluation, dropout is off and the full hidden vector is used. A deployed scorer must use evaluation mode, or two identical requests can receive different answers.

```mermaid
flowchart TB
  x[5 features] --> l1[Linear 20]
  l1 --> r1[ReLU]
  r1 --> d1[Dropout 0.25]
  d1 --> l2[Linear 20]
  l2 --> r2[ReLU]
  r2 --> d2[Dropout 0.25]
  d2 --> l3[Linear 3]
  l3 --> logits[calm / watch / alert logits]
```

## Standardization Belongs in the Checkpoint

Chapter 04 taught that scaling statistics must come from the training split. Deployment adds a second requirement: those statistics must travel with the model. A new process does not remember `mean` and `std` unless the checkpoint stores them.

The lab computes:

```python
mean = x_train.mean(dim=0)
std = x_train.std(dim=0)
x_train_s = standardize(x_train, mean, std)
x_val_s = standardize(x_val, mean, std)
```

```python
def standardize(x, mean, std):
    return (x - mean) / std.clamp_min(1e-6)
```

The clamp keeps a constant feature from dividing by zero. Validation rows use the training mean and std. Inference rows must do the same.

```text
training process                     inference process
----------------                     -----------------
fit mean, std on train               load mean, std from checkpoint
scale train and val                  scale the new raw row
train on scaled tensors              score the scaled tensor
save mean, std, weights              never refit mean, std on one row
```

Refitting a scaler on a single inference row is meaningless: a one-row standard deviation is zero. Refitting on a new unlabeled batch silently changes the model’s input space. The checkpoint exists to prevent both mistakes.

## What a Checkpoint Contains

`save_checkpoint` writes a dictionary, not a bare `state_dict`:

```python
payload = {
    "state_dict": model.state_dict(),
    "feature_mean": feature_mean.cpu(),
    "feature_std": feature_std.cpu(),
    "n_features": N_FEATURES,
    "n_classes": N_CLASSES,
    "class_names": CLASS_NAMES,
    "hidden": HIDDEN,
    "extra": extra,
}
torch.save(payload, path)
```

| Key | Why it is saved |
|-----|-----------------|
| `state_dict` | trained weights and biases |
| `feature_mean`, `feature_std` | training-set scaler |
| `n_features`, `hidden`, `n_classes` | rebuild the same architecture |
| `class_names` | map predicted indices to `calm` / `watch` / `alert` |
| `extra` | validation accuracy, epochs, learning rate |

`state_dict` is an ordered map from parameter names to tensors. Saving the whole model object is possible, and it ties the file to the exact class definition and import path. Saving a `state_dict` plus a small metadata block is the more portable teaching pattern used here.

Means and stds are moved to CPU before saving so the file can be loaded on a machine without the original device.

```mermaid
flowchart TD
  model[trained TinyScoreNet] --> sd[state_dict]
  scaler[train mean and std] --> payload[checkpoint dict]
  meta[architecture and class names] --> payload
  sd --> payload
  extra[val_acc, epochs, lr] --> payload
  payload --> disk[tiny_score_net.pt]
```

## Loading and Rebuilding

`load_checkpoint` refuses a missing file, loads the payload onto the requested device, rebuilds `TinyScoreNet` from the stored widths, loads the weights, and switches to eval mode:

```python
payload = torch.load(path, map_location=device, weights_only=False)
model = TinyScoreNet(
    in_features=int(payload["n_features"]),
    hidden=int(payload["hidden"]),
    n_classes=int(payload["n_classes"]),
)
model.load_state_dict(payload["state_dict"])
model.to(device)
model.eval()
```

`map_location=device` lets a checkpoint saved on one device load on another. `weights_only=False` is required here because the payload is a dictionary with tensors, strings, and Python numbers, not a pure weights file.

The architecture metadata matters. If the loader constructed a different hidden width, `load_state_dict` would fail a shape check. That failure is useful: it stops a silent mismatch.

After loading, the lab prints:

```text
loaded checkpoint extra={'val_acc': 0.8055555820465088, 'epochs': 16, 'lr': 0.04}
model.training=False (False means eval mode)
```

`model.training` is the flag that dropout and batch-norm consult. `False` means evaluation behavior.

## Train Mode Versus Eval Mode

`show_dropout_mode_gap` runs the same probe batch twice in train mode and twice in eval mode:

```python
model.train()
train_logits_a = model(x_probe)
train_logits_b = model(x_probe)
model.eval()
eval_logits_a = model(x_probe)
eval_logits_b = model(x_probe)
```

A representative printout:

```text
--- Train mode vs eval mode on the same probe batch ---
  mean |logit diff| across two train-mode forwards: 0.419405
  mean |logit diff| across two eval-mode forwards:  0.000000
  Inference should call model.eval() so dropout stays off.
```

Train-mode forwards differ by about 0.42 on average because dropout masks change. Eval-mode forwards match exactly. A deployed service that forgets `eval()` becomes a random number generator with a neural-network costume.

```text
same input, two forwards
train mode:  logits_a  !=  logits_b
eval mode:   logits_a  ==  logits_b
```

`torch.no_grad()` is a separate switch. It disables autograd so inference does not build a graph. Eval mode does not by itself disable autograd. Inference should use both: `model.eval()` and `torch.no_grad()`.

```mermaid
flowchart TD
  req[inference request] --> ev[model.eval]
  ev --> ng[torch.no_grad]
  ng --> fwd[forward]
  fwd --> sm[softmax]
  sm --> name[class name]
```

## Batch Inference and Single-Sample Inference

`predict_batch` scores a rank-2 tensor of shape `(n, 5)` and returns predicted indices plus softmax probabilities.

`predict_single` accepts a row of shape `(5,)` or `(1, 5)`. A rank-1 row is unsqueezed to a batch of one, because `Linear` expects a batch axis.

```python
if x_row.ndim == 1:
    x_row = x_row.unsqueeze(0)
```

The lab then scores 64 fresh rows as a batch, scores the same rows one at a time, and measures agreement:

```text
--- Batch inference ---
batch size=64 pred[:8]=[1, 1, 0, 0, 2, 1, 1, 0]
batch accuracy on this fresh draw: 0.875

--- Single-sample inference, one row at a time ---
single vs batch prediction agreement: 1.000
First three single-sample probability rows:
  row 0: pred=watch probs={'calm': 0.192, 'watch': 0.426, 'alert': 0.383}
  row 1: pred=watch probs={'calm': 0.244, 'watch': 0.403, 'alert': 0.353}
  row 2: pred=calm probs={'calm': 0.806, 'watch': 0.146, 'alert': 0.047}
```

Agreement of 1.000 means the batch path and the single-row path implement the same function. That check catches a missing unsqueeze, a forgotten eval call on one path, or a scaler applied twice.

Row 0 is a close call: `watch` at 0.426 versus `alert` at 0.383. Row 2 is a confident `calm` at 0.806. Deployment logs should keep probabilities, not only the winning name. Chapter 22 returns to confidence and calibration.

```text
index 0 -> calm
index 1 -> watch
index 2 -> alert
```

The first eight batch predictions mix all three names. The model is not stuck on one class.

## Command-Line Modes

`parse_args` defines the deployment surface:

| Flag | Default | Meaning |
|------|---------|---------|
| `--mode` | `all` | `all`, `train`, or `infer` |
| `--epochs` | 16 | training epochs |
| `--lr` | 0.04 | SGD learning rate |
| `--batch-size` | 32 | mini-batch size |
| `--checkpoint` | lab `outputs/tiny_score_net.pt` | checkpoint path |
| `--features` | empty | optional five comma-separated numbers |

```mermaid
flowchart TD
  cli[parse CLI] --> mode{mode}
  mode -->|all or train| tr[run_train]
  tr --> save[write checkpoint]
  mode -->|all or infer| inf[run_infer]
  save --> inf
  inf --> batch[batch predictions]
  inf --> single[single-row predictions]
  inf --> feat{--features given?}
  feat -->|yes| one[score that raw vector]
```

`--mode infer` fails if the checkpoint is missing. That is the correct failure: inference without a saved model is undefined.

`--features` expects exactly five numbers. The parser raises if the count is wrong. The raw vector is standardized with the checkpoint mean and std before `predict_single`.

The lab’s default run does not pass `--features`, so the representative printout ends after the three probability rows.

## Worked Walkthrough of the Lab Code

Open `code/ch20_save_infer_deploy/main.py` beside this section. `main()` seeds with 42, selects CPU, parses arguments, and runs the requested stages.

### Stage: train

A representative CPU run reports:

```text
=== Chapter 20: Save, Infer, Deploy Lab ===
device=cpu mode=all checkpoint=.../tiny_score_net.pt

=== Stage: train ===
train=(432, 5) val=(108, 5)
  epoch 01  loss=1.0806  train_acc=0.435
  epoch 02  loss=1.0657  train_acc=0.472
  epoch 04  loss=1.0391  train_acc=0.461
  epoch 08  loss=0.9488  train_acc=0.521
  epoch 12  loss=0.8256  train_acc=0.681
  epoch 16  loss=0.7039  train_acc=0.690
validation accuracy after training: 0.806
Saved checkpoint to .../tiny_score_net.pt
```

Training accuracy is noisy because dropout is on and the batches are small. Validation accuracy is measured in eval mode and is the number stored in `extra`. 0.806 on 108 validation rows is a usable teaching score for this synthetic task.

`train_loss.png` stores the 16 training-loss values.

```text
train loss
1.08 | *
0.95 |     *
0.83 |         *
0.70 |             *
     +---------------- epoch
      1  4  8  12  16
```

The dropout gap demo runs immediately after saving, on 16 validation rows.

### Stage: infer

Inference reloads the checkpoint, rebuilds the scaler from the payload, draws 64 fresh raw rows, standardizes them, and runs both prediction paths. The representative numbers were shown above. Fresh-draw accuracy of 0.875 is a check, not a replacement for the validation score stored at training time. A new random draw can land higher or lower.

```mermaid
sequenceDiagram
  participant CLI
  participant Train
  participant Disk
  participant Infer
  CLI->>Train: mode all
  Train->>Disk: save state_dict, mean, std, metadata
  Train->>Train: dropout gap demo
  CLI->>Infer: load checkpoint
  Infer->>Infer: batch and single-sample scores
  Infer-->>CLI: agreement 1.000
```

### Figures and files written by the lab

- `code/ch20_save_infer_deploy/outputs/train_loss.png`
- `code/ch20_save_infer_deploy/outputs/tiny_score_net.pt`

## From a Lab Script to a Tiny Service

The lab is still a script. A small service would keep the same contracts:

1. Load the checkpoint once at startup
2. Keep the model in eval mode
3. Validate that each request has five finite features
4. Apply the saved scaler
5. Return class name and probabilities
6. Log the checkpoint’s `extra` metadata with the service version

```text
request JSON  ->  validate width  ->  scale  ->  eval forward  ->  response JSON
```

The lab’s `--features` flag is a command-line sketch of that request path. It is enough to practice the contracts before any web framework appears.

### Versioning

If you change hidden width, retrain and write a new checkpoint. An old loader that hard-codes `HIDDEN = 20` will fail when the file stores a different width, provided the loader reads metadata. Hard-coding architecture in the inference script and also saving metadata is acceptable only when the two stay in lockstep. The lab rebuilds from metadata.

### Device placement at inference

The lab uses CPU. A GPU deployment would move the model and the input batch to the same device. The checkpoint stores CPU copies of the scaler tensors; those can be moved as needed. Predictions are moved back to CPU before printing.

## A Worked Standardization Example

Suppose the training split produced:

```text
mean = [0.02, -0.11, 0.05, 0.00, 0.08]
std  = [0.98, 1.04, 0.97, 1.01, 0.99]
```

A raw inference row `[0.20, -1.10, 0.00, 0.40, 0.30]` becomes:

```text
z0 = (0.20 - 0.02) / 0.98 ≈  0.184
z1 = (-1.10 + 0.11) / 1.04 ≈ -0.952
z2 = (0.00 - 0.05) / 0.97 ≈ -0.052
z3 = (0.40 - 0.00) / 1.01 ≈  0.396
z4 = (0.30 - 0.08) / 0.99 ≈  0.222
```

The model never sees the raw row. It sees `z`. If a later process forgets the scaler and feeds the raw row, every coordinate is on the wrong scale, and the logits describe a different input space.

The same arithmetic must use the **saved** mean and std. Recomputing mean and std from one new row would divide by a zero or near-zero std. Recomputing them from a new unlabeled batch would silently change the contract.

```mermaid
flowchart LR
  raw[raw 5-vector] --> z["(x - train_mean) / train_std"]
  z --> net[TinyScoreNet eval]
  net --> logits[3 logits]
  logits --> probs[softmax]
```

Print one scaled row during inference debugging. If the scaled values are huge, the raw units probably changed, or the wrong checkpoint was loaded.

## Inspecting a Checkpoint Before Serving

After `torch.load`, print the payload keys and a few tensor shapes before scoring traffic:

```text
state_dict keys: net.0.weight, net.0.bias, net.3.weight, ...
feature_mean shape: (5,)
feature_std shape:  (5,)
n_features=5 hidden=20 n_classes=3
class_names=('calm', 'watch', 'alert')
extra={'val_acc': 0.806, 'epochs': 16, 'lr': 0.04}
```

A missing `feature_mean` is a broken checkpoint for this lab, even if `state_dict` loads. A `hidden` value that disagrees with the live class definition is also a broken pairing. Fail loudly at load time.

`weights_only=False` is required for this dictionary payload. A future hardening step can store tensors in a weights file and metadata in JSON. The teaching checkpoint keeps one file so the scaler cannot be separated from the weights by accident.

## What “Deploy” Means in This Lab

This chapter’s deployment is a command-line contract, not a cloud service. The contract still has the same pieces a service would need:

| Contract piece | Lab mechanism |
|----------------|---------------|
| versioned artifact | `tiny_score_net.pt` |
| architecture rebuild | metadata widths |
| input schema | five finite floats |
| preprocessing | saved mean and std |
| deterministic scoring | `eval()` and `no_grad()` |
| human-readable output | class name plus probabilities |
| train/infer split | `--mode train` and `--mode infer` |

```text
train once  ->  artifact on disk  ->  infer many times
```

If `--mode infer` is run on a new machine, copy the checkpoint, not the training script’s in-memory model. The checkpoint is the product of training.

### Input validation before the forward pass

The lab’s `--features` parser checks width. A service should also reject non-finite values:

```text
reject if length != 5
reject if any value is NaN or Inf
then scale, then score
```

A NaN feature becomes a NaN logit. The debugging chapter’s finiteness habit applies at inference too.

## Softmax, Argmax, and Named Classes

The model emits logits. Softmax turns logits into probabilities that sum to 1. Argmax picks the winning index. `CLASS_NAMES` maps that index to a word.

```python
probs = torch.softmax(logits, dim=1)
pred = probs.argmax(dim=1)
```

Reporting only the name hides close calls. Reporting only the index hides meaning. The lab prints both, with probabilities rounded to three decimals.

Never apply softmax twice. `CrossEntropyLoss` already expects raw logits during training. Inference applies softmax once for reporting.

## Hyperparameters and Flags Worth Changing

| Name | Lab value | What you should observe |
|------|-----------|-------------------------|
| `--epochs` | 16 | fewer epochs may lower val acc |
| `--lr` | 0.04 | a much larger SGD rate can stall or explode |
| `--batch-size` | 32 | mainly changes training noise |
| dropout `p` | 0.25 | larger `p` widens the train/eval gap |
| `--mode` | `all` | `infer` requires an existing checkpoint |
| `--features` | unused by default | one raw row scored after scaling |
| seed | 42 | the synthetic draw and initialization |

Change one flag, predict the printout, then run.

## Common Mistakes and Debugging Tips

**Saving only `state_dict` and forgetting the scaler.**  
The reloaded model then sees unscaled or differently scaled inputs.

**Refitting mean and std on the inference batch.**  
Use the training statistics stored in the checkpoint.

**Calling inference in train mode.**  
Dropout makes repeated forwards disagree. Print `model.training`.

**Forgetting `unsqueeze(0)` on a single row.**  
A shape `(5,)` is not a batch. The lab’s `predict_single` repairs that.

**Loading weights into a model with a different hidden width.**  
Rebuild from checkpoint metadata.

**Using `torch.load` without `map_location` on a CPU-only machine.**  
A CUDA-saved tensor needs an explicit map.

**Scoring raw features without standardization.**  
Training used scaled inputs. Inference must match.

**Applying softmax to probabilities that were already softmaxed.**  
Keep logits until the reporting step.

**Comparing train-mode training accuracy with eval-mode validation accuracy as if dropout were irrelevant.**  
The lab’s train accuracy is measured with dropout on.

**Running `--mode infer` before any checkpoint exists.**  
Train first, or use `--mode all`.

**Passing four numbers to `--features`.**  
The parser requires five.

**Trusting a single fresh-draw accuracy as the official score.**  
The checkpoint stores the validation accuracy from training.

A short debugging checklist:

```text
1. confirm the checkpoint file exists and contains mean, std, and state_dict
2. print model.training after load; it should be False
3. run the dropout gap demo; eval diffs should be 0
4. standardize with saved stats, never with the new batch stats
5. compare batch predictions with single-sample predictions
6. for one row, print class name and the three probabilities
```

## Exercises

1. **Checkpoint keys.** Load `tiny_score_net.pt` in a short snippet and print every key. Confirm that mean and std have length 5.

2. **Missing eval.** Comment out `model.eval()` in `predict_batch` and run inference twice. Do the batch predictions stay identical?

3. **Scaler ablation.** In `run_infer`, skip standardization and score the raw fresh draw. How does accuracy change?

4. **Agreement break.** Remove the `unsqueeze` in `predict_single` and read the error. Restore it.

5. **CLI row.** Run `--mode infer --features 0.2,-1.1,0.0,0.4,0.3` and record the predicted name and probabilities.

6. **Bad feature count.** Run `--features 0.1,0.2` and read the parser error.

7. **Train-only then infer-only.** Run `--mode train`, then `--mode infer`. Confirm that inference does not retrain.

8. **Dropout sweep.** Change dropout from 0.25 to 0.0 and to 0.5. Repeat the train/eval gap demo. What happens to the train-mode logit difference?

9. **Metadata mismatch.** Temporarily construct `TinyScoreNet(hidden=16)` in `load_checkpoint` and read the `load_state_dict` error.

10. **Close-call log.** From the three printed probability rows, identify the closest call and explain why a service should return probabilities.

## Summary

Saving a model for later use means writing a checkpoint that can rebuild the network and recreate the training-time inputs. The lab stored `state_dict`, training mean and std, architecture widths, class names, and a small `extra` record. Loading rebuilt `TinyScoreNet`, restored the weights, and switched to eval mode.

Inference used the saved scaler, `eval()`, and `no_grad()`. Dropout made train-mode forwards differ by about 0.42 on the probe batch, while eval-mode forwards matched exactly. Batch and single-sample predictions agreed on every row of a 64-example draw. Named probabilities made close calls visible.

The practical habits are to save preprocessing with the weights, load with `map_location`, keep eval mode on, unsqueeze single rows, and treat CLI infer as a contract: same architecture, same scaler, same class names.

## Preview of Chapter 21: Capstone Mini Project

Chapter 21 joins the pipeline pieces into one fictional crate-inspection project. Each lot has tabular sensors, an 8-by-8 stamp image, and a short humidity trace. You will generate the lots, split and scale on the training portion only, fit a tabular baseline, train a fusion model with a tiny CNN and a GRU, report precision and recall, slice errors by moisture, and save a checkpoint.

Keep the Chapter 20 checkpoint habit in mind. The capstone also stores scaler statistics with the weights. Keep the Chapter 19 triage card nearby if a stage fails to learn. The capstone is the place where data prep, baselines, metrics, slices, and saving have to work together.
