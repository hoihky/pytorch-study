# Chapter 21 — Capstone Mini Project

> Companion code: `code/ch21_capstone/main.py`  
> Run from the repository root: `python -m code.ch21_capstone.main`

The earlier chapters each isolated one skill: tensors, data splits, training loops, CNNs, transfer, recurrence, embeddings, attention, debugging, and checkpoints. A real project asks those skills to work in one script. This capstone is a fictional **crate inspection** task. Each lot arrives with four tabular sensor values, an 8-by-8 grayscale stamp, and a short humidity trace. The decision is binary: **keep** the lot, or send it to **rework**.

The lab prints eight stages. It generates 640 synthetic lots, splits them into train, validation, and test, scales tabular features with training statistics only, fits a linear tabular baseline, trains a fusion model that reads all three modalities, reports test metrics, slices errors by moisture, saves a checkpoint, and sketches single-lot inference. The point is the pipeline, not a contest score. A baseline that uses only tabular features is required, because extra modalities have to earn their place.

## Learning Objectives

After this chapter you should be able to:

- Describe a multi-modal example as tabular features, a tiny image, and a short sequence
- Generate a labeled synthetic dataset whose risk score mixes several signals
- Split lots into train, validation, and test without leaking test rows into scaling
- Fit a tabular mean and std on the training split only
- Build a `Dataset` that returns four tensors per lot
- Train a linear tabular baseline and a fusion inspector on the same loaders
- Read accuracy, precision, recall, F1, and a confusion matrix for the rework class
- Slice test accuracy by a moisture bin and report both slices
- Save a checkpoint that includes fusion weights and tabular scaler statistics
- Run a single-lot inference sketch with softmax probabilities

## Motivation: One Decision, Several Kinds of Evidence

A warehouse inspector rarely sees only a table. Mass, moisture, dock temperature, and days since packing sit in a row. A stamp image may show a bruise-like blob. A humidity logger may show a spike during transit. The keep-versus-rework decision can depend on all three.

A tabular baseline answers a necessary question: how far can the four sensor values go alone? If the fusion model cannot beat that baseline on the held-out test split, the image encoder and the sequence encoder have not earned their complexity.

```mermaid
flowchart LR
  tab[4 tabular sensors] --> base[linear baseline]
  tab --> fuse[fusion inspector]
  img[8x8 stamp] --> fuse
  seq[humidity trace] --> fuse
  base --> cmp[compare test metrics]
  fuse --> cmp
  cmp --> slice[moisture slices]
  slice --> ckpt[checkpoint]
```

The lab’s class names are `keep` and `rework`. Rework is the positive class for precision, recall, and F1.

## The Synthetic Lot

`make_crate_lots` draws 640 lots. For each lot it samples:

| Signal | Generator | Role |
|--------|-----------|------|
| mass | Normal around 18 | tabular feature 0 |
| moisture | Normal around 0.42 | tabular feature 1, also a slice key |
| dock temperature | Normal around 16 | tabular feature 2 |
| days since packing | Uniform 0.5 to 9 | tabular feature 3 |
| bruise | Beta(2, 5) | hidden image factor |
| humidity spike | Bernoulli 0.28 | hidden sequence factor |

The humidity trace is a gently waving baseline plus noise. With probability 0.28, one interior step receives a spike of size 0.18 to 0.32. The stamp is a Gaussian blob whose radius and intensity grow with the bruise factor.

The label is a threshold on a hidden risk score:

```text
risk = 1.6 * (moisture - 0.40)
     + 1.1 * bruise
     + 0.08 * (days - 4.0)
     + 0.55 * spike
     - 0.03 * (mass - 18.0)
rework if risk > 0.55 else keep
```

Moisture, bruise, days, and spikes raise risk. Heavier mass slightly lowers it. Dock temperature is recorded and **does not** enter the risk formula. A model may still assign it a small weight; the generator does not need it.

```text
one lot
-------
tabular:  [mass, moisture, dock_temp, days]
image:    1 x 8 x 8 stamp, brighter/larger if bruise is high
sequence: 12 humidity readings, maybe one spike
label:    keep or rework
slice:    moisture_bin = 1 if moisture > 0.48 else 0
```

```mermaid
flowchart TD
  draw[sample sensors, bruise, spike]
  draw --> tab[tabular row]
  draw --> img[blob stamp]
  draw --> seq[humidity trace]
  draw --> risk[hidden risk score]
  risk --> y[keep or rework]
  tab --> moisture[moisture bin]
```

A representative generation printout:

```text
=== Stage 1: generate synthetic lots ===
n=640  tabular=(640, 4)  images=(640, 1, 8, 8)  seq=(640, 12, 1)
rework rate=0.486
```

The rework rate is near one half, so accuracy is interpretable without a heavy class imbalance. The three modalities have the shapes a fusion model expects: rank-2 table, rank-4 image batch later, rank-3 sequence.

### Why the hidden factors matter

The tabular baseline sees moisture, days, and mass. It does **not** see bruise or spike directly. Those factors leak only into the image and the sequence. Fusion can win if the CNN reads bruise from the stamp and the GRU reads the spike from the trace. That is the experimental design.

## Dataset, Split, and Train-Only Scaling

`CrateLotDataset` stores the four aligned tensors and returns one lot at a time:

```python
return self.tabular[idx], self.images[idx], self.sequences[idx], self.labels[idx]
```

`split_indices` permutes 640 indices and cuts 96 test lots, 96 validation lots, and 448 training lots.

```text
=== Stage 2: split and scale tabular features on train only ===
train=448 val=96 test=96
tabular mean=[17.925, 0.407, 16.028, 4.779]
```

The printed mean is close to the generator centers: mass near 18, moisture near 0.42, dock temperature near 16, days near the middle of 0.5 to 9.

Scaling uses training rows only:

```python
mean, std = fit_tabular_scaler(data["tabular"][train_idx])
tabular_scaled = apply_tabular_scaler(data["tabular"], mean, std)
```

Validation and test tables are transformed with the training mean and std. Images and sequences are already on a roughly unit scale and are left unstandardized in this lab. A production vision pipeline might also normalize pixels; the teaching point here is the tabular leak rule from Chapter 04.

```mermaid
flowchart LR
  all[640 lots] --> split[permute and cut]
  split --> tr[448 train]
  split --> va[96 val]
  split --> te[96 test]
  tr --> stats[fit mean and std]
  stats --> scale[scale all tabular rows]
  scale --> loaders[three DataLoaders]
```

Train loaders shuffle. Validation and test loaders keep a fixed order. Batch size is 32.

## The Tabular Baseline

`TabularBaseline` is a single linear map from 4 features to 2 logits:

```python
self.linear = nn.Linear(in_features, n_classes)
```

Its `forward` accepts unused image and sequence arguments so the same `run_epoch` loop can call both models:

```python
logits = model(tabular, images, sequences)
```

The baseline ignores the extra modalities. That is the definition of a tabular baseline.

A representative 10-epoch baseline run:

```text
=== Stage 3: tabular linear baseline ===
  epoch 01  train_loss=0.6171  val_loss=0.5986  val_acc=0.729
  epoch 02  train_loss=0.5761  val_loss=0.5946  val_acc=0.760
  epoch 05  train_loss=0.5689  val_loss=0.5969  val_acc=0.760
  epoch 10  train_loss=0.5668  val_loss=0.5980  val_acc=0.729
```

Validation accuracy sits around 0.73 to 0.76. The linear model learns the tabular part of the risk score and then plateaus. Moisture and days are visible in the table. Bruise and spike are not.

```text
baseline val acc
0.76 |   *     *
0.73 | *         *
     +------------ epoch
      1  2  5   10
```

`baseline_loss.png` stores the training-loss curve. The loss falls only modestly, which matches a linear model on a partly hidden risk rule.

## The Fusion Inspector

`FusionInspector` has three encoders and one head.

**Tabular branch.** Two linear layers with ReLU map 4 features to a 12-vector.

**Image branch.** A tiny CNN:

```text
Conv 1->6, ReLU, MaxPool 2,
Conv 6->8, ReLU, AdaptiveAvgPool 1x1
```

The 8-by-8 stamp becomes an 8-vector.

**Sequence branch.** `nn.GRU(input_size=1, hidden_size=10, batch_first=True)` reads the humidity trace. The last hidden state is a 10-vector.

**Head.** Concatenate 12 + 8 + 10 = 30 features, then `Linear 30->16`, ReLU, `Linear 16->2`.

```mermaid
flowchart TB
  tab[tabular 4] --> tmlp[MLP to 12]
  img[image 1x8x8] --> cnn[tiny CNN to 8]
  seq[sequence 12x1] --> gru[GRU to 10]
  tmlp --> cat[concat 30]
  cnn --> cat
  gru --> cat
  cat --> head[MLP head]
  head --> logits[keep / rework]
```

```python
tab_h = self.tab(tabular)
img_h = self.cnn(images).flatten(1)
_, seq_h = self.seq(sequences)
seq_h = seq_h.squeeze(0)
fused = torch.cat([tab_h, img_h, seq_h], dim=1)
return self.head(fused)
```

`nn.GRU` returns `(output, h_n)`. The lab uses `h_n`, the final hidden state, and squeezes the layer axis. `batch_first=True` matches the dataset layout `(batch, time, 1)`.

Adaptive average pooling makes the CNN output width independent of small spatial leftovers after the pool. Flatten then produces `(batch, 8)`.

A representative fusion run:

```text
=== Stage 4: fusion model (tabular + tiny image + short sequence) ===
  epoch 01  train_loss=0.6349  val_loss=0.5901  val_acc=0.698
  epoch 02  train_loss=0.5837  val_loss=0.5351  val_acc=0.802
  epoch 07  train_loss=0.4244  val_loss=0.5147  val_acc=0.729
  epoch 12  train_loss=0.2721  val_loss=0.4144  val_acc=0.865
  epoch 14  train_loss=0.2876  val_loss=0.3407  val_acc=0.875
```

Fusion starts near the baseline and then pulls ahead. Validation accuracy reaches 0.875 by epoch 14. Training loss falls further than the baseline loss, which is expected: the fusion model can see bruise and spike evidence.

```text
val acc
0.88 |                    fusion *
0.80 |   fusion *
0.73 | baseline plateau
     +--------------------------- epoch
```

`fusion_loss.png` stores the fusion training-loss curve. Fusion uses Adam at `0.03` for 14 epochs. The baseline uses Adam at `0.05` for 10 epochs. Those settings are lab defaults, not a claim that every fusion model needs a different optimizer family.

## Shared Training and Evaluation Loop

`run_epoch` is shared:

1. Set train or eval mode
2. Move the four tensors to the device
3. Compute logits and cross-entropy
4. If training, backward and step
5. Collect predictions and labels

`train_model` logs train loss, validation loss, and validation accuracy every epoch. `predict_loader` gathers test predictions after training.

The capstone device helper uses `prefer_cuda=False`, so the representative numbers are CPU numbers. The seed is 7, which differs from many earlier labs. The generator and the split both depend on that seed.

## Metrics: Accuracy Is Not Enough

`classification_report` builds a 2-by-2 confusion matrix with rows as true labels and columns as predictions, in order `[keep, rework]`.

```text
                 pred keep    pred rework
true keep           TN            FP
true rework         FN            TP
```

Precision, recall, and F1 use rework as the positive class:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

A representative test report:

```text
=== Stage 5: test metrics ===

--- baseline test ---
acc=0.729  precision=0.789  recall=0.625  f1=0.698
confusion matrix rows=true, cols=pred  [keep, rework]
  [40, 8]
  [18, 30]

--- fusion test ---
acc=0.854  precision=1.000  recall=0.708  f1=0.829
confusion matrix rows=true, cols=pred  [keep, rework]
  [48, 0]
  [14, 34]
```

Read the baseline matrix first. Of 48 true keep lots, 40 were kept and 8 were sent to rework. Of 48 true rework lots, 30 were caught and 18 were missed. Recall 0.625 means the baseline misses a substantial share of rework lots.

The fusion matrix keeps all 48 true keep lots and catches 34 of 48 rework lots. Precision is 1.000: every predicted rework was truly rework. Recall is 0.708: 14 rework lots were still missed. Accuracy 0.854 and F1 0.829 both beat the baseline.

```text
fusion errors on this draw
--------------------------
false rework:  0
missed rework: 14
```

The remaining errors are missed rework lots. If a warehouse cares more about catching bad crates than about avoiding extra inspections, recall is the number to watch. If extra inspections are expensive, precision matters. The lab prints both.

```mermaid
flowchart TD
  pred[test predictions] --> cm[confusion matrix]
  cm --> acc[accuracy]
  cm --> pr[precision and recall]
  pr --> f1[F1]
  pred --> sl[moisture slices]
```

## Slice Analysis by Moisture

Overall accuracy can hide a weak slice. Stage 6 splits the test lots by the moisture bin stored at generation time:

```text
=== Stage 6: slice error analysis on moisture bins ===
  slice low/medium moisture: n=71 acc=0.845
  slice high moisture: n=25 acc=0.880
```

Both slices sit near the overall 0.854. The high-moisture slice is small, 25 lots, so its accuracy is noisier. The habit still matters: print `n` with every slice. A slice of five lots cannot support a strong claim.

Moisture is a fair slice key here because it is available at decision time and it participates in the risk score. Chapter 22 will slice by group membership on a biased table and show a larger gap.

## Checkpoint and Single-Lot Inference

Stage 7 saves:

```python
{
    "state_dict": model.state_dict(),
    "tabular_mean": mean,
    "tabular_std": std,
    "metrics": {k: v for k, v in metrics.items() if k != "cm"},
}
```

The confusion matrix stays out of the file because it is a NumPy array used for printing. Scalar metrics travel with the weights. The tabular scaler travels too, as Chapter 20 required.

Stage 8 sketches single-lot inference on the first test index:

```text
=== Stage 8: single-lot inference sketch ===
true=rework  probs={keep:0.063, rework:0.937}
```

The model is in eval mode. The three modalities are unsqueezed to batch size 1. Softmax turns logits into probabilities. On this lot the true label is rework, and the model assigns 0.937 to rework.

```mermaid
sequenceDiagram
  participant Main
  participant Data
  participant Base
  participant Fuse
  Main->>Data: generate, split, scale
  Main->>Base: train tabular baseline
  Main->>Fuse: train fusion inspector
  Main->>Fuse: test metrics and slices
  Main->>Fuse: save checkpoint
  Main->>Fuse: score one test lot
```

### Files written by the lab

- `baseline_loss.png`
- `fusion_loss.png`
- `fusion_inspector.pt`

## Worked Walkthrough of the Eight Stages

Open `code/ch21_capstone/main.py` beside this section and follow the printed stage banners.

**Stage 1.** Confirm shapes `(640, 4)`, `(640, 1, 8, 8)`, and `(640, 12, 1)`. Confirm the rework rate is near 0.5.

**Stage 2.** Confirm 448 / 96 / 96. Confirm the tabular mean is computed after the split.

**Stage 3.** Watch the baseline validation accuracy plateau near 0.73.

**Stage 4.** Watch fusion validation accuracy climb past the baseline, reaching 0.875 on the representative run.

**Stage 5.** Compare confusion matrices. Fusion should reduce errors if the image and sequence branches are doing useful work.

**Stage 6.** Read both moisture slices and their counts.

**Stage 7.** Confirm `fusion_inspector.pt` exists.

**Stage 8.** Confirm the single-lot probabilities sum to 1 and match the printed true label when the model is confident.

```text
pipeline checklist
------------------
generate -> split -> scale on train -> baseline -> fusion
        -> test metrics -> slices -> checkpoint -> one-lot score
```

## A Worked Risk Example

Take one invented lot:

```text
moisture = 0.55
bruise   = 0.60
days     = 8.0
spike    = 1
mass     = 17.0
```

The hidden risk is:

```text
1.6 * (0.55 - 0.40) = 0.240
1.1 * 0.60          = 0.660
0.08 * (8.0 - 4.0)  = 0.320
0.55 * 1            = 0.550
-0.03 * (17.0 - 18) = 0.030
risk                = 1.800
```

`1.800 > 0.55`, so the label is rework. The tabular baseline sees moisture, days, and mass. It does not see bruise or spike. Those two terms contribute `0.660 + 0.550 = 1.210` of the risk. That missing mass is why fusion can beat the table-only model.

Work a keep example too. Low moisture, small bruise, few days, no spike, and ordinary mass should push risk below `0.55`. If your hand calculation disagrees with `make_crate_lots`, the generator or the threshold is the bug.

```text
tabular-visible terms: moisture, days, mass
hidden terms:          bruise -> image, spike -> sequence
```

## Tensor Shapes Through Fusion

For a batch of 32 lots:

| Tensor | Shape |
|--------|-------|
| tabular | `(32, 4)` |
| images | `(32, 1, 8, 8)` |
| sequences | `(32, 12, 1)` |
| labels | `(32,)` |
| tabular MLP output | `(32, 12)` |
| CNN output after flatten | `(32, 8)` |
| GRU `h_n` before squeeze | `(1, 32, 10)` |
| GRU vector after squeeze | `(32, 10)` |
| concatenated fusion | `(32, 30)` |
| logits | `(32, 2)` |

```mermaid
flowchart LR
  t["tab (B,4)"] --> t12["(B,12)"]
  i["img (B,1,8,8)"] --> i8["(B,8)"]
  s["seq (B,12,1)"] --> s10["(B,10)"]
  t12 --> c["(B,30)"]
  i8 --> c
  s10 --> c
  c --> y["logits (B,2)"]
```

If concatenation fails, print those six encoder shapes. The usual bug is a GRU hidden state that still has a leading layer axis, or an image batch that lost its channel axis.

## Reading the Representative Confusion Matrices

Baseline test matrix:

```text
true keep    ->  40 keep,  8 rework
true rework  ->  18 keep, 30 rework
```

Eighteen missed rework lots are the baseline’s main cost. Fusion’s matrix:

```text
true keep    ->  48 keep,  0 rework
true rework  ->  14 keep, 34 rework
```

Fusion eliminated false rework calls on this draw and caught four more true rework lots. Fourteen rework lots remain missed. If the warehouse cost of a missed rework is high, the next experiment is a threshold on `P(rework)` rather than a larger CNN. Lowering the decision threshold can raise recall and lower precision. The lab’s argmax rule is the default threshold of equal logits after softmax ranking.

```text
argmax decision: predict rework if P(rework) >= P(keep)
```

Print both probabilities on error rows during your own analysis. A missed rework with `P(rework)=0.49` is a near miss. A missed rework with `P(rework)=0.05` is a confident mistake and a better debugging target.

## Design Choices You Can Defend

**Synthetic data.** The generator is fully visible. You can point to bruise and spike as the hidden factors the table lacks.

**Tiny images and short sequences.** CPU training finishes quickly. The CNN and GRU still have to encode spatial and temporal patterns.

**Linear baseline.** A weak baseline would flatter fusion. A linear model on informative tabular features is a fair first opponent.

**Shared loop.** Baseline and fusion see the same batches and the same loss. The comparison stays paired.

**Positive class = rework.** Precision and recall then answer warehouse questions: of the lots we flagged, how many needed rework, and of the lots that needed rework, how many did we catch?

## Hyperparameters Worth Changing

| Name | Lab value | What you should observe |
|------|-----------|-------------------------|
| `EPOCHS` | 14 | fewer fusion epochs may stop before the late jump |
| `LR` | 0.03 | a much larger rate can destabilize fusion |
| `BATCH_SIZE` | 32 | mainly changes training noise |
| spike probability | 0.28 | rarer spikes make the sequence branch less useful |
| bruise influence | 1.1 in the risk score | weaker bruise makes the image branch less useful |
| seed | 7 | split and generator change; re-read all metrics |
| moisture threshold | 0.48 | slice sizes change |

Change one name, predict whether fusion still beats the baseline, then run.

## Common Mistakes and Debugging Tips

**Scaling tabular features with the full dataset.**  
Fit mean and std on training indices only.

**Letting the baseline see images by accident.**  
The baseline forward must ignore image and sequence tensors.

**Comparing baseline and fusion on different splits.**  
The lab builds one set of loaders and reuses them.

**Reporting only fusion accuracy.**  
Always print the baseline on the same test split.

**Reading precision without naming the positive class.**  
Here the positive class is rework.

**Slicing without printing `n`.**  
A high accuracy on five lots is a weak result.

**Forgetting `squeeze(0)` on the GRU hidden state.**  
`h_n` has shape `(1, batch, 10)` for a one-layer GRU. Concatenation needs `(batch, 10)`.

**Feeding images without a channel axis.**  
The CNN expects `(batch, 1, 8, 8)`.

**Saving weights without the tabular scaler.**  
Single-lot inference must scale with training statistics.

**Running stage 8 in train mode.**  
The sketch calls `fusion.eval()`.

**Treating dock temperature as a known cause of rework.**  
The generator does not use it in the risk score.

**Declaring fusion useless from epoch 1.**  
The representative fusion run started at 0.698 validation accuracy and later reached 0.875.

A short debugging checklist:

```text
1. print modality shapes and the rework rate
2. confirm train/val/test sizes and train-only scaler stats
3. train the tabular baseline and record test F1
4. train fusion and require a paired test comparison
5. print confusion matrices, not only accuracy
6. print slice n and accuracy, then save scaler plus weights
```

## Exercises

1. **Risk by hand.** Invent one lot with moisture 0.55, bruise 0.6, days 8, spike true, and mass 17. Compute the hidden risk and the label.

2. **Shape journal.** For a batch of 32, write the shapes of tabular, images, sequences, each encoder output, the concatenated vector, and the logits.

3. **Scaler leak.** Fit the tabular scaler on all 640 rows and retrain fusion. Compare test accuracy with the honest run. Explain the leak.

4. **Baseline only moisture.** Train a linear model on the moisture column alone. How close does it get to the four-feature baseline?

5. **Drop the CNN.** Zero the image branch or replace images with zeros. Does fusion still beat the baseline?

6. **Drop the GRU.** Replace sequences with zeros and retrain fusion. Which hidden factor did you remove?

7. **Recall focus.** From the fusion confusion matrix, compute the missed-rework count. Propose a threshold change on `P(rework)` that might raise recall.

8. **Slice by spike.** Store the spike flag in the generator and slice fusion test accuracy by spike versus no spike.

9. **Checkpoint reload.** Write a short script that loads `fusion_inspector.pt`, rebuilds `FusionInspector`, and scores one test lot.

10. **Epoch budget.** Stop fusion at epoch 7 and report test metrics. Would you have concluded that fusion barely beat the baseline?

## Summary

The capstone joined the book’s pipeline into one crate-inspection project. Each lot carried tabular sensors, an 8-by-8 stamp, and a humidity trace. The hidden risk score used moisture, bruise, days, spike, and mass. Dock temperature was recorded and unused by the generator.

A linear tabular baseline reached 0.729 test accuracy and 0.625 rework recall. The fusion inspector, with a tabular MLP, a tiny CNN, and a GRU, reached 0.854 test accuracy, 1.000 precision, and 0.708 recall on the representative run. Moisture slices stayed close to the overall accuracy. The checkpoint stored fusion weights, tabular scaler statistics, and scalar metrics. A single-lot sketch returned named probabilities.

The practical habits are to keep a baseline, scale on training rows only, compare models on the same split, read the confusion matrix, slice with counts, and save preprocessing with the weights.

## Preview of Chapter 22: Ethics and Limitations

A fusion model that beats a baseline can still be unfit to ship. Chapter 22 turns evaluation into audits. You will measure slice gaps on a biased table, compare predicted confidence with empirical hit rates, watch a leaked label column produce a fake perfect score, and see a linear baseline beat a wide MLP on a tiny mostly linear task.

Keep the capstone metrics in mind. Accuracy, F1, and moisture slices were the start of responsible reporting. Chapter 22 adds calibration, leakage tests, and the rule that an overall score is not enough when a slice or a missing-feature check fails.
